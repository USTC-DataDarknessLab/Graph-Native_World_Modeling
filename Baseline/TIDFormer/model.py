from __future__ import annotations

import torch
from torch import nn

from ..common.temporal_encoder import _TemporalSnapshotEncoder


class TIDFormerStyleEncoder(_TemporalSnapshotEncoder):

    def __init__(self, input_dim: int, hidden_dim: int, history_length: int = 8) -> None:
        super().__init__(input_dim, hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.channel_projection = nn.ModuleDict({
            name: nn.Linear(hidden_dim, hidden_dim)
            for name in ("node", "edge", "time", "trend", "bie")
        })
        self.channel_reduce = nn.Linear(5 * hidden_dim, hidden_dim)
        self.bie_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        heads = 4 if hidden_dim % 4 == 0 else 1
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 2,


            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.temporal_attention = nn.TransformerEncoder(layer, num_layers=2)
        self.temporal_output_norm = nn.LayerNorm(hidden_dim)
        self.time_embedding = nn.Parameter(torch.zeros(max(1, history_length), hidden_dim))
        self.weight_aggregation = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.time_embedding, std=0.02)
        self.history_length = max(1, int(history_length))
        self._history: list[torch.Tensor] = []
        self._node_history: list[torch.Tensor] = []
        self._history_times: list[float] = []
        self._time_scale: float | None = None

    def reset_history(self) -> None:
        self._history.clear()
        self._node_history.clear()
        self._history_times.clear()
        self._time_scale = None

    @staticmethod
    def _bidirectional_features(edge_index: torch.Tensor, num_nodes: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        degree = torch.zeros(num_nodes, dtype=dtype, device=device)
        reciprocal = torch.zeros(num_nodes, dtype=dtype, device=device)
        if edge_index.numel() == 0:
            return torch.stack([degree, reciprocal], dim=-1)
        source, destination = edge_index.long()
        ones = torch.ones(source.numel(), dtype=dtype, device=device)
        degree.index_add_(0, source, ones)
        degree.index_add_(0, destination, ones)
        codes = source * int(num_nodes) + destination
        reverse = destination * int(num_nodes) + source


        reciprocal_edge = torch.isin(codes, reverse).to(dtype)
        reciprocal.index_add_(0, source, reciprocal_edge)
        reciprocal.index_add_(0, destination, reciprocal_edge)
        scale = degree.max().clamp_min(1.0)
        return torch.stack([degree / scale, reciprocal / scale], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        timestamp: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        node = torch.tanh(self.input(x))


        neighbour = self.aggregate(node, edge_index, edge_weight)
        if self._node_history and self._node_history[-1].shape == node.shape:
            recent = self._node_history[-min(len(self._node_history), self.history_length):]
            historical_mean = torch.stack(recent, dim=0).mean(dim=0)
            trend = node - historical_mean
        else:
            trend = torch.zeros_like(node)
        if timestamp is None:
            current_time = float(len(self._history))
        elif isinstance(timestamp, torch.Tensor):
            current_time = float(timestamp.detach().reshape(-1)[0].cpu())
        else:
            current_time = float(timestamp)
        if self._history_times:
            elapsed = max(0.0, current_time - self._history_times[-1])
            if elapsed > 0.0 and self._time_scale is None:
                self._time_scale = elapsed
            if self._time_scale is None or self._time_scale <= 0.0:
                elapsed_ratio = 1.0
            else:
                elapsed_ratio = elapsed / self._time_scale
        else:
            elapsed_ratio = 1.0


        elapsed_ratio = min(max(float(elapsed_ratio), 0.25), 4.0)
        position = float(len(self._history) + 1)
        relative = torch.full(
            (node.shape[0], 1), position * (0.5 + 0.5 * elapsed_ratio),
            dtype=node.dtype,
            device=node.device,
        )
        frequencies = torch.logspace(0, -3, self.hidden_dim, dtype=node.dtype, device=node.device)
        mixed_time = torch.cos(relative * frequencies.unsqueeze(0))
        bie = self.bie_encoder(self._bidirectional_features(edge_index, node.shape[0], node.dtype, node.device))
        current = self.channel_reduce(torch.cat([
            self.channel_projection["node"](node),
            self.channel_projection["edge"](neighbour),
            self.channel_projection["time"](mixed_time),
            self.channel_projection["trend"](trend),
            self.channel_projection["bie"](bie),
        ], dim=-1))
        if self._history and self._history[-1].shape != current.shape:
            self.reset_history()
        sequence = [*self._history[-(self.history_length - 1):], current]
        stacked = torch.stack(sequence, dim=1)
        stacked = stacked + self.time_embedding[-stacked.shape[1]:].unsqueeze(0).to(stacked)
        causal_mask = torch.triu(
            torch.ones(stacked.shape[1], stacked.shape[1], dtype=torch.bool, device=stacked.device),
            diagonal=1,
        )
        attended = self.temporal_output_norm(
            self.temporal_attention(stacked, mask=causal_mask)
        )
        weights = torch.softmax(self.weight_aggregation(attended).squeeze(-1), dim=1)
        pooled = (attended * weights.unsqueeze(-1)).sum(dim=1)


        output = self.temporal_output_norm(pooled + 0.5 * current)
        self._history.append(current.detach())
        self._node_history.append(node.detach())
        self._history_times.append(current_time)
        if len(self._history) > self.history_length:
            self._history = self._history[-self.history_length:]
            self._node_history = self._node_history[-self.history_length:]
            self._history_times = self._history_times[-self.history_length:]
        return output
