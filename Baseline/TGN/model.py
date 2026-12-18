from __future__ import annotations

import torch
from torch import nn
from ..common.temporal_encoder import _TemporalSnapshotEncoder


class TGNStyleEncoder(_TemporalSnapshotEncoder):

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__(input_dim, hidden_dim)
        self.hidden_dim = int(hidden_dim)
        frequencies = torch.logspace(0, -3, hidden_dim)
        self.register_buffer("time_frequencies", frequencies)
        self.raw_message = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.memory_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self._memory: torch.Tensor | None = None
        self._last_update: torch.Tensor | None = None
        self._step = 0

    def reset_history(self) -> None:
        self._memory = None
        self._last_update = None
        self._step = 0

    @staticmethod
    def _bidirectional_edges(edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return edge_index.long()
        source, destination = edge_index.long()
        non_self = source.ne(destination)
        return torch.cat([edge_index.long(), edge_index.flip(0)[:, non_self].long()], dim=1)

    def _attention(self, memory: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        if edges.numel() == 0:
            return memory
        source, destination = edges
        query = self.query(memory).index_select(0, destination)
        key = self.key(memory).index_select(0, source)
        score = (query * key).sum(dim=-1) / (self.hidden_dim ** 0.5)


        weight = torch.sigmoid(score)
        denominator = torch.zeros(memory.shape[0], dtype=memory.dtype, device=memory.device)
        denominator.index_add_(0, destination, weight)
        value = self.value(memory).index_select(0, source) * weight.unsqueeze(-1)
        aggregate = torch.zeros_like(memory)
        aggregate.index_add_(0, destination, value)
        aggregate = aggregate / denominator.clamp_min(1e-8).unsqueeze(-1)
        return self.output_norm(memory + aggregate)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        base = torch.tanh(self.input(x))
        if self._memory is None or self._memory.shape != base.shape:
            memory = torch.zeros_like(base)
            last_update = torch.zeros(base.shape[0], dtype=base.dtype, device=base.device)
        else:
            memory = self._memory.to(base)
            assert self._last_update is not None
            last_update = self._last_update.to(base)

        edges = self._bidirectional_edges(edge_index)
        aggregate = torch.zeros_like(base)
        count = torch.zeros((base.shape[0], 1), dtype=base.dtype, device=base.device)
        touched = torch.zeros(base.shape[0], dtype=torch.bool, device=base.device)
        if edges.numel():
            source, destination = edges
            endpoint = memory + base
            if edge_weight is None:
                weight = torch.ones(edge_index.shape[1], dtype=base.dtype, device=base.device)
            else:
                weight = edge_weight.to(base).clamp_min(0)
            if edges.shape[1] != weight.numel():
                non_self = edge_index[0].ne(edge_index[1])
                weight = torch.cat([weight, weight[non_self]], dim=0)
            elapsed = (float(self._step + 1) - last_update.index_select(0, destination)).clamp_min(0)
            time = torch.cos(elapsed.unsqueeze(-1) * self.time_frequencies.to(base).unsqueeze(0))
            raw = torch.cat([
                endpoint.index_select(0, source),
                endpoint.index_select(0, destination),
                torch.log1p(weight).unsqueeze(-1),
                time,
            ], dim=-1)
            message = self.raw_message(raw)
            aggregate.index_add_(0, destination, message)
            count.index_add_(0, destination, torch.ones((destination.numel(), 1), dtype=base.dtype, device=base.device))
            aggregate = aggregate / count.clamp_min(1.0)
            touched[source] = True
            touched[destination] = True

        updated = self.memory_update(base + aggregate, memory)
        state = self._attention(updated, edges)
        self._step += 1
        last_update = last_update.clone()
        last_update[touched] = float(self._step)
        self._memory = updated.detach()
        self._last_update = last_update.detach()
        return state
