from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MeanSAGELayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.neighbour_linear = nn.Linear(input_dim, output_dim, bias=False)

    @staticmethod
    def _message_graph(
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
        *,
        num_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if edge_index.numel() == 0:
            return edge_index, edge_weight
        if edge_weight is None:
            message_edges = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            return torch.unique(message_edges, dim=1), None
        if edge_weight.ndim != 1 or edge_weight.shape[0] != edge_index.shape[1]:
            raise ValueError("edge_weight must have one value per edge.")
        source, destination = edge_index
        non_self = source.ne(destination)
        message_edges = torch.cat(
            [edge_index, edge_index.flip(0)[:, non_self]], dim=1
        )
        message_weights = torch.cat(
            [edge_weight, edge_weight[non_self]], dim=0
        )
        codes = message_edges[0].long() * int(num_nodes) + message_edges[1].long()
        unique, inverse = torch.unique(codes, sorted=True, return_inverse=True)
        merged_weights = torch.zeros(
            unique.numel(), dtype=message_weights.dtype, device=message_weights.device
        )
        merged_weights.index_add_(0, inverse, message_weights)
        return torch.stack([unique // int(num_nodes), unique % int(num_nodes)]), merged_weights

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, num_edges].")
        message_edges, message_weight = self._message_graph(
            edge_index, edge_weight, num_nodes=x.shape[0]
        )
        aggregate = torch.zeros_like(x)
        degree = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
        if message_edges.numel():
            source, destination = message_edges
            if message_weight is None:
                aggregate.index_add_(0, destination, x.index_select(0, source))
                degree.index_add_(
                    0,
                    destination,
                    torch.ones(
                        (destination.numel(), 1),
                        dtype=x.dtype,
                        device=x.device,
                    ),
                )
            else:
                weight = message_weight.to(device=x.device, dtype=x.dtype).clamp_min(0)
                aggregate.index_add_(
                    0,
                    destination,
                    x.index_select(0, source) * weight.unsqueeze(-1),
                )
                degree.index_add_(0, destination, weight.unsqueeze(-1))
        neighbour_mean = aggregate / degree.clamp_min(1.0)
        return self.self_linear(x) + self.neighbour_linear(neighbour_mean)


class GraphSAGEEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer1 = MeanSAGELayer(input_dim, hidden_dim)
        self.layer2 = MeanSAGELayer(hidden_dim, hidden_dim)
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = F.relu(self.layer1(x, edge_index, edge_weight))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.layer2(hidden, edge_index, edge_weight)
