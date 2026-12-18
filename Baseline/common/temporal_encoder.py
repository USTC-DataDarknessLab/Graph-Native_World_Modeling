from __future__ import annotations

import torch
from torch import nn


class _TemporalSnapshotEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.message = nn.Linear(hidden_dim, hidden_dim)

    @staticmethod
    def aggregate(
        x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros_like(x)
        source, destination = edge_index.long()
        value = x.index_select(0, source)
        if edge_weight is not None:
            value = value * edge_weight.to(x).clamp_min(0).unsqueeze(-1)
            degree = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
            degree.index_add_(0, destination, edge_weight.to(x).clamp_min(0).unsqueeze(-1))
        else:
            degree = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
            degree.index_add_(0, destination, torch.ones((destination.numel(), 1), dtype=x.dtype, device=x.device))
        result = torch.zeros_like(x)
        result.index_add_(0, destination, value)
        return result / degree.clamp_min(1.0)
