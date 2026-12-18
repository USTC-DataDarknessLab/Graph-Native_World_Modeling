from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

from ..common.gnn import _message_graph


class GCNEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer1 = GCNConv(input_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.layer2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        message_edges, weights = _message_graph(edge_index, edge_weight, num_nodes=x.shape[0])
        weights = None if weights is None else weights.to(device=x.device, dtype=x.dtype).clamp_min(0)
        hidden = F.relu(self.layer1(x, message_edges, weights))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.layer2(hidden, message_edges, weights)
