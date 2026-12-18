from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv

from ..common.gnn import _message_graph


class GATEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.layer1 = GATConv(
            input_dim,
            hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            dropout=float(dropout),
            add_self_loops=True,
            edge_dim=1,
        )
        self.layer2 = GATConv(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False,
            dropout=float(dropout),
            add_self_loops=True,
            edge_dim=1,
        )
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        message_edges, weights = _message_graph(edge_index, edge_weight, num_nodes=x.shape[0])
        edge_attr = (
            torch.ones((message_edges.shape[1], 1), dtype=x.dtype, device=x.device)
            if weights is None
            else weights.to(device=x.device, dtype=x.dtype).clamp_min(0).unsqueeze(-1)
        )
        hidden = F.elu(self.layer1(x, message_edges, edge_attr=edge_attr))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.layer2(hidden, message_edges, edge_attr=edge_attr)
