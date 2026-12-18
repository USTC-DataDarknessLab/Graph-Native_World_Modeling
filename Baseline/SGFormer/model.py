from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

from ..common.gnn import _message_graph


class _SGFormerAttention(nn.Module):

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, head_dim * num_heads)
        self.key = nn.Linear(hidden_dim, head_dim * num_heads)
        self.value = nn.Linear(hidden_dim, head_dim * num_heads)
        self.head_dim = head_dim
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query = self.query(x).reshape(-1, self.num_heads, self.head_dim)
        key = self.key(x).reshape(-1, self.num_heads, self.head_dim)
        value = self.value(x).reshape(-1, self.num_heads, self.head_dim)
        query = query / torch.linalg.vector_norm(query).clamp_min(1e-12)
        key = key / torch.linalg.vector_norm(key).clamp_min(1e-12)
        node_count = x.shape[0]
        key_value = torch.einsum("nhm,nhd->hmd", key, value)
        numerator = torch.einsum("nhm,hmd->nhd", query, key_value)
        numerator = numerator + node_count * value
        key_sum = key.sum(dim=0)
        denominator = torch.einsum("nhm,hm->nh", query, key_sum).unsqueeze(-1)
        denominator = denominator + node_count
        return (numerator / denominator.clamp_min(1e-12)).mean(dim=1)


class SGFormerEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        num_heads: int = 1,
        graph_weight: float = 0.8,
        residual_alpha: float = 0.5,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.attention = _SGFormerAttention(hidden_dim, num_heads)
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.local1 = GCNConv(input_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.local2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = float(dropout)
        self.graph_weight = float(graph_weight)
        self.residual_alpha = float(residual_alpha)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        message_edges, weights = _message_graph(edge_index, edge_weight, num_nodes=x.shape[0])
        weights = None if weights is None else weights.to(device=x.device, dtype=x.dtype).clamp_min(0)
        initial = F.relu(self.input_norm(self.input_projection(x)))
        initial = F.dropout(initial, p=self.dropout, training=self.training)
        global_state = self.attention(initial)
        global_state = self.attention_norm(
            self.residual_alpha * global_state + (1.0 - self.residual_alpha) * initial
        )
        global_state = F.dropout(global_state, p=self.dropout, training=self.training)
        local_state = F.relu(self.local1(x, message_edges, weights))
        local_state = F.dropout(local_state, p=self.dropout, training=self.training)
        local_state = self.local2(local_state, message_edges, weights)
        fused = self.graph_weight * local_state + (1.0 - self.graph_weight) * global_state
        return self.output_projection(fused)
