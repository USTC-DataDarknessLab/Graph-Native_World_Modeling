from __future__ import annotations

import torch
from torch import nn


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
    source, destination = edge_index
    non_self = source.ne(destination)
    message_edges = torch.cat([edge_index, edge_index.flip(0)[:, non_self]], dim=1)
    message_weights = torch.cat([edge_weight, edge_weight[non_self]], dim=0)
    codes = message_edges[0].long() * int(num_nodes) + message_edges[1].long()
    unique, inverse = torch.unique(codes, sorted=True, return_inverse=True)
    merged = torch.zeros(unique.numel(), dtype=message_weights.dtype, device=edge_index.device)
    merged.index_add_(0, inverse, message_weights)
    return torch.stack([unique // int(num_nodes), unique % int(num_nodes)]), merged



def build_encoder(name: str, input_dim: int, hidden_dim: int) -> nn.Module:
    if name == "gcn":
        from ..GCN.model import GCNEncoder as encoder
    elif name == "gat":
        from ..GAT.model import GATEncoder as encoder
    elif name == "sgformer":
        from ..SGFormer.model import SGFormerEncoder as encoder
    else:
        raise ValueError(f"Unknown encoder: {name}")
    return encoder(input_dim, hidden_dim)
