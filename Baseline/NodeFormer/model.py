from __future__ import annotations

import torch
from torch import nn


def _message_graph(edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return edge_index
    return torch.unique(torch.cat([edge_index, edge_index.flip(0)], dim=1), dim=1)

class NodeFormerEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        from .nodeformer import NodeFormer

        self.encoder = NodeFormer(
            input_dim,
            hidden_dim,
            hidden_dim,
            num_layers=2,
            num_heads=num_heads,
            dropout=float(dropout),
            nb_random_features=30,
            use_bn=True,
            use_gumbel=True,
            use_residual=True,
            use_act=False,
            use_jk=False,
            nb_gumbel_sample=10,
            rb_order=1,
            rb_trans="sigmoid",
            use_edge_loss=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_weight
        state, _link_losses = self.encoder(x, [_message_graph(edge_index)], tau=0.25)


        return torch.nan_to_num(state, nan=0.0, posinf=1e4, neginf=-1e4)
