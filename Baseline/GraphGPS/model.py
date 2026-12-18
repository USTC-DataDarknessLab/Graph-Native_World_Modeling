from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    from torch_geometric.nn import GINEConv, GPSConv
except ImportError as error:
    GINEConv = GPSConv = None
    _GRAPHGPS_IMPORT_ERROR = error
else:
    _GRAPHGPS_IMPORT_ERROR = None

try:
    import performer_pytorch
except ImportError as error:
    _PERFORMER_IMPORT_ERROR = error
else:
    _PERFORMER_IMPORT_ERROR = None


from ..common.heads import PairScorer, _mlp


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
    message_edges = torch.cat([edge_index, edge_index.flip(0)[:, non_self]], dim=1)
    message_weights = torch.cat([edge_weight, edge_weight[non_self]], dim=0)
    codes = message_edges[0].long() * int(num_nodes) + message_edges[1].long()
    unique, inverse = torch.unique(codes, sorted=True, return_inverse=True)
    merged_weights = torch.zeros(
        unique.numel(), dtype=message_weights.dtype, device=message_weights.device
    )
    merged_weights.index_add_(0, inverse, message_weights)
    return torch.stack([unique // int(num_nodes), unique % int(num_nodes)]), merged_weights


class GraphGPSEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if GINEConv is None or GPSConv is None:
            raise ImportError(
                "GraphGPS requires torch-geometric (GINEConv and GPSConv)."
            ) from _GRAPHGPS_IMPORT_ERROR
        if _PERFORMER_IMPORT_ERROR is not None:
            raise ImportError(
                "GraphGPS's scalable attention requires performer-pytorch; "
                "install performer-pytorch."
            ) from _PERFORMER_IMPORT_ERROR
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        if hidden_dim < 1 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be positive and divisible by num_heads.")
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.degree_projection = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            local_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            local_conv = GINEConv(local_mlp, edge_dim=hidden_dim)
            self.layers.append(
                GPSConv(
                    hidden_dim,
                    local_conv,
                    heads=num_heads,
                    dropout=float(dropout),
                    norm="layer_norm",


                    attn_type="performer",
                    attn_kwargs={"head_channels": hidden_dim // num_heads},
                )
            )
        self.edge_projection = nn.Linear(1, hidden_dim)
        self.dropout = float(dropout)

    @staticmethod
    def _degree_feature(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        if edge_index.numel() == 0:
            degree = torch.zeros((num_nodes,), dtype=torch.float32, device=edge_index.device)
        else:
            degree = torch.zeros((num_nodes,), dtype=torch.float32, device=edge_index.device)
            degree.index_add_(0, edge_index[0], torch.ones_like(edge_index[0], dtype=torch.float32))
            degree.index_add_(0, edge_index[1], torch.ones_like(edge_index[1], dtype=torch.float32))
        degree = degree / degree.max().clamp_min(1.0)
        return degree.unsqueeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        message_edges, message_weight = _message_graph(
            edge_index, edge_weight, num_nodes=x.shape[0]
        )
        if message_weight is None:
            message_weight = torch.ones(
                (message_edges.shape[1],), dtype=x.dtype, device=x.device
            )
        else:
            message_weight = message_weight.to(device=x.device, dtype=x.dtype).clamp_min(0)
        edge_attr = self.edge_projection(message_weight.unsqueeze(-1))
        batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        hidden = self.input_projection(x)
        hidden = hidden + self.degree_projection(
            self._degree_feature(message_edges, x.shape[0]).to(dtype=x.dtype)
        )
        for layer in self.layers:
            hidden = layer(hidden, message_edges, batch=batch, edge_attr=edge_attr)
        return F.dropout(hidden, p=self.dropout, training=self.training)


class EdgeTaskHeads(nn.Module):

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.addition = PairScorer(latent_dim)
        self.removal = PairScorer(latent_dim)
        self.count = _mlp(latent_dim, latent_dim, 2)

    def pair_logits(
        self, state: torch.Tensor, pairs: torch.Tensor, operation: str
    ) -> torch.Tensor:
        if operation == "add_edge":
            return self.addition(state, pairs)
        if operation == "remove_edge":
            return self.removal(state, pairs)
        raise ValueError(f"Unknown edge task operation {operation!r}.")

    def count_fraction(self, state: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.count(state.mean(dim=0)))
