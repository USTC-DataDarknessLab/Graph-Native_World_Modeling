from __future__ import annotations

from typing import Hashable

import torch
from torch import nn
from torch.nn import functional as F

try:
    from torch_geometric.nn import GINEConv
except ImportError as error:
    GINEConv = None
    _GRAPHJEPA_IMPORT_ERROR = error
else:
    _GRAPHJEPA_IMPORT_ERROR = None

try:
    from torch_sparse import SparseTensor
except ImportError as error:
    SparseTensor = None
    _SPARSE_IMPORT_ERROR = error
else:
    _SPARSE_IMPORT_ERROR = None

from .native.blocks import MLP
from .native.blocks import Hadamard, Standard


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


class GraphJEPAEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        num_layers: int = 2,
        num_mixer_layers: int = 4,
        num_heads: int = 8,
        num_patches: int = 32,
        patch_rw_dim: int = 15,
        num_targets: int = 4,
    ) -> None:
        super().__init__()
        if GINEConv is None:
            raise ImportError(
                "Graph-JEPA requires torch-geometric with GINEConv."
            ) from _GRAPHJEPA_IMPORT_ERROR
        if SparseTensor is None:
            raise ImportError(
                "Graph-JEPA partitioning requires torch-sparse."
            ) from _SPARSE_IMPORT_ERROR
        if min(num_layers, num_mixer_layers, num_patches, patch_rw_dim, num_targets) < 1:
            raise ValueError("Graph-JEPA layer, patch, PE and target counts must be positive.")
        if hidden_dim < 1 or hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be positive and divisible by num_heads.")
        self.hidden_dim = int(hidden_dim)
        self.num_patches = int(num_patches)
        self.patch_rw_dim = int(patch_rw_dim)
        self.num_targets = int(num_targets)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.edge_projection = nn.Linear(1, hidden_dim)
        self.local_layers = nn.ModuleList()
        self.local_norms = nn.ModuleList()
        for _ in range(num_layers):
            message_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.local_layers.append(
                GINEConv(message_mlp, train_eps=True, edge_dim=hidden_dim)
            )
            self.local_norms.append(nn.LayerNorm(hidden_dim))

        self.context_encoder = Standard(
            nhid=hidden_dim,
            dropout=0.0,
            nlayer=num_mixer_layers,
            n_patches=num_patches,
            nhead=num_heads,
        )
        self.target_encoder = Hadamard(
            nhid=hidden_dim,
            dropout=0.0,
            nlayer=num_mixer_layers,
            n_patches=num_patches,
            nhead=num_heads,
        )
        self.patch_rw_encoder = MLP(
            patch_rw_dim, hidden_dim, nlayer=1, with_final_activation=True
        )

        self.target_predictor = MLP(
            hidden_dim, 2, nlayer=3, with_final_activation=False, with_norm=False
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.dropout = float(dropout)
        self.register_buffer("patch_membership", torch.empty(0, dtype=torch.long))


        self._patch_structure_cache: dict[
            Hashable, tuple[torch.Tensor, torch.Tensor]
        ] = {}


        self.target_encoder.load_state_dict(self.context_encoder.state_dict(), strict=True)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

    @property
    def effective_num_patches(self) -> int:
        if self.patch_membership.numel() == 0:
            return self.num_patches
        return int(self.patch_membership.max().item()) + 1

    @torch.no_grad()
    def fit_partition(self, edge_index: torch.Tensor, num_nodes: int) -> None:
        if num_nodes < 1:
            raise ValueError("Cannot partition an empty node universe.")
        parts = min(self.num_patches, int(num_nodes))
        edges, _ = _message_graph(edge_index.detach().cpu(), None, num_nodes=num_nodes)
        if edges.numel() == 0 or parts == 1:
            membership = torch.arange(num_nodes, dtype=torch.long) % parts
        else:
            try:
                adjacency = SparseTensor(
                    row=edges[0], col=edges[1], sparse_sizes=(num_nodes, num_nodes)
                )
                _partitioned, partptr, permutation = adjacency.partition(
                    parts, recursive=True
                )
                membership = torch.empty(num_nodes, dtype=torch.long)
                for part in range(parts):
                    nodes = permutation[partptr[part] : partptr[part + 1]]
                    membership[nodes] = part
            except (RuntimeError, OSError, NotImplementedError):

                degree = torch.bincount(edges.reshape(-1), minlength=num_nodes)
                order = torch.argsort(degree, descending=True, stable=True)
                membership = torch.empty(num_nodes, dtype=torch.long)
                membership[order] = torch.arange(num_nodes) % parts
        self.patch_membership = membership.to(self.patch_membership.device)
        self._patch_structure_cache.clear()

    def pretrain_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for name, parameter in self.named_parameters()
            if not name.startswith("target_encoder.") and parameter.requires_grad
        ]

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        for online, target in zip(
            self.context_encoder.parameters(), self.target_encoder.parameters()
        ):
            target.data.mul_(float(momentum)).add_(
                online.detach().data, alpha=1.0 - float(momentum)
            )

    def _require_partition(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        if self.patch_membership.numel() != int(num_nodes):
            raise RuntimeError(
                "Graph-JEPA partition is not fitted for this node universe. "
                "Call fit_partition on a training snapshot first."
            )
        return self.patch_membership.to(device)

    def _local_node_states(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        message_edges, message_weight = _message_graph(
            edge_index, edge_weight, num_nodes=x.shape[0]
        )
        if message_weight is None:
            message_weight = torch.ones(
                message_edges.shape[1], dtype=x.dtype, device=x.device
            )
        else:
            message_weight = message_weight.to(device=x.device, dtype=x.dtype)
        edge_attr = self.edge_projection(message_weight.clamp_min(0).unsqueeze(-1))
        hidden = self.input_projection(x)
        for convolution, norm in zip(self.local_layers, self.local_norms):
            update = convolution(hidden, message_edges, edge_attr)
            hidden = norm(hidden + F.relu(update))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return hidden, message_edges, message_weight

    def _patch_inputs(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
        *,
        cache_key: Hashable | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes, message_edges, _ = self._local_node_states(x, edge_index, edge_weight)
        membership = self._require_partition(x.shape[0], x.device)
        patches = self.effective_num_patches
        tokens = nodes.new_zeros((patches, self.hidden_dim))
        tokens.index_add_(0, membership, nodes)
        counts = torch.bincount(membership, minlength=patches).to(nodes.dtype).clamp_min(1)
        tokens = tokens / counts.unsqueeze(-1)

        cached = self._patch_structure_cache.get(cache_key) if cache_key is not None else None
        if cached is None:
            adjacency = nodes.new_zeros((patches, patches))
            if message_edges.numel():
                source = membership.index_select(0, message_edges[0])
                destination = membership.index_select(0, message_edges[1])
                codes = source * patches + destination
                adjacency.view(-1).index_add_(
                    0, codes, torch.ones_like(codes, dtype=nodes.dtype)
                )
            adjacency.fill_diagonal_(1.0)
            adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)

            walk = adjacency
            return_probabilities: list[torch.Tensor] = []
            for _ in range(self.patch_rw_dim):
                return_probabilities.append(torch.diagonal(walk))
                walk = walk @ adjacency
            patch_pe = torch.stack(return_probabilities, dim=-1)
            if cache_key is not None:
                self._patch_structure_cache[cache_key] = (
                    adjacency.detach().cpu(), patch_pe.detach().cpu()
                )
        else:
            adjacency = cached[0].to(device=nodes.device, dtype=nodes.dtype)
            patch_pe = cached[1].to(device=nodes.device, dtype=nodes.dtype)
        return nodes, tokens, adjacency, patch_pe

    def pretraining_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        cache_key: Hashable | None = None,
    ) -> torch.Tensor:
        _nodes, tokens, adjacency, patch_pe = self._patch_inputs(
            x, edge_index, edge_weight, cache_key=cache_key
        )
        patches = tokens.shape[0]
        targets = min(self.num_targets, max(patches - 1, 1))
        if patches == 1:
            context_index = torch.zeros(1, dtype=torch.long, device=x.device)
            target_indices = context_index
        else:
            order = torch.randperm(patches, generator=generator, device="cpu").to(x.device)
            context_index = order[:1]
            target_indices = order[1 : 1 + targets]

        encoded_pe = self.patch_rw_encoder(patch_pe)
        context = tokens.index_select(0, context_index) + encoded_pe.index_select(
            0, context_index
        )
        context = self.context_encoder(context.unsqueeze(0), None, None)
        target_tokens = tokens.index_select(0, target_indices)
        target_adjacency = adjacency.index_select(0, target_indices).index_select(
            1, target_indices
        )
        with torch.no_grad():
            target = self.target_encoder(
                target_tokens.unsqueeze(0), target_adjacency.unsqueeze(0), None
            )
            mean_coordinate = target.mean(dim=-1, keepdim=True).clamp(-10.0, 10.0)
            target_coordinate = torch.cat(
                [torch.cosh(mean_coordinate), torch.sinh(mean_coordinate)], dim=-1
            )
        target_pe = encoded_pe.index_select(0, target_indices).unsqueeze(0)
        prediction = self.target_predictor(context + target_pe)
        return F.smooth_l1_loss(prediction, target_coordinate)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        *,
        cache_key: Hashable | None = None,
    ) -> torch.Tensor:
        nodes, tokens, adjacency, patch_pe = self._patch_inputs(
            x, edge_index, edge_weight, cache_key=cache_key
        )
        mixed = self.target_encoder(
            (tokens + self.patch_rw_encoder(patch_pe)).unsqueeze(0),
            adjacency.unsqueeze(0),
            None,
        ).squeeze(0)
        membership = self._require_partition(x.shape[0], x.device)
        return self.output_norm(nodes + mixed.index_select(0, membership))
