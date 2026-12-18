from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _message_graph(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor | None,
    *,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if edge_index.numel() == 0:
        return edge_index, torch.empty(0, dtype=torch.float32, device=edge_index.device)
    source, destination = edge_index.long()
    if edge_weight is None:
        weight = torch.ones(source.numel(), dtype=torch.float32, device=edge_index.device)
    else:
        weight = edge_weight.reshape(-1).to(device=edge_index.device, dtype=torch.float32)
        if weight.numel() != source.numel():
            raise ValueError("edge_weight must contain one value per edge")


        weight = weight.clamp_min(0.0)
        positive = weight[weight > 0]
        if positive.numel():
            weight = weight / positive.mean().clamp_min(1e-8)
    non_self = source.ne(destination)
    source = torch.cat([source, destination[non_self]])
    destination = torch.cat([destination, edge_index[0, non_self].long()])
    weight = torch.cat([weight, weight[non_self]])
    codes = source * int(num_nodes) + destination
    unique, inverse = torch.unique(codes, sorted=True, return_inverse=True)
    merged = torch.zeros(unique.numel(), dtype=weight.dtype, device=weight.device)
    merged.index_add_(0, inverse, weight)
    return torch.stack([unique // int(num_nodes), unique % int(num_nodes)]), merged


class FixedFeatureProjector(nn.Module):

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ValueError("feature dimensions must be positive")
        columns = torch.arange(input_dim, dtype=torch.long)
        buckets = columns.remainder(output_dim)

        signs = torch.where(((columns * 1103515245 + 12345) >> 8).remainder(2) == 0, 1.0, -1.0)
        counts = torch.bincount(buckets, minlength=output_dim).float().clamp_min(1.0).sqrt()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.register_buffer("buckets", buckets, persistent=False)
        self.register_buffer("signs", signs, persistent=False)
        self.register_buffer("counts", counts, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"expected x with shape [N, {self.input_dim}]")
        value = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        output = value.new_zeros((value.shape[0], self.output_dim))
        output.index_add_(1, self.buckets, value * self.signs)
        output = output / self.counts

        return F.layer_norm(output, (self.output_dim,))


class SparseGCNLayer(nn.Module):

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edges, weights = _message_graph(edge_index, edge_weight, num_nodes=x.shape[0])
        self_nodes = torch.arange(x.shape[0], device=x.device)
        edges = torch.cat([edges, torch.stack([self_nodes, self_nodes])], dim=1)
        weights = torch.cat([weights.to(x.dtype), torch.ones(x.shape[0], dtype=x.dtype, device=x.device)])
        source, destination = edges
        degree = x.new_zeros(x.shape[0])
        degree.index_add_(0, destination, weights)
        norm = weights * degree.index_select(0, source).clamp_min(1e-8).rsqrt()
        norm = norm * degree.index_select(0, destination).clamp_min(1e-8).rsqrt()
        aggregate = x.new_zeros(x.shape)
        aggregate.index_add_(0, destination, x.index_select(0, source) * norm.unsqueeze(-1))
        return self.linear(aggregate)


class PromptParameters(nn.Module):

    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_prompt = nn.Parameter(torch.ones(feature_dim))
        self.balance_prompt = nn.Parameter(torch.ones(2 * feature_dim))
        self.output_prompt = nn.Parameter(torch.ones(hidden_dim))
        nn.init.normal_(self.input_prompt, mean=1.0, std=0.02)
        nn.init.normal_(self.balance_prompt, mean=1.0, std=0.02)
        nn.init.normal_(self.output_prompt, mean=1.0, std=0.02)


def _neighbor_mean(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    edges, _ = _message_graph(edge_index, None, num_nodes=x.shape[0])
    aggregate = torch.zeros_like(x)
    degree = x.new_zeros((x.shape[0], 1))
    if edges.numel():
        source, destination = edges
        aggregate.index_add_(0, destination, x.index_select(0, source))
        degree.index_add_(0, destination, x.new_ones((destination.numel(), 1)))
    return aggregate / degree.clamp_min(1.0)


class MDGFMBackbone(nn.Module):

    def __init__(self, feature_dim: int = 50, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.shared_prompt = nn.Parameter(torch.ones(feature_dim))
        self.topology_projector = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.convolutions = nn.ModuleList([
            SparseGCNLayer(feature_dim, hidden_dim),
            SparseGCNLayer(hidden_dim, hidden_dim),
            SparseGCNLayer(hidden_dim, hidden_dim),
        ])
        self.normalizations = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(3)])
        self.dropout = float(dropout)

    def prompted_features(
        self,
        mapped: torch.Tensor,
        prompt: PromptParameters,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = F.relu(mapped * prompt.input_prompt * self.shared_prompt)
        topology_input = torch.cat([features, _neighbor_mean(features, edge_index)], dim=-1)
        topology_nodes = F.normalize(
            self.topology_projector(topology_input * prompt.balance_prompt), dim=-1
        )
        return features, topology_nodes

    @staticmethod
    def refined_edge_weights(
        topology_nodes: torch.Tensor,
        edge_index: torch.Tensor,
        observed_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return topology_nodes.new_empty((0,))
        source, destination = edge_index.long()
        similarity = (topology_nodes.index_select(0, source) * topology_nodes.index_select(0, destination)).sum(-1)
        learned = torch.sigmoid(4.0 * similarity)
        if observed_weight is None:
            return learned
        observed = observed_weight.to(device=learned.device, dtype=learned.dtype).clamp_min(0)
        positive = observed[observed > 0]
        if positive.numel():
            observed = observed / positive.mean().clamp_min(1e-8)
        return learned * observed.clamp_min(1e-3)

    def gcn(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden: torch.Tensor = features
        for layer, norm in zip(self.convolutions, self.normalizations):
            update = layer(hidden, edge_index, edge_weight)
            hidden = norm(F.relu(update))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return hidden


def _sample_link_pairs(
    edge_index: torch.Tensor,
    num_nodes: int,
    maximum: int,
    *,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if edge_index.numel() == 0:
        positive = torch.stack([torch.arange(min(num_nodes, maximum)), torch.arange(min(num_nodes, maximum))])
    else:
        positive = edge_index.detach().cpu().long()
        if positive.shape[1] > maximum:
            order = torch.randperm(positive.shape[1], generator=generator)[:maximum]
            positive = positive.index_select(1, order)
    count = max(1, positive.shape[1])
    source = torch.randint(num_nodes, (count * 2,), generator=generator)
    destination = torch.randint(num_nodes, (count * 2,), generator=generator)
    keep = source.ne(destination)
    negative = torch.stack([source[keep][:count], destination[keep][:count]])
    if negative.shape[1] < count:
        missing = count - negative.shape[1]
        extra_source = torch.arange(missing).remainder(num_nodes)
        extra_destination = (extra_source + 1).remainder(num_nodes)
        negative = torch.cat([negative, torch.stack([extra_source, extra_destination])], dim=1)
    return positive, negative


def _pair_logits(state: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    pairs = pairs.to(state.device)
    source, destination = pairs.long()
    return (state.index_select(0, source) * state.index_select(0, destination)).sum(-1) / (state.shape[1] ** 0.5)


class MDGFMPretrainModel(nn.Module):

    def __init__(
        self,
        domain_input_dims: dict[str, int],
        *,
        feature_dim: int = 50,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.domain_input_dims = {str(key): int(value) for key, value in domain_input_dims.items()}
        self.projectors = nn.ModuleDict({
            key: FixedFeatureProjector(value, feature_dim)
            for key, value in self.domain_input_dims.items()
        })
        self.prompts = nn.ModuleDict({
            key: PromptParameters(feature_dim, hidden_dim)
            for key in self.domain_input_dims
        })
        self.backbone = MDGFMBackbone(feature_dim, hidden_dim, dropout)

    def encode_views(
        self,
        domain: str,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mapped = self.projectors[domain](x)
        features, topology = self.backbone.prompted_features(mapped, self.prompts[domain], edge_index)
        observed = self.backbone.gcn(features, edge_index, edge_weight)
        refined_weight = self.backbone.refined_edge_weights(topology, edge_index, edge_weight)
        refined = self.backbone.gcn(features, edge_index, refined_weight)
        prompt = self.prompts[domain].output_prompt
        return observed * prompt, refined * prompt

    def pretraining_loss(
        self,
        domain: str,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None,
        *,
        generator: torch.Generator,
        maximum_pairs: int = 4096,
    ) -> dict[str, torch.Tensor]:
        observed, refined = self.encode_views(domain, x, edge_index, edge_weight)
        positive, negative = _sample_link_pairs(
            edge_index, x.shape[0], maximum_pairs, generator=generator
        )
        labels = torch.cat([
            observed.new_ones(positive.shape[1]), observed.new_zeros(negative.shape[1])
        ])
        pairs = torch.cat([positive, negative], dim=1)
        observed_link = F.binary_cross_entropy_with_logits(_pair_logits(observed, pairs), labels)
        refined_link = F.binary_cross_entropy_with_logits(_pair_logits(refined, pairs), labels)
        alignment = (1.0 - F.cosine_similarity(observed, refined, dim=-1)).mean()
        total = observed_link + refined_link + 0.5 * alignment
        return {
            "total": total,
            "observed_link": observed_link,
            "refined_link": refined_link,
            "alignment": alignment,
        }


class MDGFMTransferEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, checkpoint: str | Path) -> None:
        super().__init__()
        saved: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = saved["model_config"]
        if int(config["hidden_dim"]) != int(hidden_dim):
            raise ValueError(
                f"downstream hidden_dim={hidden_dim} differs from pretrained hidden_dim={config['hidden_dim']}"
            )
        feature_dim = int(config["feature_dim"])
        source_dims = {str(k): int(v) for k, v in saved["domain_input_dims"].items()}
        pretrained = MDGFMPretrainModel(
            source_dims,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            dropout=float(config["dropout"]),
        )
        pretrained.load_state_dict(saved["model"], strict=True)
        self.target_domain = str(saved["target_domain"])
        self.source_domains = tuple(str(item) for item in saved["source_domains"])
        self.projector = FixedFeatureProjector(input_dim, feature_dim)
        self.backbone = pretrained.backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self.register_buffer(
            "source_input_prompts",
            torch.stack([pretrained.prompts[key].input_prompt.detach() for key in self.source_domains]),
        )
        self.register_buffer(
            "source_balance_prompts",
            torch.stack([pretrained.prompts[key].balance_prompt.detach() for key in self.source_domains]),
        )
        self.register_buffer(
            "source_output_prompts",
            torch.stack([pretrained.prompts[key].output_prompt.detach() for key in self.source_domains]),
        )
        self.source_mix_logits = nn.Parameter(torch.zeros(len(self.source_domains)))
        self.branch_mix_logits = nn.Parameter(torch.tensor([0.0, 0.0]))
        self.topology_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.target_prompt = PromptParameters(feature_dim, hidden_dim)


        self.target_topology_projector = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim), nn.ReLU(), nn.Linear(feature_dim, feature_dim)
        )
        self._dropout = float(config["dropout"])

    def train(self, mode: bool = True):
        super().train(mode)

        self.backbone.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mapped = self.projector(x)
        source_weights = torch.softmax(self.source_mix_logits, dim=0)
        source_input = source_weights @ self.source_input_prompts
        source_balance = source_weights @ self.source_balance_prompts
        source_output = source_weights @ self.source_output_prompts
        source_view = F.relu(mapped * source_input * self.backbone.shared_prompt)
        target_view = F.relu(mapped * self.target_prompt.input_prompt)
        branch = torch.softmax(self.branch_mix_logits, dim=0)
        features = branch[0] * source_view + branch[1] * target_view

        topology_input = torch.cat([features, _neighbor_mean(features, edge_index)], dim=-1)
        balance = branch[0] * source_balance + branch[1] * self.target_prompt.balance_prompt
        topology = F.normalize(self.target_topology_projector(topology_input * balance), dim=-1)
        refined_weight = self.backbone.refined_edge_weights(topology, edge_index, edge_weight)
        observed_state = self.backbone.gcn(features, edge_index, edge_weight)
        refined_state = self.backbone.gcn(features, edge_index, refined_weight)
        alpha = torch.sigmoid(self.topology_mix_logit)
        state = (1.0 - alpha) * observed_state + alpha * refined_state
        output_prompt = branch[0] * source_output + branch[1] * self.target_prompt.output_prompt
        return state * output_prompt

    def trainable_adapter_parameters(self) -> Iterable[nn.Parameter]:
        return (parameter for parameter in self.parameters() if parameter.requires_grad)
