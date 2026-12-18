from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch


from .data_io import (
    EDGE_PROCESSED, GRAPH_PROCESSED, NODE_PROCESSED,
    data_path, snapshot_dataset,
)
from gwm.data.node_property_transition import (
    NodePropertyTransitionDataset, fit_semantic_change_threshold, semantic_change_labels,
)


class NodeTaskSequence(Sequence[dict[str, Any]]):

    def __init__(
        self,
        benchmark_root: Path,
        dataset: str,
        *,
        construction_seed: int,
        construction_scale: float,
        construction_rate_floor: float,
        construction_strategy: str,
        construction_contrastive_addition_negatives: bool = False,
        include_observed_degree: bool = False,
        cache_transitions: bool = True,
    ) -> None:
        if dataset not in NODE_PROCESSED:
            raise ValueError(f"T1 supports: {', '.join(NODE_PROCESSED)}")
        self.semantic_change_labels = semantic_change_labels
        self.fit_semantic_change_threshold = fit_semantic_change_threshold
        self.dataset_name = dataset
        self.source = data_path(benchmark_root, "T1", dataset)
        self.base = NodePropertyTransitionDataset(
            self.source,
            dataset=dataset,
            split=None,
            semi_synthetic_node_edits=True,
            construction_seed=int(construction_seed),
            construction_scale=float(construction_scale),
            construction_rate_floor=float(construction_rate_floor),
            construction_strategy=str(construction_strategy),
            construction_contrastive_addition_negatives=bool(
                construction_contrastive_addition_negatives
            ),
            include_observed_degree=bool(include_observed_degree),
            cache_transitions=bool(cache_transitions),
        )
        self.metadata = dict(self.base.metadata)


        self._semantic_label_cache: dict[
            tuple[int, float, int], torch.Tensor
        ] = {}

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:


        transition_ids = self.base.base.indices
        transition_id = int(transition_ids[index])
        return self.base.forecast_transition(transition_id)

    def indices(self, split: str) -> list[int]:


        transition_ids = self.base.base.indices
        snapshots = self.base.base.snapshots
        return [
            index
            for index, transition_id in enumerate(transition_ids)
            if str(snapshots[int(transition_id) + 1]["split"]) == split
        ]

    def prepared_transition(
        self,
        index: int,
        *,
        semantic_threshold: float,
        semantic_topk: int,
    ) -> dict[str, Any]:

        transition = self[index]
        transition_id = int(transition["transition_id"])
        cache_key = (transition_id, float(semantic_threshold), int(semantic_topk))
        labels = self._semantic_label_cache.get(cache_key)
        if labels is None:
            labels, _distance = self.semantic_change_labels(
                transition["semantic_current"],
                transition["semantic_next"],
                threshold=float(semantic_threshold),
                topk=int(semantic_topk),
            )
            labels = labels.to(torch.float32)
            self._semantic_label_cache[cache_key] = labels
        transition["_semantic_change_labels"] = labels
        return transition


class SnapshotTaskSequence(Sequence[dict[str, Any]]):

    def __init__(
        self,
        benchmark_root: Path,
        task: str,
        dataset: str,
        *,
        edge_input: str = "binary",
    ) -> None:
        if task == "edge":
            registry = EDGE_PROCESSED
            source_task = "topology"
        elif task == "graph":
            registry = GRAPH_PROCESSED


            source_task = "node_state"
        else:
            raise ValueError("task must be edge or graph")
        if edge_input not in {"binary", "weighted"}:
            raise ValueError("edge_input must be binary or weighted")
        if dataset not in registry:
            raise ValueError(f"{task} supports: {', '.join(registry)}")
        self.dataset_name = dataset
        self.source = data_path(benchmark_root, "T2" if task == "edge" else "T3", dataset)
        self.base = snapshot_dataset(
            self.source,
            task=source_task,
            dataset=dataset,
            split=None,
            edge_input=edge_input,
        )
        self.metadata = dict(self.base.metadata)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.base[index]

    def indices(self, split: str) -> list[int]:


        underlying = self.base.base
        transition_ids = underlying.indices
        if hasattr(underlying, "_target_split"):
            return [
                index
                for index, transition_id in enumerate(transition_ids)
                if str(underlying._target_split(int(transition_id))) == split
            ]
        snapshots = underlying.snapshots
        return [
            index
            for index, transition_id in enumerate(transition_ids)
            if str(snapshots[int(transition_id) + 1]["split"]) == split
        ]


def move_transition(transition: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in transition.items()
    }


def edge_codes(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=edge_index.device)
    return torch.unique(edge_index[0].long() * int(num_nodes) + edge_index[1].long())


def decode_edge_codes(codes: torch.Tensor, num_nodes: int) -> torch.Tensor:
    codes = codes.long()
    if codes.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=codes.device)
    return torch.stack([codes // int(num_nodes), codes % int(num_nodes)], dim=0)


def edge_difference_targets(
    transition: dict[str, Any], num_nodes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    current = edge_codes(transition["edge_index_t"], num_nodes)
    following = edge_codes(transition["edge_index_next"], num_nodes)
    current_set = set(current.detach().cpu().tolist())
    following_set = set(following.detach().cpu().tolist())
    additions = torch.tensor(
        sorted(following_set - current_set), dtype=torch.long, device=current.device
    )
    removals = torch.tensor(
        sorted(current_set - following_set), dtype=torch.long, device=current.device
    )
    return current, additions, removals


def _random_legal_codes(
    *,
    num_nodes: int,
    forbidden: set[int],
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if count <= 0:
        return torch.empty((0,), dtype=torch.long)
    selected: set[int] = set()
    maximum = int(num_nodes) * max(int(num_nodes) - 1, 0) - len(forbidden)
    target = min(int(count), max(maximum, 0))
    attempts = 0
    while len(selected) < target:

        draw = max(32, 2 * (target - len(selected)))
        source = torch.randint(num_nodes, (draw,), generator=generator)
        destination = torch.randint(num_nodes, (draw,), generator=generator)
        for u, v in zip(source.tolist(), destination.tolist(), strict=True):
            if u == v:
                continue
            code = int(u) * int(num_nodes) + int(v)
            if code not in forbidden and code not in selected:
                selected.add(code)
                if len(selected) >= target:
                    break
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("Could not sample enough legal negative edge pairs.")
    return torch.tensor(sorted(selected), dtype=torch.long)


def sampled_edge_training_pairs(
    current: torch.Tensor,
    positives: torch.Tensor,
    *,
    num_nodes: int,
    operation: str,
    negative_ratio: int,
    minimum_negatives: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if operation not in {"add_edge", "remove_edge"}:
        raise ValueError("operation must be add_edge or remove_edge")
    current_cpu = set(current.detach().cpu().tolist())
    positives_cpu = set(positives.detach().cpu().tolist())
    positive_count = len(positives_cpu)
    requested_negatives = max(int(minimum_negatives), int(negative_ratio) * positive_count)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if operation == "add_edge":
        negatives = _random_legal_codes(
            num_nodes=num_nodes,
            forbidden=current_cpu | positives_cpu,
            count=requested_negatives,
            generator=generator,
        )
    else:
        candidates = sorted(current_cpu - positives_cpu)
        if candidates:
            order = torch.randperm(len(candidates), generator=generator)
            negatives = torch.tensor(
                [candidates[index] for index in order[:requested_negatives].tolist()],
                dtype=torch.long,
            )
        else:
            negatives = torch.empty((0,), dtype=torch.long)
    positive_tensor = torch.tensor(sorted(positives_cpu), dtype=torch.long)
    codes = torch.cat([positive_tensor, negatives], dim=0)
    labels = torch.cat(
        [torch.ones(positive_tensor.numel()), torch.zeros(negatives.numel())], dim=0
    )
    order = torch.randperm(codes.numel(), generator=generator) if codes.numel() else codes
    return codes.index_select(0, order), labels.index_select(0, order)


def iter_addition_candidates(
    current: torch.Tensor,
    *,
    num_nodes: int,
    source_chunk_size: int,
) -> Iterator[torch.Tensor]:
    current_mask = torch.zeros(int(num_nodes) * int(num_nodes), dtype=torch.bool)
    if current.numel():
        current_mask[current.detach().cpu()] = True
    destination = torch.arange(num_nodes, dtype=torch.long)
    for start in range(0, int(num_nodes), max(1, int(source_chunk_size))):
        source_values = torch.arange(start, min(start + source_chunk_size, num_nodes))
        source = source_values.repeat_interleave(num_nodes)
        repeated_destination = destination.repeat(source_values.numel())
        codes = source * int(num_nodes) + repeated_destination
        legal = source.ne(repeated_destination) & (~current_mask.index_select(0, codes))
        yield torch.stack([source[legal], repeated_destination[legal]], dim=0)


STRUCTURAL_DESCRIPTOR_NAMES = (
    "node_count",
    "edge_count",
    "density",
    "connected_components",
    "clustering_coefficient",
    "triangle_count",
)


def _undirected_nx_graph(edge_index: torch.Tensor):
    import networkx as nx

    graph = nx.Graph()
    if edge_index.numel():
        graph.add_edges_from(
            (int(source), int(destination))
            for source, destination in edge_index.detach().cpu().long().t().tolist()
            if int(source) != int(destination)
        )
    return graph


def _local_descriptor(graph, fixed_nodes: set[int]) -> torch.Tensor:
    import networkx as nx


    active_nodes = [node for node in fixed_nodes if graph.has_node(node)]
    local = graph.subgraph(active_nodes)
    node_count = local.number_of_nodes()
    edge_count = local.number_of_edges()
    density = (2.0 * edge_count / (node_count * (node_count - 1))) if node_count > 1 else 0.0
    components = nx.number_connected_components(local) if node_count else 0
    clustering = nx.average_clustering(local) if node_count else 0.0
    triangles = sum(nx.triangles(local).values()) / 3.0 if node_count else 0.0
    return torch.tensor(
        [node_count, edge_count, density, components, clustering, triangles],
        dtype=torch.float32,
    )


def compute_ego_structural_targets(transition: dict[str, Any]) -> dict[str, torch.Tensor]:
    source_graph = _undirected_nx_graph(transition["edge_index_t"])
    target_graph = _undirected_nx_graph(transition["edge_index_next"])
    published_centres = transition.get("t3_centres")
    if published_centres is None:
        centres = sorted(int(node) for node in source_graph.nodes)
    else:
        centres = sorted(
            int(value)
            for value in published_centres.detach().cpu().long().tolist()
            if source_graph.has_node(int(value))
        )
    source_values: list[torch.Tensor] = []
    target_values: list[torch.Tensor] = []
    for centre in centres:
        source_nodes = {centre, *source_graph.neighbors(centre)}
        target_nodes = (
            {centre, *target_graph.neighbors(centre)}
            if target_graph.has_node(centre)
            else set()
        )
        source_values.append(_local_descriptor(source_graph, source_nodes))
        target_values.append(_local_descriptor(target_graph, target_nodes))
    if not centres:
        empty = torch.empty((0, len(STRUCTURAL_DESCRIPTOR_NAMES)), dtype=torch.float32)
        return {
            "centres": torch.empty((0,), dtype=torch.long),
            "current": empty,
            "next": empty,
            "delta": empty,
        }
    current = torch.stack(source_values, dim=0)
    following = torch.stack(target_values, dim=0)
    return {
        "centres": torch.tensor(centres, dtype=torch.long),
        "current": current,
        "next": following,
        "delta": following - current,
    }


class EgoTargetCache:
    def __init__(self) -> None:
        self.records: dict[int, dict[str, torch.Tensor]] = {}

    def get(self, transition: dict[str, Any]) -> dict[str, torch.Tensor]:
        identifier = int(transition["transition_id"])
        value = self.records.get(identifier)
        if value is None:
            value = compute_ego_structural_targets(transition)
            self.records[identifier] = value
        return value



def fit_structural_statistics(
    sequence: SnapshotTaskSequence,
    cache: EgoTargetCache,
) -> dict[str, torch.Tensor]:
    values: list[torch.Tensor] = []
    train_indices = sequence.indices("train")
    for index in train_indices:
        delta = cache.get(sequence[index])["delta"]
        if delta.numel():
            values.append(delta)
    if not values:
        raise RuntimeError("No non-empty T3 train descriptors were available.")
    stacked = torch.cat(values, dim=0)
    mean = stacked.mean(dim=0)
    std = stacked.std(dim=0, unbiased=False).clamp_min(1e-4)


    tolerance = (0.10 * std).clamp_min(1e-4)
    return {"mean": mean, "std": std, "tolerance": tolerance}


def structural_classes(delta: torch.Tensor, tolerance: torch.Tensor) -> torch.Tensor:
    tolerance = tolerance.to(device=delta.device, dtype=delta.dtype)
    return torch.where(
        delta < -tolerance,
        torch.zeros_like(delta, dtype=torch.long),
        torch.where(delta > tolerance, torch.full_like(delta, 2, dtype=torch.long), torch.ones_like(delta, dtype=torch.long)),
    )
