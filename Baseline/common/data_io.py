from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from .protocol import INTERNAL_DATASETS, resolve_case


NODE_PROCESSED = INTERNAL_DATASETS["T1"]
EDGE_PROCESSED = INTERNAL_DATASETS["T2"]
GRAPH_PROCESSED = INTERNAL_DATASETS["T3"]


class MemoryCheckpoint:
    def __init__(self) -> None:
        self._buffer: BytesIO | None = None

    def save(self, payload: dict[str, Any]) -> None:
        import torch

        buffer = BytesIO()
        torch.save(payload, buffer)
        self._buffer = buffer

    def load(self) -> dict[str, Any]:
        import torch

        if self._buffer is None:
            raise RuntimeError("No checkpoint was selected by validation.")
        self._buffer.seek(0)
        return torch.load(self._buffer, map_location="cpu", weights_only=False)


def save_best_state(
    checkpoint: MemoryCheckpoint, model: Any, head: Any,
    *, thresholds: dict[str, float] | None = None,
) -> None:
    payload: dict[str, Any] = {"model": model.state_dict(), "head": head.state_dict()}
    if thresholds is not None:
        payload["thresholds"] = thresholds
    checkpoint.save(payload)


def restore_best_state(checkpoint: MemoryCheckpoint, model: Any, head: Any) -> dict[str, Any]:
    saved = checkpoint.load()
    model.load_state_dict(saved["model"])
    head.load_state_dict(saved["head"])
    return saved


def data_path(root: Path, task: str, dataset: str) -> Path:
    path = resolve_case(task, dataset).artifact(root)
    if not path.is_file():
        raise FileNotFoundError(f"Missing GWM-Zero data: {path}. Download it to data/processed/.")
    return path


class StructureSnapshots:
    def __init__(self, source: Path, *, split: str | None, cache_transitions: bool) -> None:
        from gwm.data.transition_cache import DEFAULT_TRANSITION_CACHE_BYTES, TransitionRecordCache
        from gwm.data.transition_dataset import GraphTransitionDataset

        self.base = GraphTransitionDataset(source, split=split)
        self.metadata = dict(self.base.metadata)
        self._cache = TransitionRecordCache(DEFAULT_TRANSITION_CACHE_BYTES) if cache_transitions else None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        key = ("transition", index)
        if self._cache is not None:
            saved = self._cache.get(key)
            if saved is not None:
                return saved
        transition = dict(self.base[index])
        for field in ("edge_weight_t", "edge_weight_next"):
            if field in transition:
                transition[field] = None
        return transition if self._cache is None else self._cache.put(key, transition)


def snapshot_dataset(
    source: Path,
    *,
    task: str,
    dataset: str,
    split: str | None,
    edge_input: str,
    cache_transitions: bool = True,
) -> Any:
    from gwm.data.action_benchmark import ACTION_BENCHMARK_DATASETS, ActionBenchmarkTransitionDataset

    if task == "node_state" and dataset not in ACTION_BENCHMARK_DATASETS.get(task, ()):
        if edge_input != "binary":
            raise ValueError("T3 uses binary edge input.")
        return StructureSnapshots(source, split=split, cache_transitions=cache_transitions)
    if dataset not in ACTION_BENCHMARK_DATASETS[task]:
        key = "T2" if task == "topology" else "T1"
        dataset = resolve_case(key, dataset).dataset
    return ActionBenchmarkTransitionDataset(
        source, task=task, dataset=dataset, split=split, edge_input=edge_input,
        cache_transitions=cache_transitions,
    )
