from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch


def _as_numpy(value: torch.Tensor | np.ndarray | Iterable[float]) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def binary_f1(labels: torch.Tensor, scores: torch.Tensor, threshold: float) -> float:
    target = _as_numpy(labels).astype(bool).reshape(-1)
    prediction = (_as_numpy(scores).reshape(-1) >= float(threshold))
    hits = int(np.logical_and(target, prediction).sum())
    denominator = int(target.sum()) + int(prediction.sum())
    return float(2 * hits / denominator) if denominator else 1.0


def choose_f1_threshold(
    labels: torch.Tensor, scores: torch.Tensor, *, fallback: float = 0.5
) -> float:
    target = _as_numpy(labels).astype(bool).reshape(-1)
    prediction = _as_numpy(scores).reshape(-1)
    if target.size == 0 or np.unique(target).size < 2:
        return float(fallback)
    unique = np.unique(prediction)
    if unique.size > 256:
        unique = np.quantile(unique, np.linspace(0.0, 1.0, 257))
    candidates = np.unique(np.concatenate([[0.0, 0.5, 1.0], unique]))


    order = np.argsort(prediction, kind="stable")
    sorted_prediction = prediction[order]
    sorted_target = target[order].astype(np.int64, copy=False)
    suffix_hits = np.empty(sorted_target.size + 1, dtype=np.int64)
    suffix_hits[-1] = 0
    suffix_hits[:-1] = np.cumsum(sorted_target[::-1], dtype=np.int64)[::-1]
    starts = np.searchsorted(sorted_prediction, candidates, side="left")
    predicted_counts = sorted_target.size - starts
    hits = suffix_hits[starts]
    denominators = int(target.sum()) + predicted_counts
    values = np.divide(
        2.0 * hits,
        denominators,
        out=np.ones_like(candidates, dtype=np.float64),
        where=denominators != 0,
    )

    return float(candidates[int(np.argmax(values))])


def set_f1(predicted: set[int], target: set[int]) -> float:
    hits = len(predicted & target)
    denominator = len(predicted) + len(target)
    return float(2 * hits / denominator) if denominator else 1.0


def ndcg_sum_and_count(
    prediction: torch.Tensor,
    target: torch.Tensor,
    k: int = 10,
    *,
    batch_size: int = 4096,
) -> tuple[float, int]:
    if prediction.numel() == 0:
        return 0.0, 0
    from sklearn.metrics import ndcg_score

    predicted = _as_numpy(prediction)
    truth = _as_numpy(target)
    valid = np.abs(truth).sum(axis=1) != 0.0
    predicted = predicted[valid]
    truth = truth[valid]
    count = int(truth.shape[0])
    if count == 0:
        return 0.0, 0
    total = 0.0
    for start in range(0, count, int(batch_size)):
        stop = min(start + int(batch_size), count)
        total += float(ndcg_score(truth[start:stop], predicted[start:stop], k=k)) * (
            stop - start
        )
    return total, count


def regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> dict[str, float]:
    if prediction.numel() == 0:
        return {"mae": 0.0, "rmse": 0.0}
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be supplied together.")
    if mean is not None and std is not None:
        mean = mean.to(device=prediction.device, dtype=prediction.dtype)
        std = std.to(device=prediction.device, dtype=prediction.dtype).clamp_min(1e-4)
        prediction = (prediction - mean) / std
        target = (target - mean) / std
    error = (prediction.detach().float() - target.detach().float()).reshape(-1)
    return {
        "mae": float(error.abs().mean().cpu()),
        "rmse": float(error.square().mean().sqrt().cpu()),
    }


def change_regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_classes: torch.Tensor,
    *,
    std: torch.Tensor,
) -> dict[str, float]:
    if prediction.shape != target.shape or target_classes.shape != target.shape:
        raise ValueError("prediction, target and target_classes must have equal shapes.")
    scale = std.to(device=prediction.device, dtype=prediction.dtype).clamp_min(1e-4)
    error = (prediction - target) / scale
    maes: list[torch.Tensor] = []
    rmses: list[torch.Tensor] = []
    for descriptor in range(target.shape[-1]):
        changed = target_classes[..., descriptor].ne(1)
        if bool(changed.any()):
            values = error[..., descriptor][changed]
            maes.append(values.abs().mean())
            rmses.append(values.square().mean().sqrt())
    if not maes:
        return {"change_mae": 0.0, "change_rmse": 0.0}
    return {
        "change_mae": float(torch.stack(maes).mean().cpu()),
        "change_rmse": float(torch.stack(rmses).mean().cpu()),
    }


def change_macro_f1(labels: torch.Tensor, prediction: torch.Tensor) -> float:
    from sklearn.metrics import f1_score
    target = _as_numpy(labels); predicted = _as_numpy(prediction)
    if target.size == 0:
        return 0.0
    if target.ndim == 1:
        target = target[:, None]; predicted = predicted[:, None]
    values: list[float] = []
    for descriptor in range(target.shape[-1]):
        y_true = target[..., descriptor].reshape(-1)
        y_pred = predicted[..., descriptor].reshape(-1)
        supported = [label for label in (0, 2) if np.any(y_true == label) or np.any(y_pred == label)]
        if supported:
            values.append(float(f1_score(y_true, y_pred, labels=supported, average="macro", zero_division=0)))
    return float(np.mean(values)) if values else 0.0


def temporal_change_macro_f1(labels: list[torch.Tensor], predictions: list[torch.Tensor]) -> float:
    if not labels or len(labels) != len(predictions):
        return 0.0
    return float(np.mean([change_macro_f1(target, predicted) for target, predicted in zip(labels, predictions)]))


_TEST_METRICS = {
    "node": (
        ("Add. F1", "addition.f1"),
        ("Rem. F1", "removal.f1"),
        ("Sem. F1", "semantic.f1"),
        ("NDCG@10", "property_ndcg_at_10"),
        ("Changed-NDCG@10", "changed_ndcg_at_10"),
    ),
    "edge": (
        ("Add. F1", "addition_f1"),
        ("Rem. F1", "removal_f1"),
        ("Change Macro-F1", "change_only_macro_f1"),
    ),
    "graph": (
        ("Change MAE", "change_mae"),
        ("Change RMSE", "change_rmse"),
        ("MAE", "mae"),
        ("RMSE", "rmse"),
        ("Change Macro-F1", "change_macro_f1"),
    ),
}


def print_test_metrics(task: str, dataset: str, seed: int, test: dict[str, Any]) -> None:
    values = []
    for label, key in _TEST_METRICS[task]:
        value = test
        for field in key.split("."):
            value = value[field]
        values.append(f"{label}={float(value):.4f}")
    print(f"[TEST/{task}/{dataset}/s{seed}] " + " | ".join(values), flush=True)
