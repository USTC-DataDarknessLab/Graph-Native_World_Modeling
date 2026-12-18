from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
import math
import os
from pathlib import Path
import random
from typing import Any


_CPU_THREADS = max(1, int(os.environ.get("WORLDGRAPH_CPU_THREADS", "1")))
for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = str(_CPU_THREADS)
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("MKL_DYNAMIC", "FALSE")

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(_CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from ..common.protocol import ROOT
from ..common.data_io import MemoryCheckpoint, restore_best_state, save_best_state

from ..common.benchmark import (
    EDGE_PROCESSED,
    GRAPH_PROCESSED,
    NODE_PROCESSED,
    EgoTargetCache,
    NodeTaskSequence,
    SnapshotTaskSequence,
    decode_edge_codes,
    edge_codes,
    edge_difference_targets,
    fit_structural_statistics,
    iter_addition_candidates,
    move_transition,
    sampled_edge_training_pairs,
    structural_classes,
)
from ..common.metrics import (
    binary_f1,
    change_regression_metrics,
    choose_f1_threshold,
    ndcg_sum_and_count,
    print_test_metrics,
    regression_metrics,
    set_f1,
    temporal_change_macro_f1,
)
from ..common.heads import (
    CausalActionTransition,
    EdgeTaskHeads,
    NodeTaskHeads,
    StructuralTaskHead,
    SupervisedActionController,
)


from .model import GraphJEPAEncoder


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested but CUDA is unavailable.")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _balanced_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits.reshape(-1)
    labels = labels.to(device=logits.device, dtype=logits.dtype).reshape(-1)
    if logits.numel() == 0:
        return logits.sum() * 0.0
    positives = labels.sum()
    negatives = labels.numel() - positives
    if positives > 0 and negatives > 0:
        pos_weight = (negatives / positives).clamp(max=50.0)
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
    return F.binary_cross_entropy_with_logits(logits, labels)


def _normalised_distribution(value: torch.Tensor) -> torch.Tensor:
    value = value.float().clamp_min(0.0)
    return value / value.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def _loss_property(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.numel() == 0:
        return prediction.sum() * 0.0
    target = _normalised_distribution(target).to(prediction.device)
    return -(target * prediction.clamp_min(1e-8).log()).sum(dim=-1).mean()


def _evaluation_rollout_indices(
    sequence: NodeTaskSequence | SnapshotTaskSequence,
    *,
    split: str,
    history_length: int,
) -> tuple[range, set[int]]:
    target_indices = sequence.indices(split)
    if not target_indices:
        raise RuntimeError(f"No {split} transitions are available.")
    start = max(0, target_indices[0] - max(0, int(history_length) - 1))
    return range(start, target_indices[-1] + 1), set(target_indices)


class BaselineModel(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        history: int,
        *,
        num_patches: int,
        patch_rw_dim: int,
        num_targets: int,
        num_gnn_layers: int,
        num_mixer_layers: int,
    ) -> None:
        super().__init__()
        self.encoder = GraphJEPAEncoder(
            input_dim,
            hidden_dim,
            num_patches=num_patches,
            patch_rw_dim=patch_rw_dim,
            num_targets=num_targets,
            num_layers=num_gnn_layers,
            num_mixer_layers=num_mixer_layers,
        )
        self.controller = SupervisedActionController(hidden_dim, action_dim)
        self.transition = CausalActionTransition(hidden_dim, action_dim, history)
        self.encoder_frozen = False

    def freeze_encoder(self) -> None:
        self.encoder_frozen = True
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def reset_history(self) -> None:
        self.transition.reset_history()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        task: str,
        *,
        edge_weight: torch.Tensor | None = None,
        snapshot_id: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.encoder_frozen:
            with torch.no_grad():
                state = self.encoder(
                    x, edge_index, edge_weight, cache_key=snapshot_id
                )
            state = state.detach()
        else:
            state = self.encoder(x, edge_index, edge_weight, cache_key=snapshot_id)
        if task == "node":
            controller_logits, action = self.controller.node_action(state)
            output_key = "controller_node_logits"
        elif task == "edge":
            controller_logits, action = self.controller.edge_action(state)
            output_key = "controller_edge_endpoint_logits"
        elif task == "graph":
            controller_logits, action = self.controller.subgraph_action(state)
            output_key = "controller_subgraph_logits"
        else:
            raise ValueError(f"Unknown task {task!r}")
        future_state = self.transition(state, action)
        return {
            "state": state,
            "future_state": future_state,
            output_key: controller_logits,
        }


def _new_model(args: argparse.Namespace, input_dim: int, device: torch.device) -> BaselineModel:
    return BaselineModel(
        input_dim,
        args.hidden_dim,
        args.action_dim,
        args.history_length,
        num_patches=args.jepa_num_patches,
        patch_rw_dim=args.jepa_patch_rw_dim,
        num_targets=args.jepa_num_targets,
        num_gnn_layers=args.jepa_gnn_layers,
        num_mixer_layers=args.jepa_mixer_layers,
    ).to(device)


def _source_snapshot(
    sequence: NodeTaskSequence | SnapshotTaskSequence,
    index: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    transition = sequence[index]
    edge_weight = transition.get("edge_weight_t")
    return (
        transition["x_t"].to(device),
        transition["edge_index_t"].to(device),
        edge_weight.to(device) if torch.is_tensor(edge_weight) else None,
        int(transition["transition_id"]),
    )


def _pretrain_graphjepa(
    model: BaselineModel,
    sequence: NodeTaskSequence | SnapshotTaskSequence,
    train_indices: list[int],
    *,
    args: argparse.Namespace,
    seed: int,
    device: torch.device,
) -> None:
    if not train_indices:
        raise RuntimeError("Graph-JEPA pretraining requires training transitions.")
    first_x, first_edges, _first_weight, _first_id = _source_snapshot(
        sequence, train_indices[0], torch.device("cpu")
    )
    model.encoder.fit_partition(first_edges, first_x.shape[0])

    if len(train_indices) == 1:
        pretrain_indices = list(train_indices)
        validation_indices = list(train_indices)
    else:
        validation_count = max(
            1, int(math.ceil(len(train_indices) * float(args.pretrain_val_fraction)))
        )
        validation_count = min(validation_count, len(train_indices) - 1)
        pretrain_indices = train_indices[:-validation_count]
        validation_indices = train_indices[-validation_count:]

    optimizer = torch.optim.AdamW(
        model.encoder.pretrain_parameters(),
        lr=args.pretrain_lr,
        weight_decay=args.pretrain_weight_decay,
    )
    checkpoint = MemoryCheckpoint()
    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    total_steps = max(1, int(args.pretrain_epochs) * len(pretrain_indices))
    step = 0
    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(int(seed) * 1_000_003 + 17)

    for epoch in range(1, int(args.pretrain_epochs) + 1):
        model.encoder.train()
        train_total = 0.0
        for index in pretrain_indices:
            x, edge_index, edge_weight, snapshot_id = _source_snapshot(
                sequence, index, device
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model.encoder.pretraining_loss(
                x, edge_index, edge_weight, generator=train_generator,
                cache_key=snapshot_id,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.encoder.pretrain_parameters(), args.grad_clip
            )
            optimizer.step()
            momentum = args.pretrain_ema_start + (
                1.0 - args.pretrain_ema_start
            ) * (step / max(total_steps - 1, 1))
            model.encoder.ema_update(momentum)
            step += 1
            train_total += float(loss.detach().cpu())

        model.encoder.eval()
        validation_total = 0.0
        with torch.no_grad():
            for index in validation_indices:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(seed) * 10_000_019 + int(index))
                x, edge_index, edge_weight, snapshot_id = _source_snapshot(
                    sequence, index, device
                )
                validation_total += float(
                    model.encoder.pretraining_loss(
                        x, edge_index, edge_weight, generator=generator,
                        cache_key=snapshot_id,
                    ).cpu()
                )
        train_loss = train_total / len(pretrain_indices)
        validation_loss = validation_total / len(validation_indices)
        print(
            f"[PRETRAIN/{args.task}/{args.dataset}/s{seed}] epoch={epoch} "
            f"train={train_loss:.6f} val={validation_loss:.6f}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            checkpoint.save({"encoder": model.encoder.state_dict()})
        else:
            stale += 1
            if stale >= args.pretrain_patience:
                break

    saved = checkpoint.load()
    model.encoder.load_state_dict(saved["encoder"])
    model.freeze_encoder()
    print(
        f"[PRETRAIN-SELECTED/{args.task}/{args.dataset}/s{seed}] "
        f"epoch={best_epoch} val={best_loss:.6f} encoder_frozen=true",
        flush=True,
    )


def _downstream_parameters(model: BaselineModel, head: nn.Module) -> list[nn.Parameter]:
    return [
        parameter
        for parameter in [*model.parameters(), *head.parameters()]
        if parameter.requires_grad
    ]


def _node_targets(
    transition: dict[str, Any],
    sequence: NodeTaskSequence,
    *,
    semantic_threshold: float,
    semantic_topk: int,
) -> dict[str, torch.Tensor]:
    active = transition["node_active_t"].to(torch.bool)
    eligible = transition.get("node_edit_eligible_mask")
    if eligible is None:
        eligible = torch.ones_like(active, dtype=torch.bool)
    else:
        eligible = eligible.to(torch.bool)
    addition_candidates = (~active) & eligible
    removal_candidates = active & eligible


    semantic_candidates = transition["semantic_comparable_mask"].to(torch.bool)
    semantic_labels = transition.get("_semantic_change_labels")
    if semantic_labels is None:
        semantic_labels, _distance = sequence.semantic_change_labels(
            transition["semantic_current"],
            transition["semantic_next"],
            threshold=float(semantic_threshold),
            topk=int(semantic_topk),
        )
    return {
        "addition_candidates": addition_candidates,
        "addition_labels": transition["node_added"].to(torch.float32),
        "removal_candidates": removal_candidates,
        "removal_labels": transition["node_removed"].to(torch.float32),
        "semantic_ids": transition["semantic_node_ids"].long(),
        "semantic_candidates": semantic_candidates,
        "semantic_labels": semantic_labels.to(torch.float32),
        "property_current": transition["semantic_current"].float(),
        "property_target": transition["semantic_next"].float(),
    }


def _node_forward(
    model: BaselineModel,
    head: NodeTaskHeads,
    transition: dict[str, Any],
    sequence: NodeTaskSequence,
    *,
    semantic_threshold: float,
    semantic_topk: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    target = _node_targets(
        transition,
        sequence,
        semantic_threshold=semantic_threshold,
        semantic_topk=semantic_topk,
    )
    outputs = model(
        transition["x_t"],
        transition["edge_index_t"],
        "node",
        edge_weight=transition.get("edge_weight_t"),
        snapshot_id=int(transition["transition_id"]),
    )
    task = head(
        outputs["future_state"],
        property_node_ids=target["semantic_ids"],
    )
    residual = task["property_residual"]
    reference = _normalised_distribution(target["property_current"])
    property_prediction = torch.softmax(torch.log(reference.clamp_min(1e-8)) + residual, dim=-1)
    task["property_prediction"] = property_prediction
    return outputs, task, target


def _node_losses(
    outputs: dict[str, torch.Tensor],
    task: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    *,
    action_weight: float,
) -> torch.Tensor:
    add_mask = target["addition_candidates"]
    remove_mask = target["removal_candidates"]
    semantic_mask = target["semantic_candidates"]
    add = _balanced_bce(task["addition"][add_mask], target["addition_labels"][add_mask])
    remove = _balanced_bce(task["removal"][remove_mask], target["removal_labels"][remove_mask])
    semantic = _balanced_bce(
        task["semantic"][semantic_mask],
        target["semantic_labels"][semantic_mask],
    )
    property_loss = _loss_property(task["property_prediction"], target["property_target"])
    controller = outputs["controller_node_logits"]
    action_add = _balanced_bce(controller[add_mask, 0], target["addition_labels"][add_mask])
    action_remove = _balanced_bce(controller[remove_mask, 1], target["removal_labels"][remove_mask])
    action_semantic = _balanced_bce(
        controller.index_select(0, target["semantic_ids"])[:, 2][semantic_mask],
        target["semantic_labels"][semantic_mask],
    )
    action = action_add + action_remove + action_semantic
    total = add + remove + semantic + property_loss + float(action_weight) * action
    return total


@torch.no_grad()
def _evaluate_node(
    model: BaselineModel,
    head: NodeTaskHeads,
    sequence: NodeTaskSequence,
    *,
    split: str,
    device: torch.device,
    semantic_threshold: float,
    semantic_topk: int,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    model.eval()
    head.eval()
    model.reset_history()
    records: dict[str, list[torch.Tensor]] = {
        "addition_labels": [], "addition_scores": [],
        "removal_labels": [], "removal_scores": [],
        "semantic_labels": [], "semantic_scores": [],
    }
    property_ndcg_sum = 0.0
    property_ndcg_rows = 0
    changed_ndcg_sum = 0.0
    changed_ndcg_rows = 0
    rollout_indices, target_indices = _evaluation_rollout_indices(
        sequence,
        split=split,
        history_length=model.transition.history_length,
    )
    reached = 0
    for index in rollout_indices:
        raw = sequence.prepared_transition(
            index,
            semantic_threshold=semantic_threshold,
            semantic_topk=semantic_topk,
        )
        transition = move_transition(raw, device)
        outputs, task, target = _node_forward(
            model, head, transition, sequence,
            semantic_threshold=semantic_threshold,
            semantic_topk=semantic_topk,
        )
        del outputs
        if index not in target_indices:
            continue
        reached += 1
        add_mask = target["addition_candidates"]
        remove_mask = target["removal_candidates"]
        semantic_mask = target["semantic_candidates"]
        records["addition_labels"].append(target["addition_labels"][add_mask].cpu())
        records["addition_scores"].append(torch.sigmoid(task["addition"][add_mask]).cpu())
        records["removal_labels"].append(target["removal_labels"][remove_mask].cpu())
        records["removal_scores"].append(torch.sigmoid(task["removal"][remove_mask]).cpu())
        records["semantic_labels"].append(target["semantic_labels"][semantic_mask].cpu())
        records["semantic_scores"].append(
            torch.sigmoid(task["semantic"][semantic_mask]).cpu()
        )
        ndcg_sum, ndcg_rows = ndcg_sum_and_count(
            task["property_prediction"], target["property_target"], k=10
        )
        property_ndcg_sum += ndcg_sum
        property_ndcg_rows += ndcg_rows


        changed_rows = target["semantic_labels"].to(torch.bool) & semantic_mask
        if bool(changed_rows.any()):
            ndcg_sum, ndcg_rows = ndcg_sum_and_count(
                task["property_prediction"][changed_rows],
                target["property_target"][changed_rows],
                k=10,
            )
            changed_ndcg_sum += ndcg_sum
            changed_ndcg_rows += ndcg_rows
    if not any(records.values()):
        raise RuntimeError(f"No {split} node-task transitions were evaluated.")
    merged = {key: torch.cat(values) if values else torch.empty((0,)) for key, values in records.items()}
    if thresholds is None:
        thresholds = {
            "addition": choose_f1_threshold(merged["addition_labels"], merged["addition_scores"]),
            "removal": choose_f1_threshold(merged["removal_labels"], merged["removal_scores"]),
            "semantic": choose_f1_threshold(merged["semantic_labels"], merged["semantic_scores"]),
        }
    return {
        "transitions": reached,
        "thresholds": thresholds,
        "addition": {
            "f1": binary_f1(merged["addition_labels"], merged["addition_scores"], thresholds["addition"]),
        },
        "removal": {
            "f1": binary_f1(merged["removal_labels"], merged["removal_scores"], thresholds["removal"]),
        },
        "semantic": {
            "f1": binary_f1(merged["semantic_labels"], merged["semantic_scores"], thresholds["semantic"]),
        },
        "property_ndcg_at_10": (
            property_ndcg_sum / property_ndcg_rows if property_ndcg_rows else 0.0
        ),
        "changed_ndcg_at_10": (
            changed_ndcg_sum / changed_ndcg_rows if changed_ndcg_rows else 0.0
        ),
    }


def _train_node(
    args: argparse.Namespace,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    sequence = NodeTaskSequence(
        args.benchmark_root,
        args.dataset,
        construction_seed=seed,
        construction_scale=args.construction_scale,
        construction_rate_floor=args.construction_rate_floor,
        construction_strategy=args.construction_strategy,
        construction_contrastive_addition_negatives=(
            args.construction_contrastive_addition_negatives
        ),
        include_observed_degree=args.observed_degree_feature,
        cache_transitions=args.cache_node_transitions,
    )
    threshold_info = sequence.fit_semantic_change_threshold(
        sequence.base, topk=args.semantic_topk, quantile=args.semantic_quantile
    )
    semantic_threshold = float(threshold_info["threshold"])
    sample = sequence[0]
    model = _new_model(args, sample["x_t"].shape[1], device)
    head = NodeTaskHeads(args.hidden_dim, sample["semantic_next"].shape[1]).to(device)
    train_indices = sequence.indices("train")
    if not train_indices:
        raise RuntimeError("No T1 training transitions are available.")
    _pretrain_graphjepa(
        model, sequence, train_indices, args=args, seed=seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        _downstream_parameters(model, head), lr=args.lr, weight_decay=args.weight_decay
    )
    checkpoint = MemoryCheckpoint()
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train(); model.reset_history()
        total_loss = 0.0
        for index in train_indices:
            transition = move_transition(
                sequence.prepared_transition(
                    index,
                    semantic_threshold=semantic_threshold,
                    semantic_topk=args.semantic_topk,
                ),
                device,
            )
            outputs, task, target = _node_forward(
                model, head, transition, sequence,
                semantic_threshold=semantic_threshold, semantic_topk=args.semantic_topk,
            )
            loss = _node_losses(outputs, task, target, action_weight=args.action_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(_downstream_parameters(model, head), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
        if epoch % args.val_every:
            continue
        validation = _evaluate_node(
            model, head, sequence, split="val", device=device,
            semantic_threshold=semantic_threshold, semantic_topk=args.semantic_topk,
        )
        score = float(sum([
            validation["addition"]["f1"], validation["removal"]["f1"],
            validation["semantic"]["f1"], validation["property_ndcg_at_10"],
        ]) / 4.0)
        print(f"[T1/{args.dataset}/s{seed}] epoch={epoch} loss={total_loss / len(train_indices):.5f} val={score:.5f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_best_state(checkpoint, model, head, thresholds=validation["thresholds"])
        else:
            stale += 1
            if stale >= args.patience:
                break
    saved = restore_best_state(checkpoint, model, head)
    thresholds = saved["thresholds"]
    test = _evaluate_node(
        model, head, sequence, split="test", device=device,
        semantic_threshold=semantic_threshold, semantic_topk=args.semantic_topk,
        thresholds=thresholds,
    )
    return {"best_epoch": best_epoch, "best_validation_score": best_score, "test": test}


def _edge_endpoint_labels(
    additions: torch.Tensor, removals: torch.Tensor, num_nodes: int, device: torch.device
) -> torch.Tensor:
    labels = torch.zeros((num_nodes, 4), dtype=torch.float32, device=device)
    for pairs, column in ((additions, 0), (removals, 2)):
        if pairs.numel() == 0:
            continue
        decoded = decode_edge_codes(pairs.to(device), num_nodes)
        labels[decoded[0], column] = 1.0
        labels[decoded[1], column + 1] = 1.0
    return labels


def _edge_training_loss(
    model: BaselineModel,
    head: EdgeTaskHeads,
    transition: dict[str, Any],
    *,
    num_nodes: int,
    seed: int,
    args: argparse.Namespace,
) -> torch.Tensor:
    current, additions, removals = edge_difference_targets(transition, num_nodes)
    outputs = model(
        transition["x_t"],
        transition["edge_index_t"],
        "edge",
        edge_weight=transition.get("edge_weight_t"),
        snapshot_id=int(transition["transition_id"]),
    )
    state = outputs["future_state"]
    total = state.sum() * 0.0
    for offset, (operation, positives) in enumerate((("add_edge", additions), ("remove_edge", removals))):
        codes, labels = sampled_edge_training_pairs(
            current, positives, num_nodes=num_nodes, operation=operation,
            negative_ratio=args.edge_negative_ratio,
            minimum_negatives=args.edge_minimum_negatives,
            seed=seed + 10_007 * int(transition["transition_id"]) + offset,
        )
        pairs = decode_edge_codes(codes, num_nodes).to(state.device)
        labels = labels.to(state.device)
        task_logits = head.pair_logits(state, pairs, operation)
        controller_logits = model.controller.edge_pair_logits(outputs["state"], pairs, operation)
        task_loss = _balanced_bce(task_logits, labels)
        controller_loss = _balanced_bce(controller_logits, labels)
        total = total + task_loss + float(args.action_weight) * controller_loss
    endpoint_targets = _edge_endpoint_labels(additions, removals, num_nodes, state.device)
    endpoint_loss = _balanced_bce(outputs["controller_edge_endpoint_logits"], endpoint_targets)
    count_target = torch.log1p(torch.tensor([additions.numel(), removals.numel()], dtype=state.dtype, device=state.device))
    count_loss = F.mse_loss(head.count_log1p(state), count_target)
    total = total + float(args.action_weight) * endpoint_loss + float(args.count_weight) * count_loss
    return total


@torch.no_grad()
def _top_pairs(
    scorer: Callable[[torch.Tensor], torch.Tensor],
    pair_batches: Iterator[torch.Tensor],
    *,
    count: int,
    device: torch.device,
    num_nodes: int,
) -> set[int]:
    if count <= 0:
        return set()
    kept_scores = torch.empty((0,), device=device)
    kept_codes = torch.empty((0,), dtype=torch.long, device=device)
    for pairs_cpu in pair_batches:
        if pairs_cpu.numel() == 0:
            continue
        pairs = pairs_cpu.to(device)
        scores = scorer(pairs)
        codes = pairs[0].long() * int(num_nodes) + pairs[1].long()
        if kept_scores.numel():
            scores = torch.cat([kept_scores, scores], dim=0)
            codes = torch.cat([kept_codes, codes], dim=0)
        keep = min(int(count), int(scores.numel()))
        values, order = torch.topk(scores, k=keep)
        kept_scores, kept_codes = values, codes.index_select(0, order)
    return set(kept_codes.detach().cpu().tolist())


@torch.no_grad()
def _evaluate_edge(
    model: BaselineModel,
    head: EdgeTaskHeads,
    sequence: SnapshotTaskSequence,
    *,
    split: str,
    device: torch.device,
    candidate_source_chunk: int,
) -> dict[str, Any]:
    model.eval(); head.eval(); model.reset_history()
    add_pred: set[tuple[int, int]] = set(); add_true: set[tuple[int, int]] = set()
    remove_pred: set[tuple[int, int]] = set(); remove_true: set[tuple[int, int]] = set()
    rollout_indices, target_indices = _evaluation_rollout_indices(
        sequence,
        split=split,
        history_length=model.transition.history_length,
    )
    evaluated = 0
    num_nodes = int(sequence.metadata["num_nodes"])
    for index in rollout_indices:
        raw = sequence[index]
        transition = move_transition(raw, device)


        current = edge_codes(transition["edge_index_t"], num_nodes)
        outputs = model(
            transition["x_t"],
            transition["edge_index_t"],
            "edge",
            edge_weight=transition.get("edge_weight_t"),
            snapshot_id=int(transition["transition_id"]),
        )
        if index not in target_indices:
            continue
        evaluated += 1
        state = outputs["future_state"]
        predicted_counts = torch.expm1(head.count_log1p(state)).round().long().clamp_min(0)


        current_count = int(current.numel())
        legal_additions = max(int(num_nodes) * max(int(num_nodes) - 1, 0) - current_count, 0)
        add_count = min(int(predicted_counts[0].item()), legal_additions)
        remove_count = min(int(predicted_counts[1].item()), current_count)
        predicted_add = _top_pairs(
            lambda pairs: head.pair_logits(state, pairs, "add_edge"),
            iter_addition_candidates(current, num_nodes=num_nodes, source_chunk_size=candidate_source_chunk),
            count=add_count, device=device, num_nodes=num_nodes,
        )
        current_pairs = decode_edge_codes(current, num_nodes)
        predicted_remove = _top_pairs(
            lambda pairs: head.pair_logits(state, pairs, "remove_edge"),
            iter([current_pairs.cpu()]), count=remove_count, device=device, num_nodes=num_nodes,
        )
        _current, additions, removals = edge_difference_targets(transition, num_nodes)
        transition_id = int(transition["transition_id"])
        add_pred |= {(transition_id, code) for code in predicted_add}
        add_true |= {(transition_id, code) for code in additions.detach().cpu().tolist()}
        remove_pred |= {(transition_id, code) for code in predicted_remove}
        remove_true |= {(transition_id, code) for code in removals.detach().cpu().tolist()}
    if evaluated == 0:
        raise RuntimeError(f"No {split} edge-task transitions were evaluated.")
    addition_f1 = set_f1(add_pred, add_true)
    removal_f1 = set_f1(remove_pred, remove_true)
    return {
        "transitions": evaluated,
        "addition_f1": addition_f1,
        "removal_f1": removal_f1,


        "change_only_macro_f1": 0.5 * (addition_f1 + removal_f1),
    }


def _train_edge(
    args: argparse.Namespace,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    sequence = SnapshotTaskSequence(
        args.benchmark_root, "edge", args.dataset, edge_input=args.edge_input
    )
    sample = sequence[0]
    model = _new_model(args, sample["x_t"].shape[1], device)
    head = EdgeTaskHeads(args.hidden_dim).to(device)
    train_indices = sequence.indices("train")
    num_nodes = int(sequence.metadata["num_nodes"])
    if not train_indices:
        raise RuntimeError("No T2 training transitions are available.")
    _pretrain_graphjepa(
        model, sequence, train_indices, args=args, seed=seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        _downstream_parameters(model, head), lr=args.lr, weight_decay=args.weight_decay
    )
    checkpoint = MemoryCheckpoint()
    best_score = -float("inf"); best_epoch = 0; stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train(); model.reset_history(); total_loss = 0.0
        for index in train_indices:
            transition = move_transition(sequence[index], device)
            loss = _edge_training_loss(model, head, transition, num_nodes=num_nodes, seed=seed, args=args)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(_downstream_parameters(model, head), args.grad_clip)
            optimizer.step(); total_loss += float(loss.detach().cpu())
        if epoch % args.val_every:
            continue
        validation = _evaluate_edge(
            model, head, sequence, split="val", device=device,
            candidate_source_chunk=args.candidate_source_chunk,
        )
        score = (validation["addition_f1"] + validation["removal_f1"]) / 2.0
        print(f"[T2/{args.dataset}/s{seed}] epoch={epoch} loss={total_loss / len(train_indices):.5f} val={score:.5f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_best_state(checkpoint, model, head)
        else:
            stale += 1
            if stale >= args.patience:
                break
    restore_best_state(checkpoint, model, head)
    test = _evaluate_edge(
        model, head, sequence, split="test", device=device,
        candidate_source_chunk=args.candidate_source_chunk,
    )
    return {"best_epoch": best_epoch, "best_validation_score": best_score, "test": test}


def _graph_step(
    model: BaselineModel,
    head: StructuralTaskHead,
    transition: dict[str, Any],
    cache: EgoTargetCache,
    statistics: dict[str, torch.Tensor],
    *,
    device: torch.device,
    action_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = model(
        transition["x_t"],
        transition["edge_index_t"],
        "graph",
        edge_weight=transition.get("edge_weight_t"),
        snapshot_id=int(transition["transition_id"]),
    )
    target = cache.get({key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in transition.items()})
    centres = target["centres"].to(device)
    delta = target["delta"].to(device)
    if centres.numel() == 0:
        zero = outputs["future_state"].sum() * 0.0
        return zero, delta, delta, torch.empty((0,), dtype=torch.long, device=device)
    prediction_normalized = head(outputs["future_state"].index_select(0, centres))
    mean = statistics["mean"].to(device)
    std = statistics["std"].to(device)
    prediction = prediction_normalized * std + mean
    target_normalized = (delta - mean) / std
    state_loss = F.smooth_l1_loss(prediction_normalized, target_normalized)
    classes = structural_classes(delta, statistics["tolerance"].to(device))
    changed = classes.ne(1).any(dim=-1).to(torch.float32)
    controller = outputs["controller_subgraph_logits"].index_select(0, centres)
    action_loss = _balanced_bce(controller, changed)
    return state_loss + float(action_weight) * action_loss, prediction, delta, classes


@torch.no_grad()
def _evaluate_graph(
    model: BaselineModel,
    head: StructuralTaskHead,
    sequence: SnapshotTaskSequence,
    cache: EgoTargetCache,
    statistics: dict[str, torch.Tensor],
    *,
    split: str,
    device: torch.device,
    action_weight: float,
) -> dict[str, Any]:
    model.eval(); head.eval(); model.reset_history()
    prediction_values: list[torch.Tensor] = []; target_values: list[torch.Tensor] = []; classes: list[torch.Tensor] = []
    predicted_classes_by_transition: list[torch.Tensor] = []
    rollout_indices, target_indices = _evaluation_rollout_indices(
        sequence,
        split=split,
        history_length=model.transition.history_length,
    )
    evaluated = 0
    for index in rollout_indices:
        raw = sequence[index]
        transition = move_transition(raw, device)
        _loss, prediction, target, target_classes = _graph_step(
            model, head, transition, cache, statistics, device=device, action_weight=action_weight
        )
        if index not in target_indices:
            continue
        evaluated += 1
        if prediction.numel():
            prediction_values.append(prediction.cpu()); target_values.append(target.cpu()); classes.append(target_classes.cpu())
            predicted_classes_by_transition.append(structural_classes(prediction, statistics["tolerance"]).cpu())
    if evaluated == 0:
        raise RuntimeError(f"No {split} graph-task transitions were evaluated.")
    if not prediction_values:
        return {"transitions": evaluated, "mae": 0.0, "rmse": 0.0, "change_mae": 0.0, "change_rmse": 0.0, "change_macro_f1": 0.0}
    predicted = torch.cat(prediction_values); target = torch.cat(target_values); target_classes = torch.cat(classes)
    values = regression_metrics(
        predicted, target, mean=statistics["mean"], std=statistics["std"]
    )
    values.update(
        change_regression_metrics(
            predicted, target, target_classes, std=statistics["std"]
        )
    )
    return {
        "transitions": evaluated,
        **values,
        "change_macro_f1": temporal_change_macro_f1(classes, predicted_classes_by_transition),
    }


def _train_graph(
    args: argparse.Namespace,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    sequence = SnapshotTaskSequence(
        args.benchmark_root, "graph", args.dataset, edge_input=args.edge_input
    )
    cache = EgoTargetCache()
    statistics = fit_structural_statistics(sequence, cache)
    sample = sequence[0]
    model = _new_model(args, sample["x_t"].shape[1], device)
    head = StructuralTaskHead(args.hidden_dim).to(device)
    train_indices = sequence.indices("train")
    if not train_indices:
        raise RuntimeError("No T3 training transitions are available.")
    _pretrain_graphjepa(
        model, sequence, train_indices, args=args, seed=seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        _downstream_parameters(model, head), lr=args.lr, weight_decay=args.weight_decay
    )
    checkpoint = MemoryCheckpoint()
    best_score = -float("inf"); best_epoch = 0; stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train(); model.reset_history(); total_loss = 0.0
        for index in train_indices:
            transition = move_transition(sequence[index], device)
            loss, _prediction, _target, _classes = _graph_step(
                model, head, transition, cache, statistics, device=device, action_weight=args.action_weight
            )
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(_downstream_parameters(model, head), args.grad_clip)
            optimizer.step(); total_loss += float(loss.detach().cpu())
        if epoch % args.val_every:
            continue
        validation = _evaluate_graph(
            model, head, sequence, cache, statistics, split="val", device=device,
            action_weight=args.action_weight,
        )
        score = validation["change_macro_f1"] - validation["change_mae"]
        print(f"[T3/{args.dataset}/s{seed}] epoch={epoch} loss={total_loss / len(train_indices):.5f} val={score:.5f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_best_state(checkpoint, model, head)
        else:
            stale += 1
            if stale >= args.patience:
                break
    restore_best_state(checkpoint, model, head)
    test = _evaluate_graph(
        model, head, sequence, cache, statistics, split="test", device=device,
        action_weight=args.action_weight,
    )
    return {"best_epoch": best_epoch, "best_validation_score": best_score, "test": test}


def _run_one(args: argparse.Namespace, *, seed: int, device: torch.device) -> dict[str, Any]:
    seed_everything(seed)
    if args.task == "node":
        return _train_node(args, seed=seed, device=device)
    if args.task == "edge":
        return _train_edge(args, seed=seed, device=device)
    if args.task == "graph":
        return _train_graph(args, seed=seed, device=device)
    raise ValueError(f"Unsupported task {args.task!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["node", "edge", "graph"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--benchmark_root", type=Path, default=ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument(
        "--edge_input",
        choices=["binary", "weighted"],
        default="binary",
        help="Use released source-snapshot edge weights when available.",
    )
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--action_dim", type=int, default=32)
    parser.add_argument(
        "--history_length",
        type=int,
        default=8,
        help="Number of causal source snapshots retained by the temporal transition.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument(
        "--pretrain_epochs", type=int, default=10,
        help="Maximum train-only Graph-JEPA pretraining epochs.",
    )
    parser.add_argument("--pretrain_patience", type=int, default=3)
    parser.add_argument("--pretrain_lr", type=float, default=5e-4)
    parser.add_argument("--pretrain_weight_decay", type=float, default=0.0)
    parser.add_argument("--pretrain_val_fraction", type=float, default=0.15)
    parser.add_argument("--pretrain_ema_start", type=float, default=0.996)
    parser.add_argument("--jepa_num_patches", type=int, default=32)
    parser.add_argument("--jepa_patch_rw_dim", type=int, default=15)
    parser.add_argument("--jepa_num_targets", type=int, default=4)
    parser.add_argument("--jepa_gnn_layers", type=int, default=2)
    parser.add_argument("--jepa_mixer_layers", type=int, default=4)
    parser.add_argument("--action_weight", type=float, default=1.0)
    parser.add_argument("--count_weight", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--edge_negative_ratio", type=int, default=3)
    parser.add_argument("--edge_minimum_negatives", type=int, default=64)
    parser.add_argument("--candidate_source_chunk", type=int, default=128)
    parser.add_argument("--semantic_topk", type=int, default=10)
    parser.add_argument("--semantic_quantile", type=float, default=0.60)
    parser.add_argument("--construction_scale", type=float, default=1.0)
    parser.add_argument("--construction_rate_floor", type=float, default=0.0)
    parser.add_argument("--construction_strategy", default="past_observable")
    parser.add_argument(
        "--construction_contrastive_addition_negatives",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--observed_degree_feature",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append normalized degree from the current observed graph.",
    )
    parser.add_argument(
        "--cache_node_transitions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cache deterministic T1 records with the shared bounded LRU policy.",
    )
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allowed = {"node": NODE_PROCESSED, "edge": EDGE_PROCESSED, "graph": GRAPH_PROCESSED}[args.task]
    if args.dataset not in allowed:
        raise SystemExit(f"{args.task} task supports: {', '.join(allowed)}")
    if args.val_every < 1:
        raise SystemExit("--val_every must be positive")
    if args.pretrain_epochs < 1 or args.pretrain_patience < 1:
        raise SystemExit("Graph-JEPA pretraining epochs and patience must be positive")
    if not 0.0 < args.pretrain_val_fraction < 1.0:
        raise SystemExit("--pretrain_val_fraction must be between zero and one")
    if not 0.0 <= args.pretrain_ema_start < 1.0:
        raise SystemExit("--pretrain_ema_start must be in [0, 1)")
    device = resolve_device(args.device)
    seed = args.seed
    print(
        f"Starting Graph-JEPA-Pretrained-Temporal-Action: task={args.task} "
        f"dataset={args.dataset} seed={seed} device={device}",
        flush=True,
    )
    result = _run_one(args, seed=seed, device=device)
    print(f"Selected epoch={result['best_epoch']} val={result['best_validation_score']:.5f}", flush=True)
    print_test_metrics(args.task, args.dataset, seed, result["test"])


if __name__ == "__main__":
    main()
