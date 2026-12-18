from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TextIO

from .protocol import BASELINES, DATASETS, MDGFM_SOURCES, ROOT, TASK_NAMES, BenchmarkCase, baseline_name, resolve_case


_MODELS = {
    "gcn": ("common.train_gnn", "GCN"),
    "gat": ("common.train_gnn", "GAT"),
    "graphsage": ("common.train_temporal", "GraphSAGE"),
    "sgformer": ("common.train_gnn", "SGFormer"),
    "nodeformer": ("NodeFormer.train", "NodeFormer"),
    "graphgps": ("GraphGPS.train", "GraphGPS"),
    "graph-jepa": ("GraphJEPA.train", "Graph-JEPA"),
    "mdgfm": ("MDGFM.train", "MDGFM"),
    "tgn": ("common.train_temporal", "TGN"),
    "tidformer": ("common.train_temporal", "TIDFormer"),
}


def add_arguments(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument("--baseline", type=baseline_name, choices=BASELINES, required=required)
    parser.add_argument("--baseline-checkpoint", type=Path, help="Optional MDGFM leave-one-domain-out checkpoint.")


def _python(module: str) -> list[str]:
    return [sys.executable, "-u", "-m", f"Baseline.{module}"]


def command_plan(
    baseline: str,
    case: BenchmarkCase,
    device: str,
    seeds: list[int],
    destination: Path,
    checkpoint: Path | None = None,
) -> list[tuple[int | None, list[str]]]:
    module, _ = _MODELS[baseline]
    commands: list[tuple[int | None, list[str]]] = []
    specific: list[str] = []
    if module == "common.train_gnn":
        specific += ["--encoder", baseline]
    elif baseline == "graph-jepa" and case.dataset == "reddit":
        specific += ["--jepa_num_patches", "128"]
    elif baseline == "mdgfm":
        if checkpoint is None:
            checkpoint = destination / "pretrained.pt"
            commands.append((None, [
                *_python("MDGFM.pretrain"), "--target", case.internal_name,
                "--benchmark_root", str(ROOT), "--device", device, "--output", str(checkpoint),
            ]))
        specific += ["--pretrained_checkpoint", str(checkpoint)]

    if case.task == "T1":
        strategy = (
            "long_horizon_weighted_stratified" if case.dataset == "trade"
            else "long_horizon_hybrid_stratified"
        )
        specific += [
            "--construction_strategy", strategy, "--construction_contrastive_addition_negatives",
            "--observed_degree_feature",
        ]

    for seed in seeds:
        commands.append((seed, [
            *_python(module), "--benchmark_root", str(ROOT),
            "--task", TASK_NAMES[case.task], "--dataset", case.internal_name,
            "--device", device, "--seed", str(seed), "--history_length", "8",
            "--epochs", str(case.epochs), "--patience", str(case.patience), "--val_every", str(case.val_every),
            "--edge_input", case.edge_input,
            *specific,
        ]))
    return commands


def _emit(line: str, log: TextIO) -> None:
    print(line, flush=True)
    print(line, file=log, flush=True)


def _execute(command: list[str], log: TextIO, env: dict[str, str], seed: int | None) -> dict[str, float]:
    _emit(shlex.join(command), log)
    metrics: dict[str, float] = {}
    with subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                line = line.rstrip("\n")
                _emit(line, log)
                if seed is not None and line.startswith("[TEST/") and "] " in line:
                    body = line.split("] ", 1)[1]
                    metrics = {
                        key.strip(): float(value)
                        for item in body.split(" | ")
                        for key, value in [item.split("=", 1)]
                    }
        except BaseException:
            process.terminate()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if seed is not None and (not metrics or not all(math.isfinite(value) for value in metrics.values())):
        raise RuntimeError(f"No complete test metrics for seed {seed}.")
    return metrics


def run(
    baseline: str,
    task: str,
    dataset: str,
    device: str,
    seeds: list[int],
    *,
    checkpoint: Path | None = None,
) -> None:
    if not seeds or any(seed < 1 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct positive integers.")
    if checkpoint is not None and baseline != "mdgfm":
        raise ValueError("--baseline-checkpoint is only supported by MDGFM.")
    case = resolve_case(task, dataset)
    destination = ROOT / "results" / task / baseline / case.dataset
    if checkpoint is not None:
        checkpoint = checkpoint.expanduser().resolve()
    elif baseline == "mdgfm":
        prepared = ROOT / "checkpoints" / "mdgfm" / f"{task}_{case.dataset}.pt"
        checkpoint = prepared if prepared.is_file() else None
    if not case.artifact(ROOT).is_file():
        raise FileNotFoundError(f"Missing GWM-Zero data: {case.artifact(ROOT)}")
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing MDGFM checkpoint: {checkpoint}")
    if baseline == "mdgfm" and checkpoint is None:
        missing = [
            entry.artifact(ROOT) for domain, location in MDGFM_SOURCES.items()
            if domain != case.internal_name and not (entry := resolve_case(*location)).artifact(ROOT).is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing MDGFM pretraining data: " + ", ".join(map(str, missing)))

    destination.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if _MODELS[baseline][0] == "common.train_temporal":
        env["WORLDGRAPH_BASELINE_ENCODER"] = baseline
        env["WORLDGRAPH_BASELINE_LABEL"] = f"{_MODELS[baseline][1]}-Temporal-Action-Supervised"
    timestamp = datetime.now()
    log_path = destination / f"{case.dataset}_{timestamp:%m%d_%H%M%S}.log"
    with ExitStack() as stack:
        try:
            log = stack.enter_context(log_path.open("x", encoding="utf-8"))
        except FileExistsError:
            log_path = destination / f"{case.dataset}_{timestamp:%m%d_%H%M%S_%f}.log"
            log = stack.enter_context(log_path.open("x", encoding="utf-8"))
        scratch = destination
        if baseline == "mdgfm" and checkpoint is None:
            scratch = Path(stack.enter_context(TemporaryDirectory(prefix="worldgraph-mdgfm-")))
        plan = command_plan(baseline, case, device, seeds, scratch, checkpoint)
        _emit(f"seeds={','.join(map(str, seeds))}", log)
        _emit(f"log={log_path}", log)
        _emit(f"{_MODELS[baseline][1]} | {case.task}/{case.dataset} | device={device} | epochs={case.epochs}", log)
        rows = [result for seed, command in plan if (result := _execute(command, log, env, seed))]
        if any(row.keys() != rows[0].keys() for row in rows[1:]):
            raise RuntimeError("Inconsistent test metric keys across seeds.")
        summary = " | ".join(
            f"{key}={statistics.fmean(values):.4f}"
            + (f" ± {statistics.stdev(values):.4f}" if len(values) > 1 else "")
            for key in rows[0]
            for values in [[result[key] for result in rows]]
        )
        _emit(f"[TEST-MEAN/{case.task}/{case.dataset}/n={len(rows)}] {summary}", log)
    print(f"Log: {log_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Table 1 baseline on GWM-Zero.")
    parser.add_argument("--task", choices=tuple(DATASETS), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    add_arguments(parser, required=True)
    args = parser.parse_args()
    try:
        run(args.baseline, args.task, args.dataset, args.device, args.seed,
            checkpoint=args.baseline_checkpoint)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
