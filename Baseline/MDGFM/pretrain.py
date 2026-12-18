from __future__ import annotations

import argparse
from datetime import datetime
import json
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

torch.set_num_threads(_CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from ..common.data_io import data_path, snapshot_dataset
from .model import MDGFMPretrainModel
from ..common.protocol import MDGFM_SOURCES, ROOT, resolve_case


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(value: str) -> torch.device:
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return result


def _load_sources(benchmark_root: Path, source_domains: list[str]) -> dict[str, Any]:
    sequences: dict[str, Any] = {}
    for domain in source_domains:
        task, dataset = MDGFM_SOURCES[domain]
        case = resolve_case(task, dataset)
        sequence = snapshot_dataset(
            data_path(benchmark_root, task, dataset),
            task={"T1": "node_property", "T2": "topology", "T3": "node_state"}[task],
            dataset=domain,
            split="train",
            edge_input=case.edge_input,
            cache_transitions=False,
        )
        if len(sequence) < 2:
            raise RuntimeError(f"{domain} has fewer than two train transitions")
        sequences[domain] = sequence
    return sequences


def _split_indices(length: int, validation_fraction: float) -> tuple[list[int], list[int]]:
    validation_count = max(1, int(math.ceil(length * validation_fraction)))
    validation_count = min(validation_count, length - 1)
    boundary = length - validation_count
    return list(range(boundary)), list(range(boundary, length))


def _transition(sequence: Any, index: int, device: torch.device) -> dict[str, Any]:
    record = sequence[int(index)]
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in record.items()
        if key in {"x_t", "edge_index_t", "edge_weight_t"}
    }


def _atomic_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=tuple(MDGFM_SOURCES), required=True)
    parser.add_argument("--benchmark_root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--steps_per_domain", type=int, default=2)
    parser.add_argument("--validation_steps_per_domain", type=int, default=1)
    parser.add_argument("--validation_fraction", type=float, default=0.15)
    parser.add_argument("--feature_dim", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--maximum_pairs", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1:
        raise SystemExit("epochs and patience must be positive")
    if args.steps_per_domain < 1 or args.validation_steps_per_domain < 1:
        raise SystemExit("steps per domain must be positive")
    if not 0.0 < args.validation_fraction < 0.5:
        raise SystemExit("validation_fraction must lie in (0, 0.5)")
    _seed_everything(args.seed)
    device = _device(args.device)
    source_domains = [domain for domain in MDGFM_SOURCES if domain != args.target]


    sequences = _load_sources(args.benchmark_root, source_domains)
    splits = {
        domain: _split_indices(len(sequences[domain]), args.validation_fraction)
        for domain in source_domains
    }
    input_dims = {
        domain: int(sequences[domain][0]["x_t"].shape[1])
        for domain in source_domains
    }
    model = MDGFMPretrainModel(
        input_dims,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    output = args.output or ROOT / "checkpoints" / "worldgraph" / f"wo_{args.target}.pt"
    output = output.resolve()
    best_validation = float("inf")
    best_epoch = 0
    stale = 0
    print(
        f"[MDGFM-PRETRAIN] target={args.target} sources={','.join(source_domains)} "
        f"device={device} train_only=true",
        flush=True,
    )
    print(
        "[MDGFM-PRETRAIN-DATA] "
        + " | ".join(
            f"{domain}:train={len(splits[domain][0])},val={len(splits[domain][1])},dim={input_dims[domain]}"
            for domain in source_domains
        ),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []
        details = {"observed_link": 0.0, "refined_link": 0.0, "alignment": 0.0}
        terms = len(source_domains) * args.steps_per_domain
        for domain_number, domain in enumerate(source_domains):
            indices = splits[domain][0]
            for step in range(args.steps_per_domain):
                index = indices[((epoch - 1) * args.steps_per_domain + step) % len(indices)]
                record = _transition(sequences[domain], index, device)
                generator = torch.Generator(device="cpu").manual_seed(
                    args.seed * 1_000_003 + epoch * 10_007 + domain_number * 101 + step
                )
                losses = model.pretraining_loss(
                    domain,
                    record["x_t"],
                    record["edge_index_t"],
                    record.get("edge_weight_t"),
                    generator=generator,
                    maximum_pairs=args.maximum_pairs,
                )
                (losses["total"] / terms).backward()
                epoch_losses.append(float(losses["total"].detach().cpu()))
                for key in details:
                    details[key] += float(losses[key].detach().cpu()) / terms
                del record, losses
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        validation_values: list[float] = []
        with torch.no_grad():
            for domain_number, domain in enumerate(source_domains):
                indices = splits[domain][1]
                for step in range(min(args.validation_steps_per_domain, len(indices))):
                    index = indices[step * len(indices) // min(args.validation_steps_per_domain, len(indices))]
                    record = _transition(sequences[domain], index, device)
                    generator = torch.Generator(device="cpu").manual_seed(
                        args.seed * 2_000_003 + domain_number * 1009 + step
                    )
                    value = model.pretraining_loss(
                        domain,
                        record["x_t"],
                        record["edge_index_t"],
                        record.get("edge_weight_t"),
                        generator=generator,
                        maximum_pairs=args.maximum_pairs,
                    )["total"]
                    validation_values.append(float(value.cpu()))
        train_loss = sum(epoch_losses) / len(epoch_losses)
        validation_loss = sum(validation_values) / len(validation_values)
        print(
            f"[MDGFM-PRETRAIN/{args.target}] epoch={epoch:03d} train={train_loss:.6f} "
            f"val={validation_loss:.6f} observed={details['observed_link']:.6f} "
            f"refined={details['refined_link']:.6f} align={details['alignment']:.6f}",
            flush=True,
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_epoch = epoch
            stale = 0
            _atomic_save(
                {
                    "format": "mdgfm_worldgraph_loo_v1",
                    "created_at": datetime.now().isoformat(),
                    "target_domain": args.target,
                    "source_domains": source_domains,
                    "domain_input_dims": input_dims,
                    "model_config": {
                        "feature_dim": args.feature_dim,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                    },
                    "pretraining_config": {
                        "seed": args.seed,
                        "epochs": args.epochs,
                        "patience": args.patience,
                        "steps_per_domain": args.steps_per_domain,
                        "validation_steps_per_domain": args.validation_steps_per_domain,
                        "validation_fraction": args.validation_fraction,
                        "maximum_pairs": args.maximum_pairs,
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "data_scope": "source domains, chronological train split only",
                    },
                    "best_epoch": epoch,
                    "best_validation_loss": validation_loss,
                    "model": model.state_dict(),
                },
                output,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break
    print(
        f"[MDGFM-PRETRAIN-DONE] target={args.target} best_epoch={best_epoch} "
        f"best_val={best_validation:.6f} checkpoint={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
