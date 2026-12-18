from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

_CPU_THREADS = max(1, int(os.environ.get("WORLDGRAPH_CPU_THREADS", "1")))
for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = str(_CPU_THREADS)

import torch
from torch import nn

torch.set_num_threads(_CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from ..common.protocol import ALIASES
from . import model as components
from ..common import train_temporal as trainer


def _extract_adapter_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pretrained_checkpoint", type=Path)
    adapter, remaining = parser.parse_known_args()
    if adapter.pretrained_checkpoint is None and "--help" not in remaining:
        parser.error("--pretrained_checkpoint is required")
    return adapter, remaining


def _option(arguments: list[str], name: str) -> str | None:
    if name not in arguments:
        return None
    index = len(arguments) - 1 - arguments[::-1].index(name)
    return arguments[index + 1] if index + 1 < len(arguments) else None


def main() -> None:
    adapter_args, downstream_arguments = _extract_adapter_args()
    checkpoint = adapter_args.pretrained_checkpoint
    if checkpoint is None:
        sys.argv = [sys.argv[0], *downstream_arguments]
        trainer.main()
        return
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise SystemExit(
            f"Missing MDGFM leave-one-out checkpoint: {checkpoint}. "
            "Run Baseline.MDGFM.pretrain for this target first."
        )
    saved: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("format") != "mdgfm_worldgraph_loo_v1":
        raise SystemExit(f"Unsupported MDGFM checkpoint format in {checkpoint}")
    dataset = _option(downstream_arguments, "--dataset")
    checkpoint_target = str(saved["target_domain"])
    dataset_target = str(dataset) if dataset is not None else None
    normalized_target = ALIASES.get(checkpoint_target, checkpoint_target)
    normalized_dataset = ALIASES.get(dataset_target, dataset_target)
    sources = {ALIASES.get(domain, domain) for domain in saved["source_domains"]}
    if dataset_target is not None and (normalized_target != normalized_dataset or normalized_dataset in sources):
        raise SystemExit(
            f"Checkpoint wo_{saved['target_domain']} cannot evaluate target dataset {dataset}."
        )

    class MDGFMBaselineModel(nn.Module):

        def __init__(self, input_dim: int, hidden_dim: int, action_dim: int, history: int) -> None:
            super().__init__()
            self.encoder = components.MDGFMTransferEncoder(
                input_dim, hidden_dim, checkpoint
            )
            self.controller = trainer.SupervisedActionController(hidden_dim, action_dim)
            self.transition = trainer.CausalActionTransition(hidden_dim, action_dim, history)

        def reset_history(self) -> None:
            self.transition.reset_history()

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            task: str,
            *,
            edge_weight: torch.Tensor | None = None,
            timestamp: float | torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            state = self.encoder(x, edge_index, edge_weight)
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

    trainer.BaselineModel = MDGFMBaselineModel
    os.environ["WORLDGRAPH_BASELINE_LABEL"] = "MDGFM-Pretrained-Temporal-Action-Supervised"
    sys.argv = [sys.argv[0], *downstream_arguments]
    print(
        f"[MDGFM-DOWNSTREAM] checkpoint={checkpoint} target={saved['target_domain']} "
        f"frozen_backbone=true source_domains={','.join(saved['source_domains'])}",
        flush=True,
    )
    trainer.main()


if __name__ == "__main__":
    main()
