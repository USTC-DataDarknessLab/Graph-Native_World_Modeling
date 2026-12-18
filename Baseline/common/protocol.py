from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASELINES = (
    "gcn", "gat", "graphsage", "sgformer", "nodeformer", "graphgps",
    "graph-jepa", "mdgfm", "tgn", "tidformer",
)
ALIASES = {"contact_6hour": "contact", "socialevo_daily": "socialevo", "enron_weekly": "enron"}
TASK_NAMES = {"T1": "node", "T2": "edge", "T3": "graph"}


@dataclass(frozen=True)
class BenchmarkCase:
    task: str
    dataset: str
    internal_name: str
    epochs: int
    edge_input: str = "binary"
    patience: int = 20
    val_every: int = 1

    @property
    def public_name(self) -> str:
        return f"{self.dataset}_{self.task}.pt"

    def artifact(self, root: Path) -> Path:
        return root / "data" / "processed" / self.public_name


_CASES = (
    BenchmarkCase("T1", "trade", "trade", 60, "weighted"),
    BenchmarkCase("T1", "genre", "genre", 30, "weighted"),
    BenchmarkCase("T1", "reddit", "reddit", 60),
    BenchmarkCase("T2", "trade", "trade", 100, "weighted"),
    BenchmarkCase("T2", "un_vote", "un_vote", 80, "weighted"),
    BenchmarkCase("T2", "contact", "contact_6hour", 60),
    BenchmarkCase("T2", "socialevo", "socialevo_daily", 60),
    BenchmarkCase("T3", "flights", "flights", 100),
    BenchmarkCase("T3", "contact", "contact_6hour", 60),
    BenchmarkCase("T3", "enron", "enron_weekly", 60),
)
CASES = {(case.task, case.dataset): case for case in _CASES}
DATASETS = {
    task: tuple(case.dataset for case in _CASES if case.task == task)
    for task in TASK_NAMES
}
INTERNAL_DATASETS = {
    task: {case.internal_name: case.public_name for case in _CASES if case.task == task}
    for task in TASK_NAMES
}
MDGFM_SOURCES = {
    "trade": ("T1", "trade"),
    "genre": ("T1", "genre"),
    "reddit": ("T1", "reddit"),
    "un_vote": ("T2", "un_vote"),
    "contact_6hour": ("T2", "contact"),
    "socialevo_daily": ("T2", "socialevo"),
    "enron_weekly": ("T3", "enron"),
    "flights": ("T3", "flights"),
}


def baseline_name(value: str) -> str:
    name = value.casefold().replace("_", "-")
    return "graph-jepa" if name == "graphjepa" else name


def resolve_case(task: str, dataset: str) -> BenchmarkCase:
    name = dataset.lower()
    try:
        return CASES[task, ALIASES.get(name, name)]
    except KeyError as error:
        raise ValueError(f"Invalid dataset for {task}: {dataset}. Choose from {', '.join(DATASETS[task])}.") from error
