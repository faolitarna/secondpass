"""The folders the pipeline reads and writes, all relative to the repo root.

Data goes in `local/`, which git ignores. Results go in `results/<subset>/`;
git ignores `results/dev/`.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DIR = REPO_ROOT / "local"
IR_DATASETS_HOME = LOCAL_DIR / "ir_datasets"
SUBSETS_DIR = REPO_ROOT / "subsets"
RESULTS_DIR = REPO_ROOT / "results"


def runs_dir(subset: str) -> Path:
    """The run files of one subset."""
    return RESULTS_DIR / subset / "runs"


def scores_file(subset: str) -> Path:
    """The scores that `evaluate` writes and `report` reads."""
    return RESULTS_DIR / subset / "scores.json"


def report_file(subset: str) -> Path:
    """The HTML report of one subset."""
    return RESULTS_DIR / subset / "report.html"


def passages_file(subset: str) -> Path:
    """The text of the Candidates of one subset. Passage text stays out of git."""
    return LOCAL_DIR / "passages" / f"{subset}.jsonl"
