"""The folders the pipeline reads and writes, all relative to the repo root.

Data and run files go in `local/`, which git ignores. Results go in
`results/<subset>/`; git ignores `results/dev/`.

Each path is a function that reads `LOCAL_DIR`, `SUBSETS_DIR` or `RESULTS_DIR`
when it is called. A test can then redirect every path by patching those three.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DIR = REPO_ROOT / "local"
SUBSETS_DIR = REPO_ROOT / "subsets"
RESULTS_DIR = REPO_ROOT / "results"


def ir_datasets_home() -> Path:
    """The folder where ir_datasets keeps TREC DL and the MS MARCO passages."""
    return LOCAL_DIR / "ir_datasets"


def published_run_dir() -> Path:
    """The folder of the downloaded Published run files."""
    return LOCAL_DIR / "published_run"


def subset_file(subset: str) -> Path:
    """The committed query IDs of one subset."""
    return SUBSETS_DIR / f"{subset}.txt"


def runs_dir(subset: str) -> Path:
    """The run files of one subset. Run files stay out of git."""
    return LOCAL_DIR / "runs" / subset


def run_file(subset: str, name: str) -> Path:
    """The run file of one Run of one subset, such as `bge`."""
    return runs_dir(subset) / f"{name}.run"


def scores_file(subset: str) -> Path:
    """The scores that `evaluate` writes and `report` reads."""
    return RESULTS_DIR / subset / "scores.json"


def report_file(subset: str) -> Path:
    """The HTML report of one subset."""
    return RESULTS_DIR / subset / "report.html"


def passages_file(subset: str, run: str) -> Path:
    """The text of the Candidates of one Run. Passage text stays out of git."""
    return LOCAL_DIR / "passages" / subset / f"{run}.jsonl"


def measurements_file(subset: str, run: str) -> Path:
    """The measurements of one Run, such as its indexing time."""
    return RESULTS_DIR / subset / "measurements" / f"{run}.json"


def index_dir() -> Path:
    """The BM25 index of the whole collection. All subsets share it."""
    return LOCAL_DIR / "index"


def pyterrier_home() -> Path:
    """The folder where PyTerrier keeps its Java files."""
    return LOCAL_DIR / "pyterrier"
