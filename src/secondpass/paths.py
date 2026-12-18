"""The folders the pipeline reads and writes, all relative to the repo root.

Data and run files go in `local/`, which git ignores. Results go in
`results/<subset>/`; git ignores `results/development/`.

Each path is a function that reads `LOCAL_DIR`, `SUBSETS_DIR` or `RESULTS_DIR`
when it is called. A test can then redirect every path by patching those three.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DIR = REPO_ROOT / "local"
SUBSETS_DIR = REPO_ROOT / "subsets"
RESULTS_DIR = REPO_ROOT / "results"


def ir_datasets_home() -> Path:
    """The folder where ir_datasets keeps TREC DL and the MS MARCO documents."""
    return LOCAL_DIR / "ir_datasets"


def published_run_dir() -> Path:
    """The folder of the downloaded Published run files."""
    return LOCAL_DIR / "published_run"


def subset_file(subset: str) -> Path:
    """The committed query IDs of one subset."""
    return SUBSETS_DIR / f"{subset}.txt"


def runs_dir(subset: str) -> Path:
    """The run files of one subset."""
    return LOCAL_DIR / "runs" / subset


def run_file(subset: str, name: str) -> Path:
    """The run file of one Run of one subset, such as `local-bm25-pyterrier`."""
    return runs_dir(subset) / f"{name}.run"


def call_log_file(subset: str, variant: str) -> Path:
    """The Call log of one Variant Run, next to its run file."""
    return call_log_for(run_file(subset, variant))


def call_log_for(run_path: Path) -> Path:
    """The Call log next to a Variant Run file."""
    return run_path.with_suffix(".calls.jsonl")


def variant_measurements_file(subset: str, variant: str) -> Path:
    """The measurements of one Variant Run, next to its Call log."""
    return variant_measurements_for(run_file(subset, variant))


def variant_measurements_for(run_path: Path) -> Path:
    """The measurements next to a Variant Run file."""
    return run_path.with_suffix(".measurements.json")


def scores_file(subset: str) -> Path:
    """The scores that `evaluate` writes, next to the report."""
    return RESULTS_DIR / subset / "scores.json"


def report_file(subset: str) -> Path:
    """The HTML report of one subset."""
    return RESULTS_DIR / subset / "report.html"


def document_texts_file(subset: str, run_name: str) -> Path:
    """The text of the Candidates of one Run. Document text stays out of git."""
    return LOCAL_DIR / "document_texts" / subset / f"{run_name}.jsonl"


def measurements_file(subset: str, run_name: str) -> Path:
    """The measurements of a First stage Run, such as its indexing time."""
    return RESULTS_DIR / subset / "measurements" / f"{run_name}.json"


def index_dir() -> Path:
    """The BM25 index of the whole collection. All subsets share it."""
    return LOCAL_DIR / "index"


def pyterrier_home() -> Path:
    """The folder where PyTerrier keeps its Java files."""
    return LOCAL_DIR / "pyterrier"
