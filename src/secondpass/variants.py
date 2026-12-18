"""The table of Variants: every fact about a Variant is in its one entry.

To add a Variant, add its name to `VariantName` and its entry to `VARIANTS`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from secondpass.first_stage import LOCAL_RUN_NAME
from secondpass.rerank import VariantAdapter


class VariantName(StrEnum):
    """The route and the full model ID, with `/` replaced by `-`."""

    local_bge = "local-baai-bge-reranker-v2-m3"
    openrouter_cohere = "openrouter-cohere-rerank-5-pro"
    openrouter_typesafe_jev = "openrouter-typesafe-jev-1.14"


@dataclass(frozen=True)
class Variant:
    """One Reranker setting that an experiment compares.

    `record` gets the paths of the First stage Run and of its document texts.
    `load` builds the adapter; heavy libraries load only then.
    """

    name: VariantName
    first_stage: str
    record: Callable[[Path, Path], dict[str, object]]
    load: Callable[[], VariantAdapter]


def _bge_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    from secondpass import bge

    return bge.run_record(first_stage_path, document_texts_path)


def _load_bge() -> VariantAdapter:
    from secondpass import bge

    return bge.load()


def _cohere_record(
    first_stage_path: Path, document_texts_path: Path
) -> dict[str, object]:
    from secondpass import cohere

    return cohere.run_record(first_stage_path, document_texts_path)


def _load_cohere() -> VariantAdapter:
    from secondpass import cohere

    return cohere.load()


def _jev_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    from secondpass import jev

    return jev.run_record(first_stage_path, document_texts_path)


def _load_jev() -> VariantAdapter:
    from secondpass import jev

    return jev.load()


# See docs/reranker-comparison-design-and-predictions.md,
# section "Pipeline": the Variants rerank only the Candidates of our BM25.
VARIANTS: dict[VariantName, Variant] = {
    VariantName.local_bge: Variant(
        VariantName.local_bge, LOCAL_RUN_NAME, _bge_record, _load_bge
    ),
    VariantName.openrouter_cohere: Variant(
        VariantName.openrouter_cohere, LOCAL_RUN_NAME, _cohere_record, _load_cohere
    ),
    VariantName.openrouter_typesafe_jev: Variant(
        VariantName.openrouter_typesafe_jev, LOCAL_RUN_NAME, _jev_record, _load_jev
    ),
}


def is_variant(run_name: str) -> bool:
    """Whether a Run with this name comes from a Variant."""
    return run_name in set(VariantName)
