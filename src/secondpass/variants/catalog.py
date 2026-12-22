"""The table of Variants: every fact about a Variant is in its one entry.

To add a Variant, add its name to `VariantName` and its entry to `VARIANTS`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.variants.adapter import VariantAdapter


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

    Two hooks hold facts of a local model. `torch_device` names the device that
    the model runs on. `model_is_cached` tells whether the weights are in the local
    cache, so a load that has to download them can be told apart. A Variant that
    calls an API has neither.
    """

    name: VariantName
    first_stage: str
    record: Callable[[Path, Path], dict[str, object]]
    load: Callable[[], VariantAdapter]
    torch_device: Callable[[], str] | None = None
    model_is_cached: Callable[[], bool] | None = None


def _bge_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    from secondpass.variants import bge

    return bge.run_record(first_stage_path, document_texts_path)


def _load_bge() -> VariantAdapter:
    from secondpass.variants import bge

    return bge.load()


def _bge_torch_device() -> str:
    from secondpass.variants import bge

    return bge.device()


def _bge_model_is_cached() -> bool:
    from secondpass.variants import bge

    return bge.model_is_cached()


def _cohere_record(
    first_stage_path: Path, document_texts_path: Path
) -> dict[str, object]:
    from secondpass.variants import cohere

    return cohere.run_record(first_stage_path, document_texts_path)


def _load_cohere() -> VariantAdapter:
    from secondpass.variants import cohere

    return cohere.load()


def _jev_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    from secondpass.variants import jev

    return jev.run_record(first_stage_path, document_texts_path)


def _load_jev() -> VariantAdapter:
    from secondpass.variants import jev

    return jev.load()


# See docs/reranker-comparison-design-and-predictions.md,
# section "Pipeline": the Variants rerank only the Candidates of our BM25.
VARIANTS: dict[VariantName, Variant] = {
    VariantName.local_bge: Variant(
        VariantName.local_bge,
        LOCAL_RUN_NAME,
        _bge_record,
        _load_bge,
        torch_device=_bge_torch_device,
        model_is_cached=_bge_model_is_cached,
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
