"""Adapter for the local Variant: bge-reranker-v2-m3 through sentence-transformers.

The model downloads on first use, so tests do not call this module.
"""

from collections.abc import Sequence
from pathlib import Path

from secondpass.shared.record import file_checksum
from secondpass.variants.adapter import Scores, VariantAdapter
from secondpass.variants.call_log import Usage

# https://huggingface.co/BAAI/bge-reranker-v2-m3
MODEL = "BAAI/bge-reranker-v2-m3"
# Pinned to one commit of the model repository, so that every machine loads
# the same weights. Change it on purpose, and rerun the Variant when you do.
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
# MS MARCO documents are short; 512 tokens keep the memory low on a laptop.
MAX_LENGTH = 512
BATCH_SIZE = 32
# The weights file of the pinned revision.
WEIGHTS_FILE = "model.safetensors"


def run_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    """The settings and inputs of a Run of this Variant."""
    return {
        "model": MODEL,
        "revision": REVISION,
        "max_length": MAX_LENGTH,
        "first_stage_run": file_checksum(first_stage_path),
        "document_texts": file_checksum(document_texts_path),
    }


def device() -> str:
    """The Apple GPU when it is available, else the CPU."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_is_cached() -> bool:
    """Whether the weights file of the pinned revision is in the local cache.

    It checks the weights, not `config.json`, because a download that stopped
    early can leave the small files without the weights. A load that finds no
    weights there downloads them, so its time says little about the model.
    """
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(MODEL, WEIGHTS_FILE, revision=REVISION)
    return isinstance(cached, str)


class _Bge:
    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            MODEL, revision=REVISION, max_length=MAX_LENGTH, device=device()
        )

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        scores = self._model.predict(
            [(query, document_text) for document_text in document_texts],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        # See docs/reranker-comparison-design-and-predictions.md,
        # section "Metrics": the local Variant counts as $0.
        return Scores([float(score) for score in scores], Usage(cost=0.0))


def load() -> VariantAdapter:
    """Load the model once. The adapter then scores one Query at a time."""
    return _Bge()
