"""Adapter for the local Arm: bge-reranker-v2-m3 through sentence-transformers.

The model downloads on first use, so tests do not call this module.
"""

from collections.abc import Sequence
from pathlib import Path

from secondpass.record import file_checksum
from secondpass.rerank import Scorer

# https://huggingface.co/BAAI/bge-reranker-v2-m3
MODEL = "BAAI/bge-reranker-v2-m3"
# Pinned to one commit of the model repository, so that every machine loads
# the same weights. Change it on purpose, and rerun the Arm when you do.
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
# MS MARCO documents are short; 512 tokens keep the memory low on a laptop.
MAX_LENGTH = 512
BATCH_SIZE = 32


def run_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    """The settings and inputs of a Run of this Arm."""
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


def load_scorer() -> Scorer:
    """Load the model once and return a scorer for one Query at a time."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        MODEL, revision=REVISION, max_length=MAX_LENGTH, device=device()
    )

    def score(query: str, document_texts: Sequence[str]) -> list[float]:
        scores = model.predict(
            [(query, document_text) for document_text in document_texts],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    return score
