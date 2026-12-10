"""Adapter for the local Arm: bge-reranker-v2-m3 through sentence-transformers.

The model downloads on first use, so tests do not call this module.
"""

from collections.abc import Sequence

from secondpass.rerank import Scorer

# https://huggingface.co/BAAI/bge-reranker-v2-m3
MODEL = "BAAI/bge-reranker-v2-m3"
# MS MARCO passages are short; 512 tokens keep the memory low on a laptop.
MAX_LENGTH = 512
BATCH_SIZE = 32


def device() -> str:
    """The Apple GPU when it is available, else the CPU."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_scorer() -> Scorer:
    """Load the model once and return a scorer for one Query at a time."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(MODEL, max_length=MAX_LENGTH, device=device())

    def score(query: str, passages: Sequence[str]) -> list[float]:
        scores = model.predict(
            [(query, p) for p in passages],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    return score
