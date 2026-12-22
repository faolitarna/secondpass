"""What the adapter of a Variant gives to the seam: scores, usage or an error.

The seam that runs an adapter is in `rerank.py`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from secondpass.variants.call_log import Usage


@dataclass(frozen=True)
class Scores:
    """The new score of each document, in the order given, and the usage."""

    scores: Sequence[float]
    usage: Usage


class CallFailedError(Exception):
    """A Call to a Reranker failed.

    `status` is the HTTP status, `timeout`, `connection`, or the name of a check
    that the answer failed. `retryable` is true when a second try can succeed.
    `retry_after` is the wait in seconds that the response asks for. `usage` is the
    usage of an answer that came back but failed a check, because that answer can be
    billed.
    """

    def __init__(
        self,
        status: str,
        message: str,
        retryable: bool = False,
        retry_after: float | None = None,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.usage = usage


class VariantAdapter(Protocol):
    """The adapter of one Variant: it scores the documents of one Query."""

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        """Score the documents for the Query, in the order given.

        `doc_ids[i]` is the Document ID of `document_texts[i]`, in First stage order.

        Raise `CallFailedError` when the Call fails.
        """
        ...
