"""Adapter for the Jev Variant: typesafe/jev-1.14 through the OpenRouter decisions API.

The settings come from the grilling of #13 (Jev Variant), in AGENTS.md, section "The
Jev Variant". The evidence for the request layout is in
`research/jev-request-layout.md`.
"""

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from secondpass.config import Settings, require_api_key
from secondpass.openrouter_errors import openrouter_errors
from secondpass.record import file_checksum
from secondpass.rerank import CallFailedError, Scores, Usage, VariantAdapter

if TYPE_CHECKING:
    from openrouter import OpenRouter
    from openrouter.components import DecisionsResponse

# https://openrouter.ai/typesafe/jev-1.14
MODEL = "typesafe/jev-1.14"
# The provider name that OpenRouter returns for the model. The routing is fixed to
# it, with no fallbacks.
PROVIDER = "TypeSafe"
TIMEOUT_MS = 60_000
LAYOUT = "B: one request per query, all candidates in state"
QUESTION_TYPE = "noul"
# The S1Rank sentence, as `decision-rerank` copied it (see "Question sentence" in
# research/jev-request-layout.md), with `{doc}` replaced by the state path of the
# document. A changed sentence makes a new Variant.
QUESTION = (
    "Is document `{doc}` relevant to the `query`? Relevant means it answers the "
    "query or contains information that directly addresses it."
)


def run_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    """The settings and inputs of a Run of this Variant."""
    return {
        "model": MODEL,
        "provider": PROVIDER,
        "allow_fallbacks": False,
        "layout": LAYOUT,
        "question_type": QUESTION_TYPE,
        "question": QUESTION,
        "timeout_ms": TIMEOUT_MS,
        "sdk": f"openrouter {version('openrouter')}",
        "first_stage_run": file_checksum(first_stage_path),
        "document_texts": file_checksum(document_texts_path),
    }


def _usage(response: "DecisionsResponse") -> Usage:
    usage = response.usage
    details = usage.input_tokens_details
    return Usage(
        cost=usage.cost,
        total_tokens=usage.input_tokens + usage.output_tokens,
        cached_tokens=None if details is None else details.cached_tokens,
    )


def _probability_of_yes(
    doc_id: str, response: "DecisionsResponse", usage: Usage
) -> float:
    from openrouter.components import DecisionsNoulAnswer

    answer = response.answers.get(doc_id)
    if answer is None:
        raise CallFailedError(
            "missing-answer",
            f"The response has no answer for the document {doc_id}.",
            retryable=True,
            usage=usage,
        )
    if not isinstance(answer, DecisionsNoulAnswer):
        # The type of a refusal is `refusal`. The model declined this question.
        status = "refusal" if answer.type == "refusal" else "wrong-answer-type"
        raise CallFailedError(
            status,
            f"The answer for the document {doc_id} has the type {answer.type}.",
            retryable=True,
            usage=usage,
        )
    return answer.noul


class _Jev:
    def __init__(self, client: "OpenRouter") -> None:
        self._client = client

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        response = self._call(query, doc_ids, document_texts)
        usage = _usage(response)
        if response.provider is not None and response.provider != PROVIDER:
            raise CallFailedError(
                "wrong-provider",
                f"{response.provider} answered, not {PROVIDER}.",
                usage=usage,
            )
        return Scores(
            [_probability_of_yes(doc_id, response, usage) for doc_id in doc_ids], usage
        )

    def _call(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> "DecisionsResponse":
        from openrouter.components import DecisionsResponse
        from openrouter.utils import BackoffStrategy, RetryConfig

        state = {
            "query": query,
            "documents": dict(zip(doc_ids, document_texts, strict=True)),
        }
        questions = {
            doc_id: {
                "type": QUESTION_TYPE,
                "instructions": QUESTION.format(doc=f"documents.{doc_id}"),
            }
            for doc_id in doc_ids
        }
        with openrouter_errors(TIMEOUT_MS):
            # `object`, because ty cannot infer the type of the SDK call.
            response: object = self._client.alpha.decisions.create(
                model=MODEL,
                state=state,
                questions=questions,
                provider={"only": [PROVIDER], "allow_fallbacks": False},
                # The seam makes the retries, so that each attempt is in the Call log.
                retries=RetryConfig("none", BackoffStrategy(0, 0, 1, 0), False),
                timeout_ms=TIMEOUT_MS,
            )
        if not isinstance(response, DecisionsResponse):
            raise CallFailedError("not-json", "The response is not JSON.")
        return response


def load() -> VariantAdapter:
    """Build the OpenRouter client. Stop if the API key is missing."""
    from openrouter import OpenRouter

    api_key = require_api_key(Settings())
    return _Jev(OpenRouter(api_key=api_key.get_secret_value()))
