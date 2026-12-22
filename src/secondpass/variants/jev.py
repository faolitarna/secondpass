"""Adapter for the Jev Variant: typesafe/jev-1.14 through the OpenRouter decisions API.

The settings come from the grilling of #13 (Jev Variant), in
`docs/reranker-comparison-design-and-predictions.md`, section "Variants". The
evidence for the request layout is in `research/jev-request-layout.md`.
"""

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from secondpass.shared.config import Settings, require_api_key
from secondpass.shared.record import file_checksum
from secondpass.variants.adapter import CallFailedError, Scores, VariantAdapter
from secondpass.variants.call_log import Usage
from secondpass.variants.openrouter_errors import no_sdk_retries, openrouter_errors

if TYPE_CHECKING:
    from openrouter import OpenRouter
    from openrouter.components import DecisionsResponse

# https://openrouter.ai/typesafe/jev-1.14
MODEL = "typesafe/jev-1.14"
# The provider name that OpenRouter returns for the model. The routing is fixed to
# it, with no fallbacks.
PROVIDER = "TypeSafe"
ALLOW_FALLBACKS = False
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
        "allow_fallbacks": ALLOW_FALLBACKS,
        "layout": LAYOUT,
        "question_type": QUESTION_TYPE,
        "question": QUESTION,
        "timeout_ms": TIMEOUT_MS,
        "sdk": f"openrouter {version('openrouter')}",
        "first_stage_run": file_checksum(first_stage_path),
        "document_texts": file_checksum(document_texts_path),
    }


def _usage(response: DecisionsResponse) -> Usage:
    usage = response.usage
    details = usage.input_tokens_details
    return Usage(
        cost=usage.cost,
        total_tokens=usage.input_tokens + usage.output_tokens,
        cached_tokens=None if details is None else details.cached_tokens,
    )


def _probability_of_yes(
    doc_id: str, response: DecisionsResponse, usage: Usage
) -> float:
    """The P(yes) of one Candidate. Fail the Call on any other answer."""
    from openrouter.components import DecisionsNoulAnswer

    answer = response.answers.get(doc_id)
    if not isinstance(answer, DecisionsNoulAnswer):
        status = "missing-answer" if answer is None else f"{answer.type}-answer"
        raise CallFailedError(
            status,
            f"The response has no `noul` answer for the document {doc_id}.",
            retryable=True,
            usage=usage,
        )
    return answer.noul


class _Jev:
    def __init__(self, client: OpenRouter) -> None:
        self._client = client

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        response = self._call(query, doc_ids, document_texts)
        usage = _usage(response)
        # A response without a provider name passes: there is nothing to compare.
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
    ) -> DecisionsResponse:
        from openrouter.components import DecisionsResponse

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
                provider={"only": [PROVIDER], "allow_fallbacks": ALLOW_FALLBACKS},
                retries=no_sdk_retries(),
                timeout_ms=TIMEOUT_MS,
            )
        # The SDK returns a `DecisionsResponse` or raises. ty cannot infer that, so
        # this check tells it.
        if not isinstance(response, DecisionsResponse):
            raise CallFailedError(
                "unexpected-response",
                f"The SDK returned {type(response).__name__}, not a DecisionsResponse.",
            )
        return response


def load() -> VariantAdapter:
    """Build the OpenRouter client. Stop if the API key is missing."""
    from openrouter import OpenRouter

    api_key = require_api_key(Settings())
    return _Jev(OpenRouter(api_key=api_key.get_secret_value()))
