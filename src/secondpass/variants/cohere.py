"""Adapter for the Cohere Variant: rerank-5-pro through the OpenRouter rerank endpoint.

The settings come from the grilling of #12 (Cohere Variant). The provider rule is in
`docs/reranker-comparison-design-and-predictions.md`, section "Variants". The SDK
facts are in `research/stack.md`, section "OpenRouter rerank endpoint".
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
    from openrouter.operations import CreateRerankResponseBody

# https://openrouter.ai/cohere/rerank-5-pro
MODEL = "cohere/rerank-5-pro"
# The only provider of the model. The routing is fixed to it, with no fallbacks.
PROVIDER = "Cohere"
ALLOW_FALLBACKS = False
TIMEOUT_MS = 30_000


def run_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    """The settings and inputs of a Run of this Variant."""
    return {
        "model": MODEL,
        "provider": PROVIDER,
        "allow_fallbacks": ALLOW_FALLBACKS,
        "top_n": "all candidates",
        "timeout_ms": TIMEOUT_MS,
        "sdk": f"openrouter {version('openrouter')}",
        "first_stage_run": file_checksum(first_stage_path),
        "document_texts": file_checksum(document_texts_path),
    }


def _usage(response: CreateRerankResponseBody) -> Usage:
    usage = response.usage
    if usage is None:
        return Usage(cost=None)
    return Usage(usage.cost, usage.search_units, usage.total_tokens)


class _Cohere:
    def __init__(self, client: OpenRouter) -> None:
        self._client = client

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        response = self._call(query, document_texts)
        usage = _usage(response)
        # A response without a provider name passes: there is nothing to compare.
        if response.provider is not None and response.provider != PROVIDER:
            raise CallFailedError(
                "wrong-provider",
                f"{response.provider} answered, not {PROVIDER}.",
                usage=usage,
            )
        scores = {result.index: result.relevance_score for result in response.results}
        missing = sorted(set(range(len(document_texts))) - scores.keys())
        if missing:
            raise CallFailedError(
                "missing-index",
                f"The response has no score for the documents {missing}.",
                usage=usage,
            )
        return Scores([scores[index] for index in range(len(document_texts))], usage)

    def _call(
        self, query: str, document_texts: Sequence[str]
    ) -> CreateRerankResponseBody:
        from openrouter.operations import CreateRerankResponseBody

        with openrouter_errors(TIMEOUT_MS):
            response = self._client.rerank.rerank(
                model=MODEL,
                query=query,
                documents=list(document_texts),
                top_n=len(document_texts),
                provider={"only": [PROVIDER], "allow_fallbacks": ALLOW_FALLBACKS},
                retries=no_sdk_retries(),
                timeout_ms=TIMEOUT_MS,
            )
        if not isinstance(response, CreateRerankResponseBody):
            raise CallFailedError(
                "not-json",
                "The response is not JSON.",
            )
        return response


def load() -> VariantAdapter:
    """Build the OpenRouter client. Stop if the API key is missing."""
    from openrouter import OpenRouter

    api_key = require_api_key(Settings())
    return _Cohere(OpenRouter(api_key=api_key.get_secret_value()))
