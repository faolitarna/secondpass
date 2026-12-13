"""Adapter for the Cohere Variant: rerank-5-pro through the OpenRouter rerank endpoint.

The settings come from the grilling of #12 (Cohere Variant), in AGENTS.md. The SDK
facts are in `research/stack.md`, section "OpenRouter rerank endpoint".
"""

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from secondpass.config import Settings, require_api_key
from secondpass.record import file_checksum
from secondpass.rerank import CallFailedError, Scores, Usage, VariantAdapter

if TYPE_CHECKING:
    from openrouter import OpenRouter
    from openrouter.operations import CreateRerankResponseBody

# https://openrouter.ai/cohere/rerank-5-pro
MODEL = "cohere/rerank-5-pro"
# The only provider of the model. The routing is fixed to it, with no fallbacks.
PROVIDER = "Cohere"
TIMEOUT_MS = 30_000
# The statuses that can succeed on a second try. 401 and 402 cannot.
RETRYABLE_STATUS_CODES = frozenset({429}) | frozenset(range(500, 600))


def run_record(first_stage_path: Path, document_texts_path: Path) -> dict[str, object]:
    """The settings and inputs of a Run of this Variant."""
    return {
        "model": MODEL,
        "provider": PROVIDER,
        "allow_fallbacks": False,
        "top_n": "all candidates",
        "timeout_ms": TIMEOUT_MS,
        "sdk": f"openrouter {version('openrouter')}",
        "first_stage_run": file_checksum(first_stage_path),
        "document_texts": file_checksum(document_texts_path),
    }


def _retry_after(headers: object) -> float | None:
    """The `Retry-After` wait in seconds. A date or a missing header gives `None`."""
    import httpx

    if not isinstance(headers, httpx.Headers):
        return None
    try:
        return float(headers.get("retry-after", ""))
    except ValueError:
        return None


def _usage(response: "CreateRerankResponseBody") -> Usage:
    usage = response.usage
    if usage is None:
        return Usage(cost=None)
    return Usage(usage.cost, usage.search_units, usage.total_tokens)


class _Cohere:
    def __init__(self, client: "OpenRouter") -> None:
        self._client = client

    def score(self, query: str, document_texts: Sequence[str]) -> Scores:
        response = self._call(query, document_texts)
        usage = _usage(response)
        if response.provider is not None and response.provider != PROVIDER:
            raise CallFailedError(
                "wrong-provider",
                f"{response.provider} answered, not {PROVIDER}.",
                retryable=False,
                retry_after=None,
                usage=usage,
            )
        scores = {result.index: result.relevance_score for result in response.results}
        missing = sorted(set(range(len(document_texts))) - scores.keys())
        if missing:
            raise CallFailedError(
                "missing-index",
                f"The response has no score for the documents {missing}.",
                retryable=False,
                retry_after=None,
                usage=usage,
            )
        return Scores([scores[index] for index in range(len(document_texts))], usage)

    def _call(
        self, query: str, document_texts: Sequence[str]
    ) -> "CreateRerankResponseBody":
        import httpx
        from openrouter import errors
        from openrouter.operations import CreateRerankResponseBody
        from openrouter.utils import BackoffStrategy, RetryConfig

        try:
            response = self._client.rerank.rerank(
                model=MODEL,
                query=query,
                documents=list(document_texts),
                top_n=len(document_texts),
                provider={"only": [PROVIDER], "allow_fallbacks": False},
                # The seam makes the retries, so that each attempt is in the Call log.
                retries=RetryConfig("none", BackoffStrategy(0, 0, 1, 0), False),
                timeout_ms=TIMEOUT_MS,
            )
        except errors.OpenRouterError as err:
            raise CallFailedError(
                str(err.status_code),
                f"OpenRouter answered {err.status_code}: {err.body}",
                retryable=err.status_code in RETRYABLE_STATUS_CODES,
                retry_after=_retry_after(err.headers),
            ) from err
        except httpx.TimeoutException as err:
            raise CallFailedError(
                "timeout",
                f"No answer within {TIMEOUT_MS / 1000:.0f} s.",
                retryable=True,
                retry_after=None,
            ) from err
        except httpx.TransportError as err:
            # Not in the retried errors of AGENTS.md, so it stops with a message.
            raise CallFailedError(
                "connection",
                f"No connection to OpenRouter: {err}",
                retryable=False,
                retry_after=None,
            ) from err
        if not isinstance(response, CreateRerankResponseBody):
            raise CallFailedError(
                "not-json",
                "The response is not JSON.",
                retryable=False,
                retry_after=None,
            )
        return response


def load() -> VariantAdapter:
    """Build the OpenRouter client. Stop if the API key is missing."""
    from openrouter import OpenRouter

    api_key = require_api_key(Settings())
    return _Cohere(OpenRouter(api_key=api_key.get_secret_value()))
