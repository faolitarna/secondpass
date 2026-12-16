"""The Cohere adapter, on saved responses (pytest-recording cassettes).

The cassettes are in `tests/cassettes/test_cohere/`. Each one says in a comment
whether it was recorded or built by hand.
"""

from pathlib import Path
from typing import Any

import pytest

from secondpass import cohere
from secondpass.config import Settings
from secondpass.rerank import CallFailedError, VariantAdapter

QUERY = "what does a reranker do"
DOCUMENTS = [
    "BM25 ranks documents by term frequency.",
    "The weather is sunny today.",
    "Rerankers reorder BM25 candidates.",
]
DOC_IDS = ["d1", "d2", "d3"]


def _without_cookies(response: dict[str, Any]) -> dict[str, Any]:
    """Drop the cookie that the server sets. It has no use in a test."""
    response["headers"].pop("set-cookie", None)
    return response


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, object]:
    # The authorization header carries the opened API key. The body is matched,
    # so that each test checks the settings of the request: top_n, the fixed
    # provider and no fallbacks.
    # The answer body is stored decompressed, so that a reader can see it in git.
    return {
        "filter_headers": ["authorization"],
        "match_on": ["method", "uri", "json_body"],
        "decode_compressed_response": True,
        "before_record_response": _without_cookies,
    }


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> VariantAdapter:
    """The adapter with the owner's key when it is set, so that a recording works."""
    if Settings().openrouter_api_key is None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-value")
    return cohere.load()


@pytest.mark.vcr
def test_cohere_scores_each_document_in_the_input_order(
    adapter: VariantAdapter,
) -> None:
    result = adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert len(result.scores) == len(DOCUMENTS)
    assert result.scores[2] > result.scores[0] > result.scores[1]
    # rerank-5-pro is priced per token, so the answer has no search units.
    assert result.usage.cost is not None
    assert result.usage.total_tokens is not None


@pytest.mark.vcr
def test_cohere_asks_for_a_retry_on_a_rate_limit(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "429"
    assert failure.value.retryable
    assert failure.value.retry_after == 3.0


@pytest.mark.vcr
def test_cohere_stops_on_a_bad_api_key(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "401"
    assert not failure.value.retryable


@pytest.mark.vcr
def test_cohere_stops_when_another_provider_answers(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError, match="Other answered"):
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)


@pytest.mark.vcr
def test_cohere_stops_when_a_document_has_no_score(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError, match=r"no score for the documents \[1\]"):
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)


def test_the_record_names_the_provider_the_timeout_and_the_sdk_version(
    tmp_path: Path,
) -> None:
    record = cohere.run_record(tmp_path / "run", tmp_path / "texts")

    assert record["provider"] == "Cohere"
    assert record["allow_fallbacks"] is False
    assert record["timeout_ms"] == 30_000
    assert record["sdk"] == "openrouter 1.3.285"
