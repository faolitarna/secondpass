"""The Cohere adapter, on saved responses (pytest-recording cassettes).

The cassettes are in `tests/cassettes/test_cohere/`. Each one says in a comment
whether it was recorded or built by hand.
"""

from pathlib import Path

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


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, object]:
    # The authorization header carries the opened API key. The body is matched,
    # so that each test checks the settings of the request: top_n, the fixed
    # provider and no fallbacks.
    return {
        "filter_headers": ["authorization"],
        "match_on": ["method", "uri", "json_body"],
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
    result = adapter.score(QUERY, DOCUMENTS)

    assert len(result.scores) == len(DOCUMENTS)
    assert result.scores[2] > result.scores[0] > result.scores[1]
    assert result.usage.cost is not None
    assert result.usage.search_units is not None


@pytest.mark.vcr
def test_cohere_asks_for_a_retry_on_a_rate_limit(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOCUMENTS)

    assert failure.value.status == "429"
    assert failure.value.retryable
    assert failure.value.retry_after == 3.0


@pytest.mark.vcr
def test_cohere_stops_on_a_bad_api_key(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOCUMENTS)

    assert failure.value.status == "401"
    assert not failure.value.retryable


@pytest.mark.vcr
def test_cohere_stops_when_another_provider_answers(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError, match="Other answered"):
        adapter.score(QUERY, DOCUMENTS)


@pytest.mark.vcr
def test_cohere_stops_when_a_document_has_no_score(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError, match=r"no score for the documents \[1\]"):
        adapter.score(QUERY, DOCUMENTS)


def test_the_record_names_the_provider_the_timeout_and_the_sdk_version(
    tmp_path: Path,
) -> None:
    record = cohere.run_record(tmp_path / "run", tmp_path / "texts")

    assert record["provider"] == "Cohere"
    assert record["allow_fallbacks"] is False
    assert record["timeout_ms"] == 30_000
    assert record["sdk"] == "openrouter 1.3.285"
