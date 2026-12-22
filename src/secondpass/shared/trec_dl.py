"""Adapter for TREC DL 2019 and 2020 through ir_datasets.

The functions download on first use, so tests do not call them.
"""

import os
from collections.abc import Callable, Iterator
from typing import Any

from secondpass.shared import paths

# The ir_datasets IDs of the judged queries of each year
# (docs/reranker-comparison-design-and-predictions.md, "Dataset and subsets").
DATASETS = {
    "2019": "msmarco-passage/trec-dl-2019/judged",
    "2020": "msmarco-passage/trec-dl-2020/judged",
}
COLLECTION = "msmarco-passage"
# From ir_datasets' own count hint for msmarco-passage.
COLLECTION_SIZE = 8_841_823


def _load(dataset_id: str) -> Any:  # noqa: ANN401 - ir_datasets has no types
    # ir_datasets reads its home folder when it is first imported.
    os.environ["IR_DATASETS_HOME"] = str(paths.ir_datasets_home())
    import ir_datasets

    return ir_datasets.load(dataset_id)


def judged_query_ids_by_year() -> dict[str, list[str]]:
    """The judged query IDs of each year."""
    return {
        year: [query.query_id for query in _load(name).queries_iter()]
        for year, name in DATASETS.items()
    }


def queries() -> dict[str, str]:
    """The text of every judged Query of both years."""
    return {
        query.query_id: query.text
        for name in DATASETS.values()
        for query in _load(name).queries_iter()
    }


def qrels() -> Iterator[tuple[str, str, int]]:
    """The Grades of both years, as (query ID, document ID, Grade)."""
    for name in DATASETS.values():
        for qrel in _load(name).qrels_iter():
            yield str(qrel.query_id), str(qrel.doc_id), int(qrel.relevance)


def documents(advance: Callable[[int], None]) -> Iterator[tuple[str, str]]:
    """Every Document of the collection, as (document ID, text).

    `advance` gets the number of Documents read since its last call.
    """
    step = 100_000
    count = 0
    for count, doc in enumerate(_load(COLLECTION).docs_iter(), start=1):
        yield str(doc.doc_id), str(doc.text)
        if count % step == 0:
            advance(step)
    advance(count % step)


def document_texts(doc_ids: set[str], advance: Callable[[int], None]) -> dict[str, str]:
    """The text of the given Documents, from one pass over the collection.

    One pass avoids the docstore, which ir_datasets estimates at 14 GB.
    `advance` gets the number of Documents read since its last call.
    """
    return {doc_id: text for doc_id, text in documents(advance) if doc_id in doc_ids}
