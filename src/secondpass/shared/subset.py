"""The Development subset: a fixed set of Queries, drawn once and committed."""

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from secondpass.shared import paths


def draw_subset(
    query_ids_by_year: Mapping[str, Sequence[str]], per_year: int, seed: int
) -> list[str]:
    """Draw `per_year` Queries from each year. The same seed gives the same subset."""
    # A seeded draw for repeatability, not for security.
    draw = random.Random(seed)  # noqa: S311
    chosen: list[str] = []
    # Sorting first makes the draw independent of the order the dataset returns.
    for year in sorted(query_ids_by_year):
        chosen += sorted(draw.sample(sorted(query_ids_by_year[year]), per_year))
    return chosen


def write_subset(path: Path, query_ids: Sequence[str], header: str) -> None:
    """Write one query ID per line, after the header as comment lines."""
    comments = [f"# {line}" for line in header.splitlines()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*comments, *query_ids]) + "\n")


def read_subset(path: Path) -> list[str]:
    """Read the query IDs of a subset file."""
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def subset_queries(subset: str) -> dict[str, str]:
    """The ID and text of each Query of the subset."""
    from secondpass.shared import trec_dl

    texts = trec_dl.queries()
    return {
        query_id: texts[query_id] for query_id in read_subset(paths.subset_file(subset))
    }
