"""Score Runs against the Qrels."""

from collections.abc import Iterable, Mapping, Sequence

from secondpass.runs import Run

# Settled in AGENTS.md: nDCG@10 with the Grade (0 to 3) as the gain.
CUTOFF = 10
MEASURE = f"nDCG@{CUTOFF}"


class MissingQueryError(ValueError):
    """A Query of the subset has no Candidates in a Run."""


def evaluate(
    runs: Mapping[str, Run],
    qrels: Iterable[tuple[str, str, int]],
    query_ids: Sequence[str],
) -> dict[str, float]:
    """The mean nDCG@10 of each Run over the subset Queries."""
    import ir_measures

    wanted = set(query_ids)
    judged = [ir_measures.Qrel(q, d, grade) for q, d, grade in qrels if q in wanted]
    # Built directly: parse_measure uses ast.Num, which Python 3.14 removes.
    measure = ir_measures.nDCG @ CUTOFF
    scores: dict[str, float] = {}
    for name, run in runs.items():
        # ir_measures skips a Query without Candidates, which would raise the mean.
        missing = sorted(wanted - run.keys())
        if missing:
            raise MissingQueryError(f"Run {name} has no Candidates for {missing}")
        scored = [
            ir_measures.ScoredDoc(q, c.doc_id, c.score)
            for q, candidates in run.items()
            if q in wanted
            for c in candidates
        ]
        scores[name] = ir_measures.calc_aggregate([measure], judged, scored)[measure]
    return scores
