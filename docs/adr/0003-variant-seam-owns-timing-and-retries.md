# The Variant seam owns timing, retries and the Call log

One module (`src/secondpass/variants/rerank.py`) runs every Variant. An adapter only
scores: it returns the scores and, if it has them, the usage. The seam times
each attempt, writes the Call log, resumes from it, and retries. This way
every Variant is measured and retried by the same rules. The owner:
"rearchitecting first is fine" (2026-12-13, grilling of #12 (Cohere Variant)).

The seam turns off the retries of the OpenRouter SDK and makes its own, so
that each retry is visible in the Call log. It retries only the failures that a
second try can fix, and stops on the others. The rules are in
`src/secondpass/variants/rerank.py` and `src/secondpass/variants/openrouter_errors.py`. The
owner: "I want to see retries".

## Consequences

- The seam writes the Run file only when every Query is in the Call log.
- Latency comes from the seconds that the seam logs for each attempt.
- The seam also times the load of a Variant, and writes the measurements file
  of the Run before the run file.
