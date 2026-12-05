# secondpass

A search system often works in two passes. The first pass finds candidates
fast. A reranker then reads each candidate together with the query and puts the
best ones first.

This project measures when the second pass pays off. It compares a local
cross-encoder, a dedicated reranker and a general decision model on existing
search datasets. The last two go through OpenRouter.

Work is tracked in GitHub Issues. Research notes are in `research/`. See
`AGENTS.md` for the research question and the settled decisions.
