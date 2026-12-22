# PyTerrier for BM25

The First stage uses PyTerrier, a Java library, instead of the Python library
bm25s. The index build of bm25s needs about 15 GB of RAM for MS MARCO
(extrapolated from 4M documents). PyTerrier also teaches a less familiar tool
(2026-12-12).

## Consequences

- PyTerrier needs Java. mise installs Temurin 21 from `mise.toml`, and the
  commands need `JAVA_HOME`.
- The Published run checks the setup: see
  `docs/reranker-comparison-design-and-predictions.md`, section "First stage".
