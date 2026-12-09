# secondpass

A search system often works in two passes. The first pass finds candidates
fast. A reranker then reads each candidate together with the query and puts the
best ones first.

This project measures when the second pass pays off. It compares a local
cross-encoder, a dedicated reranker and a general decision model on existing
search datasets. The last two go through OpenRouter.

Work is tracked in GitHub Issues. Research notes are in `research/`. See
`AGENTS.md` for the research question and the settled decisions.

## Setup

You need uv. Then run these commands once in the repo folder:

    uv sync
    uv run prek install

The first command installs Python 3.13 and the dependencies. The second
turns on the git hook, which runs `./run-code-checks` before each commit.
Git does not turn on hooks from a cloned repo by itself, so each clone
needs this step once.

The API rerankers need an OpenRouter API key. Copy `.env.template` to `.env`
and add the key. Git ignores `.env`. The other commands do not need the key.

## Usage

There is one command for each step of the pipeline:

    uv run secondpass retrieve
    uv run secondpass rerank
    uv run secondpass evaluate
    uv run secondpass report

`uv run secondpass --help` lists the commands, and `--help` after a command
shows its options.

## Known limits

- The commands exist, but they do nothing yet. Each one stops with an error
  that names the issue that builds it.
- The checks run `uv audit`, which needs network access, so the hook refuses a
  commit when the computer is offline.
