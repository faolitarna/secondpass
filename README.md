# secondpass

A search system often works in two passes. The first pass finds candidates
fast. A reranker then reads each candidate together with the query and puts the
best ones first.

This project measures when the second pass pays off. It compares a local
cross-encoder, a dedicated reranker and a general decision model on existing
search datasets. The last two go through OpenRouter.

Work is tracked in GitHub Issues. Research notes are in `research/`. See
`AGENTS.md` for the research question, and
`docs/reranker-comparison-design-and-predictions.md` for the design of the
comparison and the predictions.

## Setup

You need uv and mise. Then run these commands once in the repo folder:

    mise install
    uv sync
    uv run prek install

`mise install` installs Java 21 (`mise.toml`). `uv sync` installs Python 3.13
and the dependencies. `uv run prek install` turns on the git hooks. Before
each commit, prek runs `./run-code-checks` and a check for private keys.
Before each push, it runs `uv audit`. Git does not turn on hooks from a cloned
repo by itself, so each clone needs this step once.

`retrieve` and the tests of our BM25 need `JAVA_HOME`. A shell with mise
activated sets it. In other shells, put `mise exec --` before the command.

The API rerankers need an OpenRouter API key. Copy `.env.template` to `.env`
and add the key. Git ignores `.env`. The other commands do not need the key.

## Usage

There is one command for each step of the pipeline:

    uv run secondpass retrieve
    uv run secondpass rerank
    uv run secondpass evaluate

`uv run secondpass --help` lists the commands, and `--help` after a command
shows its options.

Each command takes `--subset development` (the default: the 10 queries of
`subsets/development.txt`) or `--subset all-judged` (the 97 judged queries).

Use `rerank --passes N` to run a Variant N times. Run the same command to
resume. To start over, move the Variant’s `current` folder out of
`local/runs/<subset>/<variant>/`. Keep the parent folder.

`results/<subset>/` holds `scores.json`, First stage measurements, and
`report.html`. Run files, Call logs, and Variant measurements go to
`local/runs/<subset>/`. Git ignores `local/` and `results/development/`.
`evaluate` prints a link to the report.

The first `retrieve` downloads MS MARCO (about 1 GB, 3.8 GB unpacked), the
Published run and Terrier's Java files (113 MB) into `local/`. Then it builds
the index in `local/index/` (1.4 GB). On an Apple M1 Pro with 16 GB of RAM, the
build took 5 min 54 s, with a peak of 4.2 GB of RAM. The first `rerank`
downloads bge-reranker-v2-m3 (about 2 GB) into the Hugging Face cache.

`retrieve` and `rerank` keep an index or a Run that exists. Each one has a
record of what made it. If that changed, `retrieve`, `rerank` or `evaluate`
stops and names the file or folder to delete. It does not rebuild by itself.
To rebuild a Variant Run from its Call log, delete the Run file.
To repeat the Calls, delete both the Run file and its Call log.
Repeating paid Calls costs money. A Run without its document text file is
not complete, so `retrieve` makes it again. `evaluate` writes its output
again each time.

## Known limits

- The peak RAM measurement, and so the index build, works on macOS only.
- The check for a stale file does not find a change of code that changes no
  recorded value.
- On a new clone, pytest skips the tests of our BM25 until `retrieve`
  downloads the Java files.
- `evaluate` gives only nDCG@10.
- The report shows quality and run-to-run variation, statistical
  significance, and per-Run latency.
