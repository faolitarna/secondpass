# Python practices

This note supports #18 (Project setup and Python practices). It lists the
common options for the project layout, the config and the API key, and the
offline tests. The owner chooses the options.

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. "Inference"
marks a conclusion that no source states. "Test run" marks a result of a local
run on 2026-12-08 (macOS, arm64, uv 0.13.13). All other facts were read on
2026-12-08.

## Project layout

A project layout is the place of the source code in the repo. There are two
common layouts:

- The **src layout** keeps the package in `src/<name>/`.
- The **flat layout** keeps the package or a script at the root of the repo.

uv creates the src layout by default. The uv docs say that uv "prefers to
define a build system and place source files in a dedicated
`src/<project_name>/` directory" [1]. The flag `--no-package` gives the flat
layout without a build system [1].

In a test run, `uv init` created these files:

- `pyproject.toml`, with `[project.scripts]` and the build backend
  `uv_build>=0.13.13,<0.14.0`;
- `src/demo/__init__.py`;
- `README.md`, `.gitignore` and `.python-version`.

The Python Packaging User Guide compares the two layouts and recommends
neither [2]:

- "The src layout requires installation of the project to be able to run its
  code".
- "The src layout helps prevent accidental usage of the in-development copy of
  the code".
- With the src layout, a command-line interface (CLI) "can not be run directly
  from the source tree". Inference: this does not matter here, because `uv run`
  installs the project first.

The four comparable information retrieval (IR) libraries (ir_datasets, ir_measures, rerankers and
PyTerrier) all use the flat layout [3]. They are libraries, not experiments.

A **console entry point** is a line in `[project.scripts]` that maps a command
name to Python code. Typer's docs map the command to the Typer app object, for
example `rick-portal-gun = "rick_portal_gun.main:app"` [4]. The uv default maps
it to a function, `demo = "demo:main"` (test run). Inference: either form
works for a Typer app.

**Python version.** The repo pins Python 3.13 in `.python-version`. Python
3.14 and 3.15 are released [5]. On PyPI, the main packages declare these
Python versions [6]:

| Package | 3.14 | 3.15 |
|---|---|---|
| torch, scipy, numpy, Typer, pytest | yes | yes |
| sentence-transformers, transformers, httpx, Rich, Altair | yes | no |
| ir_datasets, ir-measures, Jinja2 | not declared | not declared |

"Not declared" means that the package lists no Python versions. Python 3.15
is therefore not an option yet, because sentence-transformers, httpx and Rich
do not declare it. No test run checked the stack on 3.14.

**Heavy dependencies.** torch and sentence-transformers are large and slow to
import. Two patterns keep the rest of the project light:

- An import inside the function that uses the library keeps `--help` fast.
  The `lazy import` syntax does the same, but it needs Python 3.15 [7].
- A separate dependency group for these libraries lets the first stage
  and the tests install without them. ir_datasets and rerankers keep heavy
  dependencies in separate groups in the same way [3]. The other option is to
  put them in the main dependencies.

## Config and API key

The project needs one API key, `OPENROUTER_API_KEY`. Only the API commands
need it. The first is the Cohere reranker in #12 (Cohere Variant). The **`.env` file** is a file in the repo root
that holds environment variables and that git ignores. The coding standards
(`coding/coding-standards.md` in the home repo) already require these items:

- one config module and a check at start;
- the `.env` file in `.gitignore`;
- a committed `.env.template`.

**Option A, `os.environ` with a dataclass.** The config module reads the
environment variables into a frozen dataclass and checks them. python-dotenv
1.2.4 [6] can load the `.env` file first. Its function `load_dotenv` has
`override=False` by default [8], so a real environment variable has priority
over the `.env` file.

**Option B, pydantic-settings.** pydantic-settings 2.16.4 [6] reads the
environment and the `.env` file into a typed class. Facts:

- The setting `env_file` in `model_config` reads the `.env` file [9].
- "environment variables will always take priority over values loaded from a
  dotenv file" [9].
- By default, `extra=forbid` applies to the `.env` file [9]. Inference: an
  unknown key in the `.env` file then stops the program with an error.
- The type `SecretStr` shows `'**********'` in `repr()` and `str()` [10], so
  the key does not appear in logs or tracebacks.
- Typer requires Pydantic [11]. Inference: option B adds only the small
  package pydantic-settings.

**Loading the `.env` file with uv.** `uv run` can load the `.env` file with the
flag `--env-file` or the variable `UV_ENV_FILE` [12]. The environment has
priority over the file [12]. Inference: `uv run` does not load the `.env` file
without that flag or variable, because the docs show no other way.

**A key that only some commands need.** The sources do not describe this
case. Inference for each option:

- Option A: the dataclass field is `str | None`. A function
  `require_api_key()` in the config module raises a clear error when the
  value is `None`. Only the API commands call it.
- Option B: the field is `SecretStr | None = None`, so the class loads
  without a key. The API commands call the same kind of check.

In both options, the other commands run without a key.

## Tests

**CLI tests.** Typer's `CliRunner` runs a command inside a test. "The first
parameter to `runner.invoke()` is a `Typer` app" [13]. The second parameter is
the list of command-line words [13]. The test then checks `exit_code` and
`output`.

**Small fixtures.** A pytest fixture is a function that gives a test its data:
"test functions request fixtures they require by declaring them as arguments"
[14]. A fixture in `conftest.py` is shared by all tests in its folder [14].
`tmp_path` gives each test an empty temporary folder [15].

**Patterns of the comparable IR repos** [3]:

- ir_datasets tests on a tiny dummy dataset in `test/dummy/`. The dataset has
  the files `docs.tsv`, `queries.tsv` and `qrels`.
- The default test run of ir_datasets leaves out its download checks
  (`test/downloads.py`). Those checks run on their own.
- rerankers replaces the model call with a mock and checks the result object.
  A mock is a fake object that replaces a real one in a test. rerankers keeps
  the checks with real models in notebooks.

**Saved API responses.** A saved API response lets a test run offline and
without cost. A **cassette** is a file of saved API responses.
The `openrouter` SDK 1.3.263 [6] sends its requests with httpx.
Its constructor takes `client: Optional[HttpClient] = None`. `HttpClient` is
a protocol: a list of the methods that a client object must have. By default,
the constructor creates `httpx.Client(follow_redirects=True)` [16]. Three
options fit httpx:

| Option | How it works | Version |
|---|---|---|
| pytest-recording (on vcrpy) | Records the real responses once into a cassette, then replays them. | 0.15.0, vcrpy 9.4.2 [6] |
| respx | Matches requests by URL and returns responses written in the test. | 0.23.1 [6] |
| `httpx.MockTransport` | A handler function returns `httpx.Response` objects, for example from JSON files in `tests/`. | part of httpx [17] |

Facts about the options:

- vcrpy patches `httpx.HTTPTransport.handle_request` [18]. Inference: it
  records the SDK's default client with no extra code.
- pytest-recording blocks new recordings by default. A recording needs
  `--record-mode=once` [19].
- pytest-recording takes `{"filter_headers": ["authorization"]}` [19], so
  the API key stays out of the cassette.
- `httpx.MockTransport` needs no extra package. The SDK's `client=`
  parameter takes an `httpx.Client` with that transport. Inference: this
  works, but it was not run.
- Inference: hand-written JSON can differ from the real API response. A
  recorded cassette contains the real response.

## Options for the owner

- For the layout, the owner chooses the uv default (src layout) or the flat
  layout.
- For the Python version, the owner chooses 3.13 or 3.14.
- For torch and sentence-transformers, the owner chooses a separate
  dependency group or the main dependencies.
- For the config and the API key, the owner chooses option A (`os.environ` with a dataclass)
  or option B (pydantic-settings).
- For the `.env` file, the owner chooses `load_dotenv`,
  `uv run --env-file`, or the setting `env_file` of pydantic-settings.
- For saved API responses, the owner chooses pytest-recording, respx, or
  `httpx.MockTransport` with JSON files.

## Unverified points

- The `HttpClient` protocol of the SDK has the methods `send` and
  `build_request`. No test run checked that a plain `httpx.Client` with
  `MockTransport` has the methods that the protocol needs.
- No test run checked that vcrpy records the calls of the SDK.
- No test run checked that ir_datasets and ir-measures install on Python
  3.14.

## Open questions

- The local reranker runs through the sentence-transformers library. It is
  not known how a test runs the model offline or replaces it with a mock.
- #13 (Jev Variant) uses the decisions endpoint of OpenRouter, which the SDK
  marks as alpha. It is not known where the SDK attaches its `Decisions`
  class to the `OpenRouter` object.
- The SDK can retry failed requests. It is not known whether the retries
  change what a cassette replays.
- It is not known how pydantic-settings treats an empty
  `OPENROUTER_API_KEY=` line in the `.env` file.

## Sources

1. uv docs, Creating projects:
   https://docs.astral.sh/uv/concepts/projects/init/
2. Python Packaging User Guide, src layout vs flat layout:
   https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
3. The repos of the comparable IR libraries, read on GitHub:
   https://github.com/allenai/ir_datasets,
   https://github.com/terrierteam/ir_measures,
   https://github.com/AnswerDotAI/rerankers,
   https://github.com/terrierteam/pyterrier
4. Typer docs, Building a package:
   https://typer.tiangolo.com/tutorial/package/
5. Python docs, What's New in Python 3.15:
   https://docs.python.org/3.15/whatsnew/3.15.html
6. PyPI JSON API for each package (`https://pypi.org/pypi/<name>/json`).
7. PEP 810, Explicit lazy imports: https://peps.python.org/pep-0810/
8. python-dotenv reference:
   https://saurabh-kumar.com/python-dotenv/reference/
9. pydantic-settings docs:
   https://docs.pydantic.dev/latest/concepts/pydantic_settings/
10. Pydantic docs, types (`SecretStr`):
    https://docs.pydantic.dev/latest/api/types/
11. Typer release notes, 0.29.0:
    https://github.com/fastapi/typer/blob/master/docs/release-notes.md
12. uv docs, Configuration files, Environment variable files:
    https://docs.astral.sh/uv/concepts/configuration-files/
13. Typer docs, Testing: https://typer.tiangolo.com/tutorial/testing/
14. pytest docs, fixtures:
    https://docs.pytest.org/en/stable/how-to/fixtures.html
15. pytest docs, `tmp_path`:
    https://docs.pytest.org/en/stable/how-to/tmp_path.html
16. openrouter Python SDK, `src/openrouter/sdk.py`:
    https://github.com/OpenRouterTeam/python-sdk/blob/main/src/openrouter/sdk.py
17. httpx docs, Transports:
    https://www.python-httpx.org/advanced/transports/
18. vcrpy source, `vcr/patch.py`:
    https://github.com/kevin1024/vcrpy/blob/master/vcr/patch.py
19. pytest-recording README: https://github.com/kiwicom/pytest-recording
