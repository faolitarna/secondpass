# prek as the git hook runner

Issue #18 (Project setup and Python practices). This note describes prek. It
also describes what changes if secondpass runs its checks through prek instead
of `core.hooksPath` and the `.githooks/pre-commit` script. It feeds the check
setup of #18 and the setup text of the README.

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. "Inference"
marks a conclusion that no source states. "Test run" marks a fact from the run
in the section "Checked by a test run". This research read all sources on
2026-12-09.

The answer: prek is a fast reimplementation of the pre-commit framework, in
one binary. It can be a dev dependency, which is a package that only the
development tools need. A switch is small. The repo gets one config file with
one local hook that calls `./run-code-checks`. The setup command becomes
`uv run prek install`. For secondpass, the speed gain is small. The main gains
are a standard config file and ready-made hooks for later.

A **hook** is a program that git runs at a fixed event, such as before a
commit. A **hook runner** is a tool that reads a config file and runs the
hooks that the config file lists. To **turn on** a hook is to tell git to run
it.

## What prek is

- j178 maintains prek on GitHub, at `github.com/j178/prek` [1].
- The latest version is 0.6.1, released on 2026-12-07 [12]. The version is
  still 0.x. PyPI lists the status "5 - Production/Stable" [12]. The licence
  is MIT [12].
- The README says: "Although prek is pretty new, it's already powering
  real-world projects" [1]. It names CPython, Apache Airflow and FastAPI as
  users [1].
- prek is "a single binary with no dependencies" [2].
- prek reads the pre-commit framework's config file,
  `.pre-commit-config.yaml`, unchanged [1]. It also reads `prek.toml` and a
  `[tool.prek]` table in `pyproject.toml` [4].
- prek does not implement one command of the pre-commit framework:
  `pre-commit hazmat` [4].

## How prek is installed and turned on

- The install page documents `uv add --dev prek` [3]. After `uv sync`, the
  command is `uv run prek` [3].
- `prek install` turns on the hook [1]. Each clone needs this step once.
  Git never turns on hooks from a cloned repo by itself. The reason is that a
  hook runs code on the computer. The current setup has the same need, with
  `git config core.hooksPath .githooks`.
- On Git 2.54 and later, `prek install` writes no file (test run). It
  registers the hook in the repo's git config, under
  `hook.prek-managed-pre-commit` (test run).
- The registered command holds the absolute path of the prek binary (test
  run). When that path is gone, the command uses `prek` on the `PATH` (test
  run).
- On older Git versions, prek writes a small shell script into the hooks
  folder [13].
- prek accepts a `core.hooksPath` that the repo sets [4][13]. It refuses to
  turn on the hook when `core.hooksPath` is set globally, outside the repo
  [13]. The pre-commit framework refuses in both cases [13].

## How prek would run our checks

A **local hook** is a hook that the repo defines itself, with `repo: local`.
The alternative is a hook from another git repo. For a local hook with
`language: system`, "prek does not install the command" [5]. The command must
already exist [6].

There are two options for the hooks:

- **One hook that calls `./run-code-checks`.** The script stays the one place
  that lists the checks. The script calls `uv run` for each tool, and
  `uv run` uses the project's `.venv`. The script still works without prek.
  prek shows one result line.
- **Five hooks, one for each check.** Each hook has an entry such as
  `uv run ruff check .` [5]. prek shows one result line for each check. The
  list of checks then exists in two places: the config file and
  `run-code-checks`. prek can run hooks in parallel [7]. Inference: five
  `uv run` commands at the same time can compete for the same `.venv`.

Each check scans the whole repo by itself, so each hook needs two settings
[7]:

- `pass_filenames: false` stops prek from adding the names of the staged
  files to the command.
- `always_run: true` runs the hook even when no staged file matches.

The minimal config file, which the test run used:

```yaml
repos:
  - repo: local
    hooks:
      - id: code-checks
        name: code checks
        language: system
        entry: ./run-code-checks
        pass_filenames: false
        always_run: true
```

prek has built-in hooks in Rust, such as `trailing-whitespace` and
`check-yaml` [8]. It has no built-in hook for Ruff, ty, pytest or uv [8].

## What a switch changes

In secondpass:

- The repo gets a new file, `.pre-commit-config.yaml`, with the config above.
- prek becomes a dev dependency.
- The file `.githooks/pre-commit` goes away. The `run-code-checks` script
  stays.
- The README gets a new setup section with the step `uv run prek install`.
  The README has no setup section today.
- A clone that has `core.hooksPath` set can keep it or unset it, because
  prek accepts both. Keep it only after `.githooks/pre-commit` is removed.
  It is not verified whether git would run both hooks.

In the home kit (`~/Projects/home/coding/`), which other repos share:

- In `coding/README.md`, steps 2 and 3 change. The new steps add the config
  file, run `uv add --dev prek` and run `uv run prek install`.
- In `coding/README.md`, the "Files" list and the "Notes" section describe the
  `pre-commit` file. Both change.
- A template of the config file replaces the `pre-commit` file.
- In `run-code-checks`, the comment "The pre-commit hook calls it" changes.
- Inference: the other Python repos keep their current hooks until someone
  moves them. The kit then describes a setup that they do not use yet.

## Trade-offs

- **Speed.** The prek benchmark measures hook run time [9]. It says:
  "Installation and network time are not included" [9]. For ten local no-op
  hooks, prek saved 234 ms [9]. The large gains come from prek's built-in Rust
  hooks [9]. Inference: our checks run pytest, ty and `uv audit`, which take
  much longer than the runner itself. So the runner's speed matters little.
- **Dependencies.** prek adds one dev dependency. Its download was 5.5 MiB
  (test run). The current setup needs only git and bash.
- **Security.** The prek docs say: "A hook configuration is executable project
  code" [10]. Hooks from other repos are the main risk. The docs recommend a
  pin to a full commit SHA, because it "names immutable content" [10].
  `prek update --freeze` writes such pins [10]. Inference: a config file with
  only local hooks fetches no code from other repos.
- **Offline.** prek's `repo: builtin` hooks work offline [2]. Inference: a
  local hook with `language: system` downloads nothing either. The check
  `uv audit` still needs network access. So a commit still fails when the
  computer is offline, as it does now.
- **Later features.** `prek run --all-files` runs the hooks without a commit
  [1]. `SKIP=<hook id>` skips one hook [11]. `stages: [pre-push]` moves a slow
  check to push time [7]. Built-in hooks such as `check-added-large-files`
  and `detect-private-key` need no download [8].

Inference: the switch costs one dependency and one changed setup step. It
gains a standard config file and an easy path to more hooks. It gains little
speed for secondpass.

## Checked by a test run

On 2026-12-09, I ran prek 0.6.1 (`uvx prek@0.6.1`) with Git 2.54.0 in a
throwaway repo. The results:

- The repo had `core.hooksPath` set locally. `prek install` succeeded. It
  printed "Registered `pre-commit` for this repository".
- The git config then held `hook.prek-managed-pre-commit.command`. The value
  held the absolute path of the prek binary and the fallback to `prek`.
- A commit ran the local hook. The hook called a script through
  `language: system` with a relative `entry`. It printed "Passed".
- Then the script failed. The hook printed "Failed" with the exit code, and
  git refused the commit.
- `prek uninstall` removed the registration.

## Unverified points

- No run tested prek with the network turned off.
- It is not known whether git runs both the prek hook and a hook file in a
  `core.hooksPath` folder. The folder in the test run was empty.
- As a dev dependency, prek registers a path inside `.venv`. No run tested a
  rebuilt `.venv`. If the path breaks, the fallback needs `prek` on the
  `PATH`, or `uv run prek install` again.
- It is not known whether prek runs hooks of the same priority in parallel
  by default.

## Open questions

- prek has one main maintainer. What happens to the tool if that person
  stops?
- How does prek treat partly staged files, which it stashes before a run?
- Does prek's workspace mode for monorepos matter for any of the home repos?

## Sources

1. prek repository and README: https://github.com/j178/prek
2. prek docs, home page: https://prek.j178.dev/
3. Installation: https://prek.j178.dev/installation/
4. Differences from pre-commit: https://prek.j178.dev/diff/
5. Local hooks: https://prek.j178.dev/local-hooks/
6. Language support: https://prek.j178.dev/reference/language-support/
7. Configuration reference: https://prek.j178.dev/reference/configuration/
8. Built-in hooks: https://prek.j178.dev/built-in-hooks/
9. Benchmark: https://prek.j178.dev/benchmark/
10. Security: https://prek.j178.dev/security/
11. Environment variables: https://prek.j178.dev/reference/environment-variables/
12. PyPI metadata: https://pypi.org/pypi/prek/json
13. Install source code, with the `core.hooksPath` handling:
    https://github.com/j178/prek/blob/main/crates/prek/src/cli/install/mod.rs
