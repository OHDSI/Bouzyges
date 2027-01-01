# Development workflow

## Tools

| Tool | Used for | Configured in |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | the environment and dependencies | `pyproject.toml`, `uv.lock` |
| [just](https://just.systems/) | repository tasks | `justfile` |
| [pre-commit](https://pre-commit.com/) | checks before a commit | `.pre-commit-config.yaml` |
| [Ruff](https://docs.astral.sh/ruff/) | linting and formatting | `ruff.toml` |
| [Zensical](https://zensical.org/) | this documentation | `mkdocs.yml`, `userdocs/` |
| GitHub Actions | checks and publishing | `.github/workflows/` |

## Setup

Install uv, then let it install `just` and `pre-commit`:

```bash
uv tool install rust-just
uv tool install pre-commit
```

In a clone:

```bash
uv sync              # creates the environment
pre-commit install   # runs the hooks on every commit
```

## Everyday work

Branch from `dev` and open the pull request against `dev`. On your own branch you may commit as you like.

Run the tests before you open a pull request. No workflow runs them for you.

```bash
uv run python -m unittest discover tests
uv run python -m unittest discover tests -p test_rf2.py   # one file
```

## Recipes

`just` with no arguments lists them.

| Recipe | What it does |
| --- | --- |
| `just sync-requirements` | brings `uv.lock` and `requirements.txt` in step with `pyproject.toml` |
| `just docs-reference` | writes the configuration reference page from the JSON Schema |
| `just docs-build` | builds the documentation into `site/`, failing on broken links |
| `just docs-serve` | previews the documentation with live reload |

## Hooks

The hooks are optional. A commit runs them on the staged files:

- Ruff lints, fixing what it can, and formats.
- `just sync-requirements` runs if the commit touches `pyproject.toml`, `uv.lock`, `requirements.txt` or `justfile`.

A hook that changes a file stops the commit: stage the change and commit again. To run the hooks on the whole repository:

```bash
pre-commit run --all-files
```

## Dependencies

Dependencies are declared in `pyproject.toml`. `uv.lock` fixes their versions, and `requirements.txt` repeats the locked versions for pip users. Do not edit the last two by hand. `uv add` and `uv remove` change `pyproject.toml` and the lock; then bring `requirements.txt` in step:

```bash
uv add some-package
just sync-requirements
```

To raise the locked versions:

```bash
uv lock --upgrade
just sync-requirements
```

`requirements.txt` has what `uv sync` installs by default, Qt included. The documentation tools are not in it.

## Configuration schema

`bouzyges/config.schema.json` is generated from the settings models in `bouzyges/parameters/`, and a test fails if the two differ. After changing a setting, run:

```bash
uv run python -m bouzyges.parameters.schema
```

The [configuration reference](configuration.md) is written from the schema. It is not committed: the documentation recipes write it.

## Documentation

Pages are in `userdocs/`. Add a new page to `nav` in `mkdocs.yml`. Preview with `just docs-serve`.

## Workflows

| Workflow | Runs on | What it does |
| --- | --- | --- |
| `Requirements` | pull requests and pushes to `dev` and `master` | fails if `uv.lock` or `requirements.txt` is out of step |
| `Format` | pull requests and pushes to `dev` and `master` | fails if Ruff would reformat a file |
| `Documentation` | pull requests that touch the documentation or its inputs | builds the documentation |
| `Documentation` | a published release, or a manual start | builds and publishes it to GitHub Pages |
