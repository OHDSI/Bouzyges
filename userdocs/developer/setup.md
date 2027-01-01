# Development setup

You need [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and [pre-commit](https://pre-commit.com/). uv installs the other two:

```bash
uv tool install rust-just
uv tool install pre-commit
```

In a clone:

```bash
uv sync
pre-commit install    # run the hooks on every commit
uv run python -m unittest discover tests
```

`just` with no arguments lists the recipes.

## Dependencies

Dependencies are declared in `pyproject.toml`. `uv.lock` fixes their versions, and `requirements.txt` repeats the locked versions for pip users. Do not edit the last two by hand. After a change to the dependencies, run:

```bash
just sync-requirements
```

To raise the locked versions, upgrade the lock first:

```bash
uv lock --upgrade
just sync-requirements
```

`requirements.txt` has what `uv sync` installs by default, Qt included. The documentation tools are not in it.

## Hooks

The pre-commit hooks lint and format with [Ruff](https://docs.astral.sh/ruff/), and run `just sync-requirements` when a commit touches the dependency files. A hook that changes a file stops the commit: stage the change and commit again.

The hooks are optional, and on your own branch you may commit as you like. For pull requests and pushes to `dev` and `master`, the `Requirements` workflow fails if `uv.lock` or `requirements.txt` is out of step.
