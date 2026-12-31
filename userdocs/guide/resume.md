# Resuming a run

If a run failed, was stopped or crashed, you can continue it instead of starting over. Resuming reads the run history.

- Terms that are already done are kept and not processed again.
- Failed and unfinished terms are processed again.
- Questions a model has already answered are not asked again, so you do not pay for them twice.
- Results are added to the same run directory.

## How to resume

In the window, use "Open a run" on the home screen.

From the command line:

```bash
uv run bouzyges --resume RUN_DIR               # in the window, starting at once
uv run bouzyges --headless --resume RUN_DIR    # without a window
```

A run made from an input with [repeated codes](input-output.md#input), which earlier versions accepted, can not be resumed, and its results can not be rejected or retried. Editing the input does not help the terms already recorded, as changes to it are not handled: correct the file and start a new run. You can still view the run and export its results.

!!! warning

    Resuming is only for continuing interrupted runs. Changes to the inputs or the environment are not handled. For any other reason, start a new run. Do not resume the same run twice at once.
