# Resuming a run

If a run failed, was stopped or crashed, you can continue it instead of starting over. Resuming needs the run history, which is on by default.

- Terms that are already done are kept and not processed again.
- Failed and unfinished terms are processed again.
- Questions the model has already answered are not asked again, so you do not pay for them twice.
- Results are added to the same run directory.

## How to resume

In the window, choose "Open a run" on the start screen and pick the run directory. The run screen shows how many terms are done, failed and pending; "Resume" continues at once. If something is missing, such as an API key, the screen says what. A run that has ended with terms left has the same button.

From the command line:

```bash
uv run bouzyges --resume RUN_DIR               # in the window, starting at once
uv run bouzyges --headless --resume RUN_DIR    # without a window
```

!!! warning

    Resuming is only for continuing interrupted runs. Changes to the inputs or the environment are not handled. For any other reason, start a new run. Do not resume the same run twice at once.
