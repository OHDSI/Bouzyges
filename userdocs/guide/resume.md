# Resuming a run

If a run failed, was stopped or crashed, you can continue it instead of starting over. Resuming reads the run history.

- Terms that are already done are kept and not processed again.
- Failed and pending terms are processed again.
- Questions a model has already answered are not asked again, so you do not pay for them twice.
- Everything goes to the same run directory. When the run is completed, the [output file](input-output.md#when-the-output-is-written) is written anew, with the results of all its terms.

`--resume` writes the output file anew whatever is on disk, also when nothing is left to do, for instance if the file was deleted or could not be written. With nothing left, no server or API key is needed, and in the window the run opens on its results. "Open a run" only shows a finished run and writes nothing.

A resumed run needs the [SNOMED CT release](snomed.md#choosing-a-release) it was started with. Resuming does not download it: if it is missing, the window offers to, and a headless run names the `snomedctl download` command.

## How to resume

In the window, use "Open a run" on the home screen.

From the command line:

```bash
uv run bouzyges --resume RUN_DIR               # in the window, starting at once
uv run bouzyges --headless --resume RUN_DIR    # without a window
```

!!! warning

    Resuming is only for continuing interrupted runs. Changes to the inputs or the environment are not handled. For any other reason, start a new run. Do not resume the same run twice at once.
