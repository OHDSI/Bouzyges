# Headless runs

A headless run needs no window and no Qt, so it suits servers, schedulers and scripts. See [Installing without Qt](../getting-started.md#installing-without-qt).

## A first headless run

```bash
uv run bouzyges --print-config > run.yaml   # every setting, with its default
# edit run.yaml: SNOMED CT source, model, input file, out_dir
uv run bouzyges --headless --config run.yaml
```

A run does not download SNOMED CT. Fetch a [release](../guide/snomed.md#downloading-a-release) beforehand:

```bash
uv run snomedctl --env keys.env download            # the latest
uv run snomedctl --env keys.env download 20261201   # or a particular one
```

Its stdout is [one JSON document](../guide/snomed.md#downloading-a-release). `snomedctl` exits with `0` on success, `1` on failure, `2` if the command line is wrong and `130` if interrupted. A release that is there already is not downloaded again.

## Secrets and endpoints

API keys are not part of the config file. Put them in the environment or in [`.env` files](../guide/language-models.md#api-keys-and-the-env-file) listed in `env_files`.

Put sensitive endpoints there too, as `AZURE_OPENAI_ENDPOINT` or `OPENAI_BASE_URL`, and leave `llm.azure_endpoint` and `llm.openai_endpoint` unset. A config file is easily shared or committed.

## Command line

```bash
uv run bouzyges                                # the GUI
uv run bouzyges --resume RUN_DIR               # the GUI, to continue a run
uv run bouzyges --config run.yaml              # the GUI, filled in from a file
uv run bouzyges --headless --config run.yaml   # run the job and exit
uv run bouzyges --headless --resume RUN_DIR    # continue an earlier run
uv run bouzyges --print-config > run.yaml      # a config with every default
```

| Option | Meaning |
| --- | --- |
| `--headless` | Run the job of `--config` or `--resume` without a window, and exit |
| `--config PATH` | YAML config file. Without `--headless` it fills in the window |
| `--resume DIR` | Continue the run in a run directory, with the settings it had. Not with `--config` |
| `--env PATH` | File with secrets, wins over `env_files`. May be repeated |
| `--print-config` | Print a config file with every setting at its default, and exit |

## Exit codes

A headless run leaves the same [run directory](../guide/input-output.md#run-directory) as a run in the window, with its log, [run history](history.md) and, once no term is pending, its [output](../guide/input-output.md#when-the-output-is-written). So you can [resume](../guide/resume.md) it, review its [results](../guide/gui.md#results) or retry its failed terms in the same way. At the default `log.logging_level`, only warnings and errors are logged.

`--headless` needs `--config` or `--resume`. It imports no Qt, and exits with:

- `0` if the run succeeded;
- `1` if preparing or running the job failed, including a run that finished with failed terms;
- `2` if the command line, the `--env` file or the config file is wrong, the directory can not be resumed, or the SNOMED CT release is not downloaded.

Two mistakes are found only when the run is prepared, and exit with `1`: invalid custom [prompts](../guide/prompts.md), and resuming against a server with another SNOMED CT release than the run used.

## In scripts and schedulers

- Bouzyges has no time limit for a whole run. If you need one, set it in your scheduler.
- When a job fails or is killed, [resume](../guide/resume.md) it to keep the work already done.
- To monitor a job, follow `history.jsonl` in its [run directory](../guide/input-output.md#run-directory). It grows while the run goes on.
