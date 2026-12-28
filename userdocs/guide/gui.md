# Graphical interface

Start the program with `uv run bouzyges`, then choose a new run, load a configuration file for one, or open an earlier run to review or [resume](resume.md) it.

A new run is set up in steps:

1. **Import configuration**: load a saved configuration to fill in the steps, or go on to fill them in by hand.
2. **SNOMED source**: the [server or release files](snomed.md) to use, and the [entry domains](snomed.md#entry-domains) that terms start from.
3. **Editorial Guide**: whether to give the model [attribute definitions](editorial-guide.md).
4. **Language model**: the [provider and model](language-models.md). API keys go in `Edit > Environment variables`.
5. **Input**: the [file with your terms](input-output.md#input).
6. **Output**: the [format](input-output.md#output-formats) and the directory for results.
7. **Advanced**: optional settings and [custom prompts](prompts.md).
8. **Review and run**: check the settings and start the run.

## The run screen

"Run" opens a screen of its own. It lists the terms with their status, current step and counts of accepted and rejected concepts. For the selected term, it draws:

- **Hierarchy**: every concept that was considered as an ancestor, and with its state shown by color, as the legend says. Seven or more rejections of one kind under the same concept are collapsed into one box; click it to show them.
- **Attributes**: the ancestors and attribute values found.

"Stop" ends the run early and keeps the results written so far. "Review configuration" shows the settings of the run, to copy or save them. "Open a run" on the start screen shows an earlier run on the same screen.

The screen is drawn from the [run history](../developer/history.md). With the history turned off, only the progress bar is shown.

## Settings

Use "Test connection" where offered to check a setting before you run.

`File > Save configuration` saves your settings, to load them later or to use in [headless runs](../developer/headless.md).

Press `F1`, or choose `Help > User guide`, to open this page from the program.
