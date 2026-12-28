# Graphical interface

Start the program with `uv run bouzyges`, then choose a new run or [resume](resume.md) an earlier one.

A new run is set up in steps:

1. **SNOMED source**: the [server or release files](snomed.md) to use, and the [entry domains](snomed.md#entry-domains) that terms start from.
2. **Editorial Guide**: whether to give the model [attribute definitions](editorial-guide.md).
3. **Language model**: the [provider and model](language-models.md). API keys go in `Edit > Environment variables`.
4. **Input**: the [file with your terms](input-output.md#input).
5. **Output**: the [format](input-output.md#output-formats) and the directory for results.
6. **Advanced**: optional settings and [custom prompts](prompts.md).
7. **Review and run**: start the run and follow its progress. "Stop" ends it early and keeps the results written so far.

Use "Test connection" where offered to check a setting before you run.

`File > Save configuration` saves your settings, to load them later or to use in [headless runs](../developer/headless.md).

Press `F1`, or choose `Help > User guide`, to open this page from the program.
