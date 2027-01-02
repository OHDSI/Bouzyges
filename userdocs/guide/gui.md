# Graphical interface

Start the program with `uv run bouzyges`.

The settings of a run are steps. The "Environment" step, before "Review and run", takes the [`.env` files with your API keys](language-models.md#in-the-window).

On the run screen, the colors tell whether the language model, [System One](system-one.md) or a rule decided about a concept. Seven or more rejections of one kind under one concept are collapsed into one box.

A graph opens on what a finished term was accepted as, and during a run follows what is being asked about. Once you scroll, zoom or click in it, it stays where you put it until you press "Reset zoom" or select another term.

"Stop" keeps what is done in the run history. The [output file](input-output.md#when-the-output-is-written) is written only if no term is left pending.

The "Advanced" step takes [additional request parameters](language-models.md#request-parameters) for the language model, such as its temperature, as a JSON object.

The run log is hidden until you press "Show run log" or Ctrl+L.

## SNOMED CT releases

"SNOMED CT releases" on the home screen, and "Manage releases" on the "SNOMED CT source" step, open the window that [downloads and deletes releases](snomed.md#downloading-a-release). "Credentials" in it edits the [environment variables](language-models.md#in-the-window) for downloading. Closing it during a download stops the download.

The run screen shows the date of the release that the run loaded.

## Results

When every term of a run is done or has failed, the window goes to the result screen. A failed term whose retry you stopped still counts as failed. "Open a run" goes there too for such a run, and to the run screen for one with terms left.

- **Terms**: the same table and graphs as on the run screen.
- **Statistics**: requests and tokens by model and question, how many questions the rules, System One and the language model decided, and how often the model disagreed with System One. The decisions of all terms count, failed ones too, but those of only one attempt at each term: the one that gave its outcome. Requests and tokens of all attempts are counted. They help to tune the [System One thresholds](system-one.md). They are not an account of costs: re-runs and rejections change them.
- **Export**: the results as JSON, SCG or CRS, previewed before you save them.

"Retry failures" runs the failed terms again.

To turn down a result, select one or more terms and press "Reject selected results". This deletes their history for good, and they count as failed with the error `rejected` until you retry. An output file already written keeps the old result until the run is completed again. If the [answer cache](language-models.md) is on, a retry will likely repeat the rejected result unless you clear the cache first.

A saved configuration also serves [headless runs](../developer/headless.md).
