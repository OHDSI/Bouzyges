# Input and output

## Input

Do not use Bouzyges for pharmaceutical products or other concepts of the drug domain: it can not handle their numeric attributes, such as strengths and counts, and such terms can fail.

The input is a CSV file with at least these columns:

| Column | Content |
| --- | --- |
| `vocab` | Vocabulary or code system of the source term |
| `code` | Code of the source term, unique in its vocabulary |
| `term` | The term to analyze |

Values of any other column are given to the model as context for the term.

```text
"code"	"term"	"vocab"
"1F66.1"	"Mansonelliasis"	"ICD-11"
"DD50.1"	"Pelvic hernia"	"ICD-11"
```

`read.file` names the input and has no default. The separator is a tab by default. The separator and the quote character are settings of [`read`](../developer/configuration.md#read).

Every row needs a `vocab` and a `code`, and the pair of `vocab` and `code` identifies the row, so each pair has to be unique. An empty or blank `vocab` or `code` is an input error, and so are rows that share a pair but differ in `term` or any other column. The input is checked when a run reads it: the run does not start, and the error names the rows or codes. Exact duplicate rows are not an error: they are processed once, with a warning. The same code in two vocabularies is fine, and so are rows that share a term.

## Run directory

Each run makes a directory of its own in `out_dir`, named like `brave-otter-20261227`, with the results and the failed terms. The log and the [run history](../developer/history.md) go there too. The log can be turned off. The window and headless runs do the same.

`out_dir` is created if it does not exist. The output file is `output.json`, or `output.csv` for `SCG` and `CRS`.

## Where files go

| What | Default | Setting |
| --- | --- | --- |
| Run directories | `Bouzyges` in your documents | `out_dir` |
| Prompt cache | `prompt_cache.db` in the cache directory | `run.cache_db` |
| Editorial Guide editions | `editorial_guide_cache` in the cache directory | `eg.dir` |

| Directory | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Cache | `~/.cache/Bouzyges` | `~/Library/Caches/Bouzyges` | `%LOCALAPPDATA%\OHDSI\Bouzyges\Cache` |
| Configuration | `~/.config/Bouzyges` | `~/Library/Application Support/Bouzyges` | `%LOCALAPPDATA%\OHDSI\Bouzyges` |

The configuration directory holds the list of `.env` files that the window remembers. In the window, the dialog of input files starts in your documents, and those of config files in `Bouzyges` there.

A relative path in a setting is taken from the current directory. A warning at the start of the run says where it leads.

## When the output is written

The output file is written when the run is completed, that is when every term is done or has failed. The window then shows the [result screen](gui.md#results). Nothing is written to it during the run. A run that stops or crashes with terms still pending leaves no output file, and its results are in the [run history](../developer/history.md): [resume](resume.md) the run to complete it. A stopped retry of a failed term leaves the term failed, so the run stays completed.

Every completion writes the whole file anew, together with the table of failed terms of `SCG` and `CRS`. So after you reject results or retry terms, the files keep what they had until the run is completed again.

## Output formats

The `format` setting takes `JSON` (recommended), `SCG` ([SNOMED CT Compositional Grammar](http://snomed.org/scg)) or `CRS` ([Concept Relationship Stage](https://github.com/OHDSI/Vocabulary-v5.0)). With `history_only`, "Decide later" in the window, the run writes no output file, and you export the results from the [result screen](gui.md#results) afterwards.

### JSON

An object with a list of `items`, one for each term:

| Field | Content |
| --- | --- |
| `term` | The source term |
| `attributes` | Pairs of `attribute` and `value`, each with `id` and `pt` |
| `proximal_ancestors` | Supertypes, each with `conceptId` and `pt` |
| `scg` | The SNOMED CT compositional grammar expression |
| `metadata` | `vocab` and `code` of the input row |

A `failed` list is added if a term [fails](errors.md#some-terms-fail). The CSV options of `write` have no effect on JSON.

### SNOMED CT Compositional Grammar (`SCG`)

Columns: `vocab`, `code`, `term`, one for each attribute, `scg`, `ancestors_json` and `ancestors_scg`. Grouping rules are not applied.

### Concept Relationship Stage (`CRS`)

Columns: `concept_code_1`, `vocabulary_id_1`, `concept_code_2`, `vocabulary_id_2`, `relationship_id`, `valid_start_date`, `valid_end_date` and `invalid_reason`. `valid_start_date` is the date the run was first started, also if it was resumed or exported later.
