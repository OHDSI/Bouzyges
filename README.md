# Bouzyges

Bouzyges (pronounced boo-zee-jes) is a Python program to interactively generate semantic graphs of medical terms utilizing the SNOMED CT attribute-value pairs. The script can be interfaced with a LLM model to generate graphs in automated fashion. End result of the script is a set of SNOMED CT concepts, that serve as the closest possible strict supertypes that together fully capture the meaning of the input term.

# Citing Bouzyges
Authors of Bouzyges kindly ask you to cite the following conference publication if you use Bouzyges in your research or publish a derived work:
[https://www.ohdsi.org/2024showcase-32/](https://www.ohdsi.org/2024showcase-32/)

We include a BibTeX and a modern [Hayagriva](https://github.com/typst/hayagriva/blob/main/docs/file-format.md) citation snippets for your convenience:

## BibTeX
```bibtex
@inproceedings{Bouzyges,
    title = "Automating data standardization through ad hoc SNOMED modeling with LLM: proof of concept",
    author = "Eduard Korchmar and Vojtech Huser and Christian Reich and Alexander Davydov",
    howpublished = "\url{https://www.ohdsi.org/2024showcase-32/}",
    organization = "OHDSI",
    type = "Collaboration Showcase",
    booktitle = "OHDSI 2024 Global Symposium",
    conference = "OHDSI 2024 Global Symposium",
    year = "2024",
    month = "October",
    day = "20",
    address = "New Brunswick, NJ, USA"
}
```

## Hayagriva
```yaml
bouzyges:
    type: article
    title: "Automating data standardization through ad hoc SNOMED modeling with LLM: proof of concept"
    author:
        - Eduard Korchmar
        - Vojtech Huser
        - Christian Reich
        - Alexander Davydov
    date: 2024-10-20
    url: https://www.ohdsi.org/2024showcase-32/
    parent:
        type: conference
        title: OHDSI 2024 Global Symposium
        organization: OHDSI
        address: New Brunswick, NJ, USA
```

# Intended use

In current form, Bouzyges serves as a proof-of-concept of a novel approach to automating ontology mapping and standardization. In the future, possible applications include:

- Mapping of medical terms to SNOMED CT concepts
- SNOMED CT authoring support
- Automated SNOMED CT quality assurance
- Automated creation of custom local Standard concepts in OMOP CDM.

# Installation

Bouzyges requires Python 3.14 or later. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/OHDSI/Bouzyges.git
cd Bouzyges
uv sync
uv run bouzyges
```

With pip, run it from the clone as `python -m bouzyges`:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m bouzyges
```

## Installing without Qt

The graphical interface needs PyQt6 and qasync, which are in the `gui` extra. In a clone, `uv sync` installs them by default, through the dependency group of the same name. For headless runs only, leave the group out:

```bash
uv sync --no-group gui
export UV_NO_GROUP=gui  # or `uv run` installs the group again
uv run bouzyges --headless --config run.yaml
```

Installing the package itself takes Qt only if asked for:

```bash
pip install .              # headless only
pip install ".[gui]"       # with the graphical interface
uv tool install ".[gui]"   # the same, as a uv tool
```

`requirements.txt` includes Qt.

# Prerequisites

## SNOMED CT

Bouzyges gets SNOMED CT from a terminology server over REST, or reads an RF2 release itself. Three schemas are supported, chosen with `snomed_api_schema` in the config file or the "Source" box on the "SNOMED source" step of the GUI:

- `snowstorm` (default endpoint `http://localhost:8080/`)
- `hermes` (default endpoint `http://127.0.0.1:8090/`)
- `rf2` (no server; `snomed_url` is the path to the `Snapshot` directory of a release)

> [!WARNING]
> Unmodified [Hermes](https://github.com/wardle/hermes) does not provide everything Bouzyges needs. Its HTTP API has no route for MRCM attributes with their domain and range rules for all content types, which Bouzyges queries through `GET /v1/snomed/mrcm-domain-attributes`. Work to include the support for this path to upstream is pending.

Set `snomed_url` in the config file, or the "Endpoint URL" field in the GUI, to the endpoint of your server. If it is left empty, the default for the selected schema is used.

### The `rf2` backend

Install its optional dependencies with `uv sync --extra rf2` (with pip: `pip install rustworkx` on top of `requirements.txt`). Run with `uv run --extra rf2 bouzyges`, then choose "RF2 files" in the "Source" box, or set in the config file:

```yaml
api:
  snomed_api_schema: rf2
  snomed_url: /path/to/SnomedCT_InternationalRF2_PRODUCTION_.../Snapshot
```

It serves active concepts of the International Edition with en-US terms. The release is parsed at every start, which takes several seconds; no cache is written.

Configuration files saved before version 1.0.0 (with `snowstorm_url` and `snomed_provider`) are rejected and must be re-created.

Snowstorm version 10 with SNOMED International (July 2024 release) was tested. We recommend using the Docker image provided by SNOMED International to run Snowstorm locally and loading the SNOMED RF2 release archive via the Swagger UI.

### External links:

- [Snowstorm GitHub repository](https://github.com/IHTSDO/snowstorm)
- [Using Snowstorm with Docker](https://github.com/IHTSDO/snowstorm/blob/master/docs/using-docker.md)
- [SNOMED International release in RF2 format](https://www.nlm.nih.gov/healthit/snomedct/international.html) (hosted by NLM)

## SNOMED CT Editorial Guide

Each question about an attribute carries the attribute's definition from the
[SNOMED CT Editorial Guide](https://github.com/SNOMED-Documents/snomed-editorial-guide).
The guide is downloaded from GitHub for the SNOMED release of your server and
saved in `editorial_guide_cache/`, unless another directory is set. Available editions are checked on every run;
if GitHub can not be reached after a few attempts, a saved copy is used.

Five settings in the `api` section of the config file, also in the GUI:

- `editorial_guide` (default `true`): set to `false` to ask without definitions.
- `editorial_guide_repo`: the GitHub repository of the guide, as `owner/name`,
  if not the official one, e.g. a fork. Its editions are kept in a subdirectory
  of their own.
- `editorial_guide_tag`: use this guide tag instead of the one matching the
  release.
- `editorial_guide_dir`: keep downloaded editions in this directory. The text
  of the guide has no licence, so keep it out of version control.
- `editorial_guide_compress` (default `false`): have the LLM distil each
  definition from the whole section of the guide, instead of taking its first
  sentence. Answers are kept in the prompt cache (`cache_db`); without one, it
  is done again every run. No effect with the human prompter.

## LLM interface

Bouzyges relies on outputting LLM prompts and parsing their input; currently, three options are supported:

- Manual input: the user is prompted to input the desired LLM prompt and is expected to provide the input manually. This can be used to debug the script or test different LLMs interactively.
- [OpenAI](https://platform.openai.com/docs/api-reference/introduction): to use this API, you will need to ensure that a valid `OPENAI_API_KEY` is set either as environment variable or (recommended) in `env` file (see below). You can also set environment variables in Bouzyges GUI.
- Azure: [Azure OpenAI](https://platform.openai.com/docs/libraries/azure-openai-libraries) API is also supported. To use this API, you will need to provide the API information either an by explicitly setting environment variables or (preferred way) inside `.env` file. With Azure, the `llm_model_id` setting ("Model ID" in the GUI) takes the name of your deployment, not of the model it serves.


### Implementing new interfaces
It is possible to implement additional API interfaces (e.g. to locally available models) by inheriting from `PromptFormat` class to generate prompts in the correct format and inheriting from `Prompter` to provide interface to send prompts to the LLM.

## `.env` file
To avoid accidental exposure of API keys, we strongly recommend using [an `.env` file](https://hexdocs.pm/dotenvy/dotenv-file-format.html) to manage environment variables. Bouzyges will try to automatically load the `.env` file in the working directory using the [python-dotenv](https://pypi.org/project/python-dotenv/) library. In the GUI, `Edit > Environment variables` (also a button on the "Language model" step) takes the values, or loads them from a `.env` file of your choice; they are kept until you close it.

Example content of the `.env` file:
```bash
# OpenAI requirements
# Project API key created at https://platform.openai.com/api-keys
export OPENAI_API_KEY="sk-abc...def"

# Azure OpenAI interface requirements
# Attainable at your organization's infrastructure team
export AZURE_API_KEY="123abcd...789"
export AZURE_API_ENDPOINT="https://example.openai.azure.com/"
```

Variables already set in the shell win over the file. `--env PATH` loads another file instead of `./.env`.

## Caching of results
Bouzyges will cache all calls to LLM APIs in an SQLite database `prompt_cache.db`. Prompts to the same model with the same API options will be reused across runs. Database file can be read and analyzed by any tool supporting sqlite3 APIs. Schema DDL is stored in `bouzyges/init_prompt_cache.sql` file.


# Usage

> [!WARNING]
> Bouzyges makes a lot of API calls and may consume a LOT of tokens. Currently, processing one concept consumes tokens on magnitude of 150,000 (3 cents with gpt-4o-mini). Performant models like GPT-4o or GPT-1o will be more expensive by orders of magnitude.

```bash
uv run bouzyges                                # the GUI
uv run bouzyges --resume RUN_DIR               # the GUI, to continue a run
uv run bouzyges --config run.yaml              # the GUI, filled in from a file
uv run bouzyges --headless --config run.yaml   # run the job and exit
uv run bouzyges --headless --resume RUN_DIR    # continue an earlier run
uv run bouzyges --print-config > run.yaml      # a config with every default
```

`--headless` needs `--config` or `--resume`. It logs its progress, imports no Qt, and exits with:

- `0` if the run succeeded;
- `1` if preparing or running the job failed, including a run that finished with failed terms;
- `2` if the command line, the `--env` file or the config file is wrong, or the directory can not be resumed.

A request that fails for a passing reason (no connection, timeout, throttling, server error) is retried with growing pauses, honouring `Retry-After`: at most 12 attempts, none started later than 10 minutes after the first, with pauses of up to a minute (at least 10 s when throttled). An LLM answer that does not come within `request_timeout` is asked for again with twice the time, up to 6 times and 10 minutes, so a slow local model is waited for. Bad credentials, exhausted quota and invalid requests are not retried. A job deadline, if you need one, is for your scheduler to set.

A term that gets no result, after retries, is recorded as failed and the run goes on. It exits with `1` at the end. If 5 terms in a row fail because a server is unreachable, keeps erring, rejects the credentials or does not find the model (a request rejected on its own account, such as a term too long for the model, does not count), the SNOMED server and the LLM API are checked again. The run is aborted only if a check fails too, the quota is exhausted or the model is not found; the remaining terms are then neither processed nor recorded. Where failed terms are recorded depends on `format`:

- `JSON`: in the output file, in a `failed` list beside `items`, each entry with `term`, `metadata` and `error`;
- `SCG` and `CRS`: in a table next to the output, named like it with `.failed` before the extension (`out.csv` gives `out.failed.csv`), with the columns `vocab`, `code`, `term` and `error`.

Each run, headless or not, makes a directory of its own in `out_dir`, named like `brave-otter-20261227`, and writes everything about the run there: the log, the results, the failed terms and the [history](#run-history). Only the prompt cache and the Editorial Guide downloads live elsewhere.

Before any term is processed, the SNOMED server and the LLM API (by listing its models) are checked. These checks try only twice, so a wrong endpoint or a rejected key ends the run within seconds. A server that accepts the connection has 60 s to answer each try. A server that answers `503`, as one still loading a model does, is waited for up to 5 minutes.

The list of models has to include `llm_model_id` (a name without a tag also matches its `:latest`), or the run does not start, and the error names what the server offers. An empty list only gives a warning, and so does Azure, which lists base models, while `llm_model_id` is a deployment name there. A deployment that does not exist is found out by the first questions, and the run is aborted with an error naming it.

## Run history

Every run records `history.jsonl` in its directory, one JSON object to a line, appended as it happens, so that it holds up to the moment a run stops or breaks. Each line has an `event` and a `time`, and all but `run` a `job`, which identifies an input row by a hash of its `vocab`, `code`, `term` and context:

- `run`, the first line and one more for every [resume](#resuming-a-run): what is needed to judge whether the history is stale, namely the SNOMED release, model, prompts, application version and configuration (secrets are never part of it), the absolute path of the input file, and `format`, the schema version of the history;
- `job`: an input row and its identifier;
- `decision`: an answer of the LLM (`by` is `llm`) or of a rule (`rule`, with its `reason`: `attribute_match`, `attribute_mismatch`, `descendant_of_rejected`, `no_values`, `out_of_range` or `redundant_ancestor`). `question` is `supertype`, `attribute` or `value`, with `accepted`, the `attribute` or `concept` in question, its `parents`, and the `options` there were. An answer that a resumed run took from the history is marked `replayed`;
- `done`, `failed` or `stopped`: how a term ended, with its result, the error, or the `reason` (`cancelled` or `aborted`);
- `llm_response` and `llm_vote`, only with `history.llm_detail: true`: the messages of a question with each raw answer to them and whether it came from the cache, then the answer that won and the votes.

`history.enabled: false` turns it off, and `history.rules: false` leaves out the decisions of rules.

## Resuming a run

Resuming is for recovering a run that failed, stopped or crashed. It continues in the same run directory, appending to the history, the results and the failed terms:

- finished terms are skipped;
- failed and unfinished terms take the LLM answers recorded in the history and ask only the missing questions, with or without the prompt cache. The old failure entries of the terms retried are removed.

The settings recorded in the history, prompts included, are used as they are; `--config` can not be given with `--resume`. Secrets still come from `.env` or the environment. The input file is assumed unchanged, and rows are matched by the hash of their `vocab`, `code`, `term` and context. A history of another schema version than this Bouzyges writes, or with none, is refused, and so is a server with another SNOMED CT release than the recorded one: start a new run. The schema version changes when the history or the default prompts do, not with every release. So is a directory without a history, with nothing left to do, or whose settings no longer load. Relative paths in the settings other than the input file, such as `cache_db` or the path of an RF2 release, are read from the current directory.

Nothing keeps two processes from resuming one directory at once, so do not. A crash just after a result is written, before the history records it, leads to that result being written again.

## Graphical interface

The window opens on a choice between a new run and [resuming](#resuming-a-run) one; with `--config` it goes straight to the new run. The "Start screen" button leads back to that choice at any time but during a run. From the steps of a new run it asks first: what you have entered, environment variables included, is discarded, and the steps are as they were when the window opened (with `--config`, as that file has them). To resume, pick the directory of the run: the window shows how many terms are done, failed and pending before anything is asked. Its settings can not be edited; secrets can, under Edit > Environment variables.

For a new run, the window walks through it in seven steps, listed on the left:

1. SNOMED source
2. Editorial Guide
3. Language model
4. Input, with a preview of the first 50 rows
5. Output
6. Advanced: concurrency, prompt repetition, timeout, cache, logging and [prompts](#prompts)
7. Review and run, with the progress

The "SNOMED source", "Editorial Guide" and "Language model" steps have a "Test connection" button, which asks the server without blocking the window, gives up after a while and can be cancelled. Changing a setting discards the result. The language model is checked as at the start of a run; the button says what could not be checked, such as an Azure deployment name.

The run log is shown under every step; "Toggle run log" (`Ctrl+L`, also in the View menu) hides it.

"Stop" next to "Run" abandons a run; what it has written stays.

The "Language model" step has an endpoint field for each prompter: "OpenAI endpoint" overrides `OPENAI_BASE_URL` (`openai_endpoint` in the config file) and "Azure OpenAI endpoint" overrides `AZURE_API_ENDPOINT` (`azure_endpoint`). Left empty, the variable is used.

API keys are set in a dialog of their own: `Edit > Environment variables`.

Move with "Next" and "Back", or choose any step in the list. A step is marked with "!" while something in it would stop a run; the reason is shown under the field and on the last step, and "Run" stays disabled until it is fixed. A tick marks a step you have seen that has nothing wrong. The marks check the settings only, not whether a server answers.

The GUI offers the OpenAI and Azure prompters. Manual input (the `human` prompter) asks on the command line, so it needs `--headless`; a configuration that names it loads with a warning, and can not run until you choose another prompter.

## Configuration file

All settings of a run are in one YAML file, apart from secrets: API keys come from the environment or the `.env` file. So do endpoints, unless the file sets them. The GUI edits the same settings, and `File > Save configuration` and `Load configuration` write and read them. JSON files saved by earlier versions still load.

Any setting may be omitted and takes its default, and unknown settings are rejected. Relative paths are resolved against the current directory. `bouzyges --print-config` lists every setting with its default and a description. [`bouzyges/config.schema.json`](bouzyges/config.schema.json) is the JSON Schema of the file; editors with a YAML language server use it if the file starts with a line like:

```yaml
# yaml-language-server: $schema=/path/to/Bouzyges/bouzyges/config.schema.json
```

After changing the settings models, regenerate the schema with `python -m bouzyges.parameters.schema`.

The file is divided into several sections:

### `api`
Configures the SNOMED server, the prompt cache and the connection to the LLM. There is also an option to set the number of prompt repeats (each query is repeated several times to get "best of N" answer) and the number of concurrent threads to allow for parallel processing.

### `prompts`
Replaces the prompts of the OpenAI and Azure prompters; the `human` prompter ignores them and logs a warning. Only what differs from the default is set. Each template is a list of chat messages of any role and shape that the `openai` library declares, and must have exactly its placeholders:

| Key | Placeholders |
| --- | --- |
| `supertype` | `{term}` `{term_context}` `{options}` `{escape_instruction}` |
| `attr_presence` | `{term}` `{attribute}` `{term_context}` `{attribute_context}` `{yes}` `{no}` |
| `attr_value` | `{term}` `{attribute}` `{term_context}` `{attribute_context}` `{options}` `{escape_instruction}` |
| `subsumption` | `{term}` `{supertype}` `{term_context}` `{supertype_context}` `{yes}` `{no}` |
| `note_compression` | `{section}` |

Every message is sent, unless it is marked `only_if_filled: true` ("Only if filled" on a cell): such a message is left out when any of its placeholders is empty for a question. By default these are the messages with `{term_context}`, `{attribute_context}` and `{supertype_context}`, which are optional information. The mark is not sent to the model. `{escape_instruction}` is empty where an answer may not be refused.

`words` sets the answers that are looked for, `aye`, `nay` and `none` (written `[AYE]`, `[NAY]` and `[NONE]` in prompts, where `{yes}`, `{no}` and `{none}` stand for them), the `escape_instruction`, which must contain `{none}`, and the `none_of_the_above` text of the list of options. In YAML, quote texts with braces:

```yaml
prompts:
  words:
    aye: "YES"
    nay: "NO"
  note_compression:
    - {role: developer, content: "Define the attribute in one sentence."}
    - {role: user, content: "{section}"}
```

The prompts are checked before every run.

In the graphical interface, the Advanced step edits them "as blocks", a cell with a role for every message (hover the "?" or "!" mark to learn what is special about the first cell or one with `{escape_instruction}`), or "as JSON", the whole list of messages, for what cells can not show. Each prompt can be reset to its default, and "Show example" shows the messages sent about a sample term. Save applies the prompts to the configuration; File > Save configuration keeps them.

### `log`
Contains options to enable logging to a file (default to true) and logging level (default to DEBUG -- 10).

### `history`
The [history of each run](#run-history): `enabled` and `rules` (both default true), and `llm_detail` (default false).

### `read`
The input file name, and the CSV options passed to the `pandas.read_csv` function.

Each distinct row, by `vocab`, `code`, `term` and the other columns, is processed on its own, even if rows share a term. Exact duplicates are processed once, with a warning.

### `write`
The name of the output file in the directory of the run (a path is rejected), and the CSV options passed to the `DataFrame.to_csv` method. If JSON format is chosen for output, options will be ignored.

### `format` and `out_dir`
`format` can be either "JSON", "CRS" or "SCG". "JSON" option is recommended. `out_dir` has to exist; each run makes its [own directory](#usage) in it.


# License

By necessity of license requirements of QT graphical library, Bouzyges is licensed under GNU GPL v3.0. Please refer to the `LICENSE` file for more information. GNU GPL v3.0 is a strong copyleft license, any derivative works must also be licensed under GNU GPL v3.0, which may not be suitable for commercial use-cases.

We intend to release an embeddable version of Bouzyges under a more permissive and derivation-friendly license in the near future.

# Current work in progress

- [ ] Refactoring into submodules
- [ ] Headless library mode re-release under a softer license
- [ ] Switch to OpenAI batch processing API
- [ ] Benchmarking framework and iteration on prompts
- [ ] RAG support with SNOMED authoring documentation
- [x] Batch processing interface
- [x] Reproducible run instructions
- [x] Licensing and release preparation
- [x] SNOMED CT API optimization
- [x] OpenAI token consumption profiling
- [x] OpenAI API token consumption optimization
- [x] Automated LLM interface
- [x] SNOMED CT API interface
- [x] SNOMED CT hierarchy traversal
