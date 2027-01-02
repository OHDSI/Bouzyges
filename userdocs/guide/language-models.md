# Language models

Bouzyges works with two providers:

- [OpenAI](https://platform.openai.com/docs/api-reference/introduction), or any server with a compatible API. Set `OPENAI_API_KEY`.
- [Azure OpenAI](https://platform.openai.com/docs/libraries/azure-openai-libraries). Set `AZURE_API_KEY` and `AZURE_OPENAI_ENDPOINT`, and give the name of your deployment as `llm.model_id`.

## Endpoints

The address of each server is taken from the first of these that is there:

1. An environment variable, from the shell, a [`.env` file](#api-keys-and-the-env-file) or the window.
2. The config file, or the "Endpoint" field of the window.
3. The built-in default.

| Server | Variable | Config file | Default |
| --- | --- | --- | --- |
| OpenAI or compatible | `OPENAI_BASE_URL` | `llm.openai_endpoint` | OpenAI API |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, then `AZURE_API_ENDPOINT` | `llm.azure_endpoint` | none |
| [System One](system-one.md) | `S1_ENDPOINT` | `s1.endpoint` | TypeSafe API |
| [Snowstorm](snomed.md) | `SNOWSTORM_ENDPOINT` | `snomed.url` | `http://localhost:8080/` |
| [Hermes](snomed.md) | `HERMES_ENDPOINT` | `snomed.url` | `http://localhost:8090/` |

A run logs a warning when a variable replaces an address set in the config file.

## Request parameters

`llm.api_options`, "Additional LLM request parameters" on the "Advanced" step of the window, is added to the request of every question. By default it is `presence_penalty: -0.25`. Name the parameters as your server does:

```yaml
llm:
  api_options:
    presence_penalty: -0.25
    temperature: 0
```

What you set replaces the default as a whole: leave `presence_penalty` out, for a model that rejects it, or keep it next to your own parameters to still send it. `{}` sends none. Every value is sent as it is, `null` too. `model`, `messages` and `stream` are set by Bouzyges. A server that rejects a parameter stops the run or fails the terms. Changed parameters are not answered from the [prompt cache](#prompt-cache).

## Structured output

The model answers with a JSON object that a schema limits to the offered options, so the server and the model have to support [structured outputs](https://platform.openai.com/docs/guides/structured-outputs). A list of options too long for one schema is asked about in parts, and then the winners are asked about again.

Unstructured (free text) output is also supported, for local deployment with smaller models. Uncheck "Structured output" on the "Large Language Model" step of the window, or set it in the config file:

```yaml
llm:
  structured_output: false
```

The two have separate [prompts](prompts.md).

## API keys and the `.env` file

Bouzyges takes API keys from environment variables. To keep them in files, list [`.env` files](https://hexdocs.pm/dotenvy/dotenv-file-format.html) in the `env_files` setting. No file is read unless it is listed there or given with `--env`, not even a `.env` in the working directory. Values are taken literally: `${NAME}` in a value is not replaced by a variable.

```yaml
env_files:
  - /home/me/secrets/openai.env
```

Example content of the `.env` file:
```bash
# OpenAI requirements
# Project API key created at https://platform.openai.com/api-keys
export OPENAI_API_KEY="sk-abc...def"
# Only for an OpenAI-compatible server other than OpenAI
export OPENAI_BASE_URL="https://llm.example.org/v1"

# Azure OpenAI interface requirements
# Attainable at your organization's infrastructure team
export AZURE_API_KEY="123abcd...789"
export AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com/"
```

Each later source wins:

1. the environment Bouzyges was started with;
2. the files of `env_files`, in their order;
3. the files given with `--env`, which may be repeated.

So a listed file overrides a variable set in the shell. A listed file that does not exist stops the run before it starts.

### In the window

The "Environment" step, after the import, lists the files, to add, remove and reorder. The window remembers the list for the next launch, and opening a config file replaces it with the list of that file.

"Edit environment variables" on that step, and in the Edit menu while you edit the settings, opens a dialog with two tabs:

- **This session** holds the variables in use, with their values hidden. What you change and apply there wins over every file, including `--env`, and a field you clear unsets its variable. They are kept in memory only: they are gone when the window closes, so type them again to [resume](resume.md) a run later.
- **New .env file** saves the values you fill in to a file that only you can read, and adds it to the end of the list. The dialog to choose it starts in your documents. "Add variable" adds a row for a variable that you name yourself, and "Remove" takes it away. A name may hold the letters A to Z, digits and `_`, and must not start with a digit. It must not repeat another row or a variable that Bouzyges reads, and it needs a value. The dialog says what is wrong while "Save and add" is disabled.

Opened from some places, both tabs show only the variables needed there:

| Opened from | Variables shown |
| --- | --- |
| "Large Language Model" step | The key and endpoint of the chosen API |
| "System One" step | `S1_API_KEY`, `S1_ENDPOINT` |
| "Credentials" in the [SNOMED CT releases window](snomed.md#downloading-a-release) | `MLDS_USERNAME`, `MLDS_PASSWORD`, `UMLS_API_KEY` |

Applying, forgetting and saving there leave the other variables as they are. The "Environment" step and the Edit menu show all of them.

## Prompt cache

Answers in the prompt cache, an SQLite file (`prompt_cache.db` in the [cache directory](input-output.md#where-files-go) by default), are reused in later runs too.
