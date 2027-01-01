# Language models

Bouzyges works with two providers:

- [OpenAI](https://platform.openai.com/docs/api-reference/introduction), or any server with a compatible API. Set `OPENAI_API_KEY`.
- [Azure OpenAI](https://platform.openai.com/docs/libraries/azure-openai-libraries). Set `AZURE_API_KEY` and `AZURE_API_ENDPOINT`, and give the name of your deployment as `llm.model_id`.

## Endpoints

In the config file, `llm.openai_endpoint` overrides `OPENAI_BASE_URL`, for an OpenAI-compatible server, and `llm.azure_endpoint` overrides `AZURE_API_ENDPOINT`.

## Request parameters

`llm.api_options`, "LLM request parameters" on the "Advanced" step of the window, is added to every completion request. Name the parameters as your server does:

```yaml
llm:
  api_options:
    temperature: 0
    presence_penalty: null
```

The only default is `presence_penalty: -0.25`. A null value leaves a parameter out, for a model that rejects it. `model`, `messages` and `stream` are set by Bouzyges. A server that rejects a parameter stops the run or fails the terms. Changed parameters are not answered from the [prompt cache](#prompt-cache).

## Structured output

The model answers with a JSON object that a schema limits to the offered options, so the server and the model have to support [structured outputs](https://platform.openai.com/docs/guides/structured-outputs). A list of options too long for one schema is asked about in parts, and then the winners are asked about again.

Unstructured (free text) output is also supported, for local deployment with smaller models. Uncheck "Structured output" on the "Language model" step of the window, or set it in the config file:

```yaml
llm:
  structured_output: false
```

The two have separate [prompts](prompts.md).

## API keys and the `.env` file

To avoid accidental exposure of API keys, we strongly recommend using [an `.env` file](https://hexdocs.pm/dotenvy/dotenv-file-format.html) to manage environment variables. Bouzyges will try to automatically load the `.env` file in the working directory using the [python-dotenv](https://pypi.org/project/python-dotenv/) library.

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
export AZURE_API_ENDPOINT="https://example.openai.azure.com/"
```

Variables already set in the shell win over the file. `--env PATH` loads another file instead of `./.env`.

## Prompt cache

Answers in the prompt cache, an SQLite file (`prompt_cache.db` in the [cache directory](input-output.md#where-files-go) by default), are reused in later runs too.
