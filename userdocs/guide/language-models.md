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

By default each question is sent with `response_format` set to a strict JSON schema. The reply is then an object with a short `reasoning` and an `answer` that has to be one of the offered values. With `llm.structured_output: false`, or with "Structured output" unchecked on the "Language model" step of the window, the answer is read out of free text, where the model writes it in square brackets.

```yaml
llm:
  structured_output: false
```

The server and the model have to support [structured outputs](https://platform.openai.com/docs/guides/structured-outputs), for Azure also in the API version. One that rejects the request, or replies with anything else, stops the run or fails the terms. There is no fallback to free text: turn structured output off for such a server.

The schema holds at most 1000 options, or 15,000 characters of them once there are more than 250. A longer list is split into parts of about equal size, each asked as a question of its own, and the answers that won are asked about again, in as many rounds as needed. A single winner is taken as it is. System One and free text do not split lists this way.

Structured output has [prompts of its own](prompts.md#structured-output-prompts). The note compression of the [Editorial Guide](editorial-guide.md) stays free text.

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

Answers in the prompt cache, an SQLite file (`prompt_cache.db` by default), are reused in later runs too.
