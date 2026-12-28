# Language models

Bouzyges works with two providers:

- [OpenAI](https://platform.openai.com/docs/api-reference/introduction), or any server with a compatible API. Set `OPENAI_API_KEY`.
- [Azure OpenAI](https://platform.openai.com/docs/libraries/azure-openai-libraries). Set `AZURE_API_KEY` and `AZURE_API_ENDPOINT`, and give the name of your deployment as `llm_model_id` ("Deployment name" in the window).

## Endpoints

"OpenAI endpoint" overrides `OPENAI_BASE_URL` (`openai_endpoint` in the config file), for an OpenAI-compatible server. "Azure OpenAI endpoint" overrides `AZURE_API_ENDPOINT` (`azure_endpoint`). Left empty, the variable is used.

## API keys and the `.env` file

To avoid accidental exposure of API keys, we strongly recommend using [an `.env` file](https://hexdocs.pm/dotenvy/dotenv-file-format.html) to manage environment variables. Bouzyges will try to automatically load the `.env` file in the working directory using the [python-dotenv](https://pypi.org/project/python-dotenv/) library. In the GUI, `Edit > Environment variables` (also a button on the "Language model" step) takes the values, or loads them from a `.env` file of your choice; they are kept until you close it.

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

The prompt cache is an SQLite database file, `prompt_cache.db` by default. It is on by default. Answers to earlier prompts are reused, also in later runs.
