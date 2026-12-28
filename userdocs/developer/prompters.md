# Adding a prompter

It is possible to implement additional API interfaces (e.g. to locally available models) by inheriting from `PromptFormat` class to generate prompts in the correct format and inheriting from `Prompter` to provide interface to send prompts to the LLM.

A server that speaks the OpenAI API needs no new code: set [`openai_endpoint`](configuration.md#api).

## The `Prompter` class

Subclass `Prompter` from `bouzyges/prompter/base.py` and implement:

| Method | Purpose |
| --- | --- |
| `_prompt_bool_answer` | Send a prompt and return a yes or no answer |
| `_prompt_class_answer` | Send a prompt and return one of the options |
| `ping` | Tell whether the API is available |
| `report_usage` | Report the usage of the API |

Override `check_connection` to stop a run that can not get answers, and `compress_note` to support `editorial_guide_compress`. `bouzyges/prompter/openai.py` is the reference implementation.

## Wiring it in

1. Add the name to `PrompterOption` in `bouzyges/utils/types.py`.
2. Add its label to `AVAILABLE_PROMPTERS` in `bouzyges/utils/constants/__init__.py`.
3. Construct it in the `match PARAMS.api.prompter` block of `bouzyges/core/bouzyges.py`.
4. Add it to `CREDENTIALS` and `ENDPOINTS` in `bouzyges/gui/pages/model.py`. Without this, selecting it in the window raises `KeyError`.
5. Regenerate the config schema: `python -m bouzyges.parameters.schema`.

The window lists the new prompter. Its connection test, in `bouzyges/gui/connection.py`, knows only the OpenAI and Azure prompters and needs a case for yours.
