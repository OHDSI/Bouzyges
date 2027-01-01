# System One

A [System One](https://docs.typesafe.ai/concepts/system-one) model answers closed questions with probabilities rather than text, and costs much less than a large language model. This is how Bouzyges is meant to run, and it is on by default: System One answers the questions, and the language model takes only those it is not sure about. The default thresholds are guesses, not tuned on data.

## Setting it up

It needs an API key of its own, `S1_API_KEY`, from [TypeSafe](https://typesafe.ai) or [OpenRouter](https://openrouter.ai), whichever serves the model. Without one, a headless run fails while preparing, and the window reports it on the "System One" step and does not start the run. To do without System One, turn it off on that step, or set in a config file:

```yaml
s1:
  enabled: false
```

To use another endpoint or model, set them on the same step, or in a config file:

```yaml
s1:
  endpoint: https://openrouter.ai/api/v1/systemone
  model: typesafe/jev-1.14
```

The API key is read from `S1_API_KEY`, in the environment or [a `.env` file](language-models.md#api-keys-and-the-env-file). `S1_ENDPOINT` [wins over](language-models.md#endpoints) `endpoint`; without either, the [TypeSafe API](https://docs.typesafe.ai/api) is used. The language model has to be set up as usual.

Before a run, and on "Test connection", Bouzyges checks that the server lists the model, which costs nothing: it reads `models` beside the endpoint, such as `/v1/models`. The TypeSafe API and [OpenRouter](https://openrouter.ai/typesafe) name models differently, for example `jev-latest` and `typesafe/jev-latest`, so set `model` to match the endpoint.

## What goes to the language model

All four kinds of question go to System One first: the starting concept, the presence of an attribute, the value of an attribute and whether the term is a subtype of a concept. It gets the same context of the term and [Editorial Guide](editorial-guide.md) definitions, and has [prompts of its own](prompts.md#system-one-prompts), apart from those of the language model. Questions that do not depend on each other are sent in one request, split into several where one would exceed the 64,000 tokens that a request may hold. Compressing the Editorial Guide is left to the language model.

- A yes-or-no question is settled if the probability of "yes" is at most `noul_reject` (0.2) or at least `noul_accept` (0.8). Anything between goes to the language model.
- A choice is settled if no other option is within `choice_band` (0.2) of the leading one, and the leader has at least `choice_min_probability` (0.6). Otherwise the language model is offered only the options within the band, without their probabilities, and may refuse them all. For the starting concept it is offered all of them, and can not refuse.
- Where every value may be refused, System One is also asked whether any option fits. If it is sure that none does, that stands; if it is not sure either way, the language model is asked.
- A choice between more than 255 options goes to the language model in full, and so does a question that does not fit in the 32,000 tokens it may take.

In the window, the thresholds are on the "System One" tab of the "Advanced" step.

The vote of `llm.repeat_prompts` applies to the language model only: System One is asked once.

## Records

The [history](../developer/history.md) says who decided each question, and keeps the probabilities of System One. The run screen tells the two apart. With a `run.cache_db`, the answers of System One are cached question by question, so new thresholds apply to them without asking again.

## When it can not be reached

Throttling and short outages are retried. If System One still can not be used, the run stops: the language model does not take over by itself. Fix the cause and [resume the run](resume.md), or start a new one without System One. A request that System One turns down as invalid or too large (status 400, 413 or 422) fails only its term.
