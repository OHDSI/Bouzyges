# Custom prompts

You can replace the prompts that are sent to the model. `llm.prompts`, described first, is what free text is asked with; [structured output](#structured-output-prompts), the default, has its own set. Only what differs from the default is set. Each template is a list of chat messages of any role and shape that the `openai` library declares, and must have exactly its placeholders:

| Key | Placeholders |
| --- | --- |
| `supertype` | `{term}` `{term_context}` `{options}` `{escape_instruction}` |
| `attr_presence` | `{term}` `{attribute}` `{term_context}` `{eg_attribute_context}` `{yes}` `{no}` |
| `attr_value` | `{term}` `{attribute}` `{term_context}` `{eg_attribute_context}` `{options}` `{escape_instruction}` |
| `subsumption` | `{term}` `{supertype}` `{term_context}` `{supertype_context}` `{yes}` `{no}` |
| `note_compression` | `{section}` |

A message marked `only_if_filled: true` is left out when any of its placeholders is empty for a question. By default these are the messages with `{term_context}`, `{eg_attribute_context}` and `{supertype_context}`. The mark is not sent to the model. `{escape_instruction}` is empty where an answer may not be refused.

`words` sets the answers that are looked for, `aye`, `nay` and `none` (written `[AYE]`, `[NAY]` and `[NONE]` in prompts, where `{yes}` and `{no}` stand for the first two), the `escape_instruction`, which must contain `{none}` to stand for the third, and the `none_of_the_above` text of the list of options. In YAML, quote texts with braces:

```yaml
llm:
  prompts:
    words:
      aye: "YES"
      nay: "NO"
    note_compression:
      - {role: developer, content: "Define the attribute in one sentence."}
      - {role: user, content: "{section}"}
```

The prompts are checked before every run.

## Structured output prompts

With [structured output](language-models.md#structured-output), the default, `llm.structured_prompts` is used instead of `llm.prompts`. It has the same keys and placeholders, except `note_compression`, which is always taken from `llm.prompts`. The two sets are separate: a change to one does not change the other.

Its `words` are the values that `answer` may have, written without brackets: `True`, `False` and `None` by default. In the window, "LLM structured prompts" on the "Advanced" step edits them.

```yaml
llm:
  structured_prompts:
    words:
      aye: "Yes"
      nay: "No"
```

## System One prompts

[System One](system-one.md) is asked closed questions, so its prompts are not chat messages. Each question has `instructions`, and a yes-or-no question also says what "yes" (`when_true`) and "no" (`when_false`) mean. Its type and the options of a choice can not be changed. Set only what differs from the default:

| Key | Fields | Placeholders |
| --- | --- | --- |
| `supertype` | `instructions` | `{term}` |
| `attr_presence` | `instructions` `eg_background` `when_true` `when_false` | `{term}` `{attribute}` |
| `subsumption` | `instructions` `when_true` `when_false` | `{term}` `{supertype}` |
| `attr_value` | `instructions` `eg_background` | `{term}` `{attribute}` |
| `attr_value_narrow` | `instructions` `eg_background` | `{term}` `{attribute}` `{current}` |
| `any_value_fits` | `instructions` `eg_background` `when_true` `when_false` | `{term}` `{attribute}` `{options}` |
| `any_value_fits_narrow` | `instructions` `eg_background` `when_true` `when_false` | `{term}` `{attribute}` `{current}` `{options}` |

The placeholders of a question may be spread over its fields, `eg_background` apart. That one is added to the instructions only when the [Editorial Guide](editorial-guide.md) defines the attribute, and must have `{eg_attribute_context}`, which stands for the definition. The `_narrow` questions are asked when going from a value to a more specific one, `{current}` being the value so far.

```yaml
s1:
  prompts:
    attr_presence:
      when_true: "The term states or implies the attribute {attribute}."
      eg_background: "Definition: {eg_attribute_context}"
```

What is known about the term is sent beside the questions, as their `state`. You can replace it with any JSON object, to rename its keys, add fields or nest them. This is the default:

```yaml
s1:
  prompts:
    state:
      term: "{term}"
      information_about_the_term: "{term_context}"
```

`{term}` and `{term_context}` are filled in texts only, not in key names, and both have to appear. A text with an empty placeholder is left out with its key, as is an object or a list that nothing is left of. So `{term}` also needs a text without `{term_context}`, which most terms do not have. Changing the state changes every request, so no cached answer of System One is used again.
