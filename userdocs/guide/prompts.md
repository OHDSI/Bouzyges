# Custom prompts

You can replace the prompts that are sent to the model. Only what differs from the default is set. Each template is a list of chat messages of any role and shape that the `openai` library declares, and must have exactly its placeholders:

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

## System One prompts

[System One](system-one.md) is asked closed questions, so its prompts are not chat messages. Each question has `instructions`, and a yes-or-no question also says what "yes" (`when_true`) and "no" (`when_false`) mean. Its type and the options of a choice can not be changed. Set only what differs from the default:

| Key | Fields | Placeholders |
| --- | --- | --- |
| `supertype` | `instructions` | `{term}` |
| `attr_presence` | `instructions` `when_true` `when_false` `eg_background` | `{term}` `{attribute}` |
| `subsumption` | `instructions` `when_true` `when_false` | `{term}` `{supertype}` |
| `attr_value` | `instructions` `eg_background` | `{term}` `{attribute}` |
| `attr_value_narrow` | `instructions` `eg_background` | `{term}` `{attribute}` `{current}` |
| `any_value_fits` | `instructions` `when_true` `when_false` `eg_background` | `{term}` `{attribute}` `{options}` |
| `any_value_fits_narrow` | `instructions` `when_true` `when_false` `eg_background` | `{term}` `{attribute}` `{current}` `{options}` |

The placeholders of a question may be spread over its fields, `eg_background` apart. That one is added to the instructions only when the [Editorial Guide](editorial-guide.md) defines the attribute, and must have `{eg_attribute_context}`, which stands for the definition. The `_narrow` questions are asked when going from a value to a more specific one, `{current}` being the value so far.

```yaml
s1:
  prompts:
    attr_presence:
      when_true: "The term states or implies the attribute {attribute}."
      eg_background: "Definition: {eg_attribute_context}"
```

What is known about the term is sent separately, as `term` and `information_about_the_term`; these names are fixed.
