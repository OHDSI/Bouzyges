# Custom prompts

You can replace the prompts that are sent to the model. Only what differs from the default is set. Each template is a list of chat messages of any role and shape that the `openai` library declares, and must have exactly its placeholders:

| Key | Placeholders |
| --- | --- |
| `supertype` | `{term}` `{term_context}` `{options}` `{escape_instruction}` |
| `attr_presence` | `{term}` `{attribute}` `{term_context}` `{attribute_context}` `{yes}` `{no}` |
| `attr_value` | `{term}` `{attribute}` `{term_context}` `{attribute_context}` `{options}` `{escape_instruction}` |
| `subsumption` | `{term}` `{supertype}` `{term_context}` `{supertype_context}` `{yes}` `{no}` |
| `note_compression` | `{section}` |

A message marked `only_if_filled: true` is left out when any of its placeholders is empty for a question. By default these are the messages with `{term_context}`, `{attribute_context}` and `{supertype_context}`. The mark is not sent to the model. `{escape_instruction}` is empty where an answer may not be refused.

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
