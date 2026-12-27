"""\
The messages that the OpenAI prompts are made of, with `{placeholders}` for
what a question fills in.

A placeholder is a name in braces. Any other braces are ordinary text.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

from bouzyges.prompt.base import PromptFormat

PLACEHOLDER = re.compile(r"\{(\w+)\}")
# Renders as nothing when an answer may not be refused, together with the space
# before it. Being part of the instructions, it does not by itself make a
# message optional
_ESCAPE = "escape_instruction"

Template = Sequence[ChatCompletionMessageParam]


def _system(content: str) -> ChatCompletionMessageParam:
    return {"role": "system", "content": content}


def _user(content: str) -> ChatCompletionMessageParam:
    return {"role": "user", "content": content}


def _instructions(multiple_choice: bool) -> ChatCompletionMessageParam:
    instructions = PromptFormat.INSTRUCTIONS
    if multiple_choice:
        instructions += (
            f" {PromptFormat.CHOICE_INSTRUCTIONS} {{escape_instruction}}"
        )
    return _system(
        "\n".join(
            (
                "You are " + PromptFormat.ROLE + ".",
                "Your assignment is " + PromptFormat.TASK + ".",
                "Please note that " + PromptFormat.REQUIREMENTS + ".",
                "Your exact instructions are:\n" + instructions,
            )
        )
    )


_TERM_CONTEXT = _user(
    "Following information is provided about the term: {term_context}"
)
_ATTRIBUTE_CONTEXT = _user(
    PromptFormat.ATTRIBUTE_BACKGROUND + "{attribute_context}"
)
_OPTIONS = _user("Options, in no particular order:\n{options}")

DEFAULT_TEMPLATES: dict[str, Template] = {
    "supertype": (
        _instructions(True),
        _user(
            "Given the term '{term}', what is the closest supertype or exact "
            "equivalent of its meaning from the following options?"
        ),
        _TERM_CONTEXT,
        _OPTIONS,
    ),
    "attr_presence": (
        _instructions(False),
        _user(
            "Can the attribute '{attribute}' be safely assumed to be present "
            "in the term '{term}'? The value of the attribute itself is not "
            "important, and may be vaguely or ambiguously defined, the "
            "question is about the presence of the attribute itself."
        ),
        _TERM_CONTEXT,
        _ATTRIBUTE_CONTEXT,
        _user(
            "Options are:\n"
            "- {yes}: The attribute is guaranteed present.\n"
            "- {no}: The attribute is absent or not guaranteed present."
        ),
    ),
    "attr_value": (
        _instructions(True),
        _user(
            "Choose the value of the attribute '{attribute}' in the term "
            "'{term}'. The answer should be the best matching option, either "
            "exact, or a likely supertype of an actual value."
        ),
        _TERM_CONTEXT,
        _ATTRIBUTE_CONTEXT,
        _OPTIONS,
    ),
    "subsumption": (
        _instructions(False),
        _user(PromptFormat.subsumption_question("{term}", "{supertype}")),
        _TERM_CONTEXT,
        _user(
            "Following information is provided about the concept: "
            "{supertype_context}"
        ),
        _user(
            "Options are:\n"
            " - {yes}: The term is a subtype of the concept.\n"
            " - {no}: The term is not a subtype of the concept."
        ),
    ),
    "note_compression": (
        _system(PromptFormat.NOTE_COMPRESSION),
        _user("{section}"),
    ),
}


def map_strings(value: Any, function: Callable[[str], str]) -> Any:
    """Apply `function` to every text of a message, sparing the roles."""
    if isinstance(value, str):
        return function(value)
    if isinstance(value, Mapping):
        return {
            key: item
            if key in ("role", "type")
            else map_strings(item, function)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [map_strings(item, function) for item in value]
    return value


def render(
    template: Template, values: Mapping[str, str]
) -> tuple[ChatCompletionMessageParam, ...]:
    """\
Fill the placeholders in. A message whose placeholders all turn out empty is
left out; one without placeholders is always kept.
"""
    messages = []
    for message in template:
        names: set[str] = set()
        texts: list[str] = []

        def fill(text: str) -> str:
            names.update(PLACEHOLDER.findall(text))
            if not values.get(_ESCAPE):
                text = re.sub(rf" ?\{{{_ESCAPE}\}}", "", text)
            text = PLACEHOLDER.sub(lambda m: values.get(m[1], m[0]), text)
            texts.append(text)
            return text

        filled = map_strings(message, fill)
        empty = bool(names) and not any(values.get(name) for name in names)
        if not empty or (names == {_ESCAPE} and any(map(str.strip, texts))):
            messages.append(filled)
    return tuple(messages)
