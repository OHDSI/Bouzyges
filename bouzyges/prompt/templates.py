"""\
The messages that the OpenAI prompts are made of, with `{placeholders}` for
what a question fills in.

A placeholder is a name in braces. Any other braces are ordinary text. A
message marked `only_if_filled` is sent only when every placeholder of it has a
value; the mark itself is never sent.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

from bouzyges.prompt.base import PromptFormat

PLACEHOLDER = re.compile(r"\{(\w+)\}")
# Renders as nothing when an answer may not be refused, together with the space
# before it
_ESCAPE = "escape_instruction"
# The one key of a template message that is not of the openai library
ONLY_IF_FILLED = "only_if_filled"

Template = Sequence[Mapping[str, Any]]


def _system(content: str) -> ChatCompletionMessageParam:
    return {"role": "system", "content": content}


def _user(content: str) -> ChatCompletionMessageParam:
    return {"role": "user", "content": content}


def _optional(content: str) -> Mapping[str, Any]:
    return {**_user(content), ONLY_IF_FILLED: True}


def _instructions(
    multiple_choice: bool, structured: bool
) -> ChatCompletionMessageParam:
    if structured:
        requirements = PromptFormat.STRUCTURED_REQUIREMENTS
        instructions = PromptFormat.STRUCTURED_INSTRUCTIONS
        choice = PromptFormat.STRUCTURED_CHOICE_INSTRUCTIONS
    else:
        requirements = PromptFormat.REQUIREMENTS
        instructions = PromptFormat.INSTRUCTIONS
        choice = PromptFormat.CHOICE_INSTRUCTIONS
    if multiple_choice:
        instructions += f" {choice} {{escape_instruction}}"
    return _system(
        "\n".join(
            (
                "You are " + PromptFormat.ROLE + ".",
                "Your assignment is " + PromptFormat.TASK + ".",
                "Please note that " + requirements + ".",
                "Your exact instructions are:\n" + instructions,
            )
        )
    )


_TERM_CONTEXT = _optional(
    "Following information is provided about the term: {term_context}"
)
_ATTRIBUTE_CONTEXT = _optional(
    PromptFormat.ATTRIBUTE_BACKGROUND + "{eg_attribute_context}"
)
_OPTIONS = _user("Options, in no particular order:\n{options}")


def _questions(structured: bool) -> dict[str, Template]:
    """\
The questions about a term. Only the system message differs with the format of
the reply.
"""
    return {
        "supertype": (
            _instructions(True, structured),
            _user(
                "Given the term '{term}', what is the closest supertype or exact "
                "equivalent of its meaning from the following options?"
            ),
            _TERM_CONTEXT,
            _OPTIONS,
        ),
        "attr_presence": (
            _instructions(False, structured),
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
            _instructions(True, structured),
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
            _instructions(False, structured),
            _optional(PromptFormat.DOMAIN_STATEMENT),
            _user(
                PromptFormat.llm_subsumption_question("{term}", "{supertype}")
            ),
            _TERM_CONTEXT,
            _optional(
                "Following information is provided about the concept: "
                "{supertype_context}"
            ),
            _user(
                "Options are:\n"
                " - {yes}: The term is a subtype of the concept.\n"
                " - {no}: The term is not a subtype of the concept."
            ),
        ),
    }


STRUCTURED_TEMPLATES = _questions(structured=True)
DEFAULT_TEMPLATES: dict[str, Template] = {
    **_questions(structured=False),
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
Fill the placeholders in, and leave out the messages marked `only_if_filled`
that have an empty one.
"""
    messages = []
    for message in template:
        message = dict(message)
        optional = message.pop(ONLY_IF_FILLED, False)
        names: set[str] = set()

        def fill(text: str) -> str:
            names.update(PLACEHOLDER.findall(text))
            if not values.get(_ESCAPE):
                text = re.sub(rf" ?\{{{_ESCAPE}\}}", "", text)
            return PLACEHOLDER.sub(lambda m: values.get(m[1], m[0]), text)

        filled = map_strings(message, fill)
        if not optional or all(values.get(name) for name in names):
            messages.append(filled)
    return tuple(messages)
