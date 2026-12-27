"""\
Whether custom prompts can be used: the messages are what the openai library
declares, and each template has the placeholders of the default one, no more and
no less.
"""

from collections.abc import Iterable, Mapping
from typing import Any, get_args, get_type_hints

import pydantic
from openai.types.chat import ChatCompletionMessageParam

from bouzyges.parameters import PromptParameters, WordParameters
from bouzyges.prompt.base import Words
from bouzyges.prompt.templates import (
    DEFAULT_TEMPLATES,
    ONLY_IF_FILLED,
    PLACEHOLDER,
    map_strings,
)

LABELS = {
    "supertype": "Supertype",
    "attr_presence": "Attribute presence",
    "attr_value": "Attribute value",
    "subsumption": "Subsumption",
    "note_compression": "Note compression",
}
WORDS_LABEL = "Special words"

# The message types of the library, by the role that each declares
_MESSAGE_TYPES = {
    get_args(get_type_hints(message)["role"])[0]: pydantic.TypeAdapter(message)
    for message in get_args(ChatCompletionMessageParam)
}
ROLES: tuple[str, ...] = tuple(_MESSAGE_TYPES)


def words_from(custom: WordParameters | None) -> Words:
    """The default words, with the custom ones in their places."""
    return Words(**custom.model_dump()) if custom else Words()


def placeholders(template: Any) -> set[str]:
    names: set[str] = set()

    def collect(text: str) -> str:
        names.update(PLACEHOLDER.findall(text))
        return text

    map_strings(template, collect)
    return names


def _exhaust(value: Any) -> None:
    # The library declares lists as iterables, which pydantic only checks as
    # they are read
    if isinstance(value, Mapping):
        value = value.values()
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        for item in value:
            _exhaust(item)


def check_message(message: Any) -> list[str]:
    """\
Why the library's types do not allow the message, apart from the
`only_if_filled` mark, which must be true or false.
"""
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(role, str) or role not in _MESSAGE_TYPES:
        return [f"a message needs a role, one of {', '.join(ROLES)}."]
    message = dict(message)
    if not isinstance(message.pop(ONLY_IF_FILLED, False), bool):
        return [f"{ONLY_IF_FILLED} must be true or false."]
    try:
        _exhaust(_MESSAGE_TYPES[role].validate_python(message, extra="forbid"))
    except pydantic.ValidationError as e:
        found = []
        for error in e.errors()[:3]:
            # Leave out the names of the types that were tried
            where = ".".join(
                str(part)
                for part in error["loc"]
                if not str(part).startswith(("generator[", "ChatCompletion"))
            )
            found.append(f"{where}: {error['msg']}.")
        return found
    return []


def _braced(names: set[str]) -> str:
    return ", ".join(f"{{{name}}}" for name in sorted(names))


def _check_placeholders(text: Any, expected: set[str]) -> list[str]:
    found = placeholders(text)
    problems = []
    if missing := expected - found:
        problems.append(f"Missing {_braced(missing)}.")
    if unknown := found - expected:
        problems.append(f"Unknown {_braced(unknown)}.")
    return problems


def check_template(name: str, template: Any) -> list[str]:
    if not isinstance(template, list | tuple) or not template:
        return ["A template is a list of at least one message."]
    problems = [
        f"Message {number}: {problem}"
        for number, message in enumerate(template, start=1)
        for problem in check_message(message)
    ]
    return problems + _check_placeholders(
        template, placeholders(DEFAULT_TEMPLATES[name])
    )


def check_words(words: Words) -> list[str]:
    problems = []
    short = {"AYE": words.aye, "NAY": words.nay, "NONE": words.none}
    for name, word in short.items():
        if not word.strip():
            problems.append(f"The {name} word is empty.")
        elif any(c in word for c in "[]\n"):
            problems.append(
                f"The {name} word can not have square brackets or line breaks."
            )
    if len(set(short.values())) < len(short):
        problems.append("The AYE, NAY and NONE words must differ.")
    for label, text, expected in (
        ("escape instruction", words.escape_instruction, {"none"}),
        ('"None of the above" text', words.none_of_the_above, set()),
    ):
        if not text.strip():
            problems.append(f"The {label} is empty.")
        else:
            problems += [
                f"The {label}: {problem}"
                for problem in _check_placeholders(text, expected)
            ]
    return problems


def prompt_problems(custom: PromptParameters) -> list[str]:
    """Why the custom prompts can not be used, each naming where."""
    problems = [
        f"{LABELS[name]} prompt: {problem}"
        for name in DEFAULT_TEMPLATES
        if (template := getattr(custom, name)) is not None
        for problem in check_template(name, template)
    ]
    return problems + [
        f"{WORDS_LABEL}: {problem}"
        for problem in check_words(words_from(custom.words))
    ]
