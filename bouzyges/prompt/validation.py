"""\
Whether custom prompts can be used: the messages are what the openai library
declares, and each template has the placeholders of the default one, no more and
no less. System One prompts have the fields and the placeholders of the default
ones.
"""

import json
from collections.abc import Iterable, Mapping
from typing import Any, get_args, get_type_hints

import pydantic
from openai.types.chat import ChatCompletionMessageParam

from bouzyges.parameters import (
    CompressionPromptParameters,
    PromptParameters,
    RunParameters,
    S1PromptParameters,
    StructuredPromptParameters,
    WordParameters,
)
from bouzyges.prompt.base import StructuredWords, Words
from bouzyges.prompt.systemone import (
    DEFAULT_S1_PROMPTS,
    EG_BACKGROUND,
    S1PromptFormat,
    example,
)
from bouzyges.prompt.templates import (
    DEFAULT_TEMPLATES,
    ONLY_IF_FILLED,
    PLACEHOLDER,
    map_strings,
)
from bouzyges.systemone import format_problems

LABELS = {
    "supertype": "Supertype",
    "attr_presence": "Attribute presence",
    "attr_value": "Attribute value",
    "subsumption": "Subsumption",
    "note_compression": "Note compression",
}
WORDS_LABEL = "Special words"
STATE_LABEL = "Request state"
S1_LABELS = {
    "supertype": "Supertype",
    "attr_presence": "Attribute presence",
    "subsumption": "Subsumption",
    "attr_value": "Attribute value",
    "attr_value_narrow": "Narrower value",
    "any_value_fits": "Any value fits",
    "any_value_fits_narrow": "Any narrower value fits",
}

# The message types of the library, by the role that each declares
_MESSAGE_TYPES = {
    get_args(get_type_hints(message)["role"])[0]: pydantic.TypeAdapter(message)
    for message in get_args(ChatCompletionMessageParam)
}
ROLES: tuple[str, ...] = tuple(_MESSAGE_TYPES)


def words_from[W: Words](
    custom: WordParameters | None, kind: type[W] = Words
) -> W:
    """The default words of a kind, with the custom ones in their places."""
    return kind(**custom.model_dump()) if custom else kind()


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


def prompt_problems(
    custom: PromptParameters | StructuredPromptParameters,
) -> list[str]:
    """Why the custom prompts can not be used, each naming where."""
    structured = isinstance(custom, StructuredPromptParameters)
    prefix = "Structured output: " if structured else ""
    kind = StructuredWords if structured else Words
    problems = [
        f"{prefix}{LABELS[name]} prompt: {problem}"
        for name in DEFAULT_TEMPLATES
        if (template := getattr(custom, name, None)) is not None
        for problem in check_template(name, template)
    ]
    return problems + [
        f"{prefix}{WORDS_LABEL}: {problem}"
        for problem in check_words(words_from(custom.words, kind))
    ]


def compression_prompt_problems(
    custom: CompressionPromptParameters,
) -> list[str]:
    template = custom.note_compression
    if template is None:
        return []
    return [
        f"{LABELS['note_compression']} prompt: {problem}"
        for problem in check_template("note_compression", template)
    ]


def check_s1_prompt(name: str, fields: Any) -> list[str]:
    """Why the fields of one System One question can not be used."""
    default = DEFAULT_S1_PROMPTS[name]
    if not isinstance(fields, dict) or fields.keys() != default.keys():
        return [f"The fields have to be {', '.join(default)}."]
    if empty := [
        key
        for key, text in fields.items()
        if not isinstance(text, str) or not text.strip()
    ]:
        return [f"{key} needs a text." for key in empty]

    def texts(of: dict) -> list[str]:
        return [text for key, text in of.items() if key != EG_BACKGROUND]

    # Placeholders may move between the fields of one question
    problems = _check_placeholders(texts(fields), placeholders(texts(default)))
    if EG_BACKGROUND in default:
        problems += [
            f"{EG_BACKGROUND}: {problem}"
            for problem in _check_placeholders(
                fields[EG_BACKGROUND], placeholders(default[EG_BACKGROUND])
            )
        ]
    return problems


def check_s1_state(template: Any) -> list[str]:
    """Why the state can not be sent."""
    if not isinstance(template, dict) or not template:
        return ["The state is a JSON object that is not empty."]
    try:
        json.dumps(template, allow_nan=False)
    except (TypeError, ValueError) as e:
        return [f"The state can not be sent as JSON: {e}"]

    def texts(part: Any) -> list[str]:
        """The texts of the values: placeholders in keys are not filled."""
        if isinstance(part, str):
            return [part]
        if isinstance(part, dict):
            part = list(part.values())
        if isinstance(part, list):
            return [text for item in part for text in texts(item)]
        return []

    found = texts(template)
    problems = _check_placeholders(found, {"term", "term_context"})
    if not problems and not any(
        "term" in (names := placeholders(text)) and "term_context" not in names
        for text in found
    ):
        problems.append(
            "{term} needs a value without {term_context}, or it is left out "
            "with an empty context."
        )
    return problems


def s1_prompt_problems(custom: S1PromptParameters) -> list[str]:
    """Why the custom System One prompts can not be used, each naming where."""
    fmt = S1PromptFormat(custom)
    problems = [
        f"System One {S1_LABELS[name]} prompt: {problem}"
        for name, fields in fmt.templates.items()
        for problem in check_s1_prompt(name, fields)
    ]
    problems += [
        f"System One {STATE_LABEL}: {problem}"
        for problem in check_s1_state(fmt.state_template)
    ]
    if problems:
        return problems
    # What the texts make of a term has to be in the format of a request
    return [
        f"System One {S1_LABELS[name]} request: {problem}"
        for name in fmt.templates
        for filled in (True, False)
        for problem in format_problems(example(name, fmt, filled))
    ]


def run_prompt_problems(params: RunParameters) -> list[str]:
    """All that keeps the prompts of a run from being used."""
    return (
        prompt_problems(params.llm.prompts)
        + prompt_problems(params.llm.structured_prompts)
        + compression_prompt_problems(params.llm.compression_prompts)
        + s1_prompt_problems(params.s1.prompts)
    )
