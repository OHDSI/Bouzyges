"""\
The questions put to a System One model: what the LLM prompts ask, without what
only a text answer needs. Their texts can be replaced; the type of a question
and the options of a choice can not.
"""

from collections.abc import Collection, Mapping
from typing import Any

from typesafe_sdk import ChoiceModel, NoulModel

from bouzyges.parameters import S1PromptParameters
from bouzyges.prompt.base import PromptFormat
from bouzyges.prompt.templates import PLACEHOLDER
from bouzyges.systemone import Asked, Question
from bouzyges.utils.types import SCTDescription

# Sent only when the Editorial Guide defines the attribute
EG_BACKGROUND = "eg_background"
NO_ASSUMPTIONS = "Do not assume details that are not explicitly included in the term meaning."
_BACKGROUND = PromptFormat.ATTRIBUTE_BACKGROUND + "{eg_attribute_context}"
# The rule for going from a value to a narrower one
_KEEP = (
    "The value of the attribute '{attribute}' in the term '{term}' is "
    "currently '{current}'. Move to a narrower option only if the term "
    "states or necessarily implies what that option adds. Otherwise keep "
    "the current value."
)

# The fields of each question, in the order that they are edited in
DEFAULT_S1_PROMPTS: dict[str, dict[str, str]] = {
    "supertype": {
        "instructions": (
            "Given the term '{term}', what is the closest supertype or exact "
            f"equivalent of its meaning? {NO_ASSUMPTIONS}"
        ),
    },
    "attr_presence": {
        "instructions": (
            "Can the attribute '{attribute}' be safely assumed to be present "
            "in the term '{term}'? The value of the attribute itself is not "
            "important, and may be vaguely or ambiguously defined, the "
            "question is about the presence of the attribute itself. "
            f"{NO_ASSUMPTIONS}"
        ),
        EG_BACKGROUND: _BACKGROUND,
        "when_true": "The attribute is guaranteed present.",
        "when_false": "The attribute is absent or not guaranteed present.",
    },
    "subsumption": {
        "instructions": (
            f"{PromptFormat.subsumption_question('{term}', SCTDescription('{supertype}'))} "
            f"{NO_ASSUMPTIONS}"
        ),
        "when_true": "The term is a subtype of the concept.",
        "when_false": "The term is not a subtype of the concept.",
    },
    "attr_value": {
        "instructions": (
            "Choose the value of the attribute '{attribute}' in the term "
            "'{term}'. The answer should be the best matching option, either "
            "exact, or a likely supertype of an actual value. Avoid options "
            "that speculate about details not explicitly included in the term "
            "meaning."
        ),
        EG_BACKGROUND: _BACKGROUND,
    },
    "attr_value_narrow": {
        "instructions": _KEEP,
        EG_BACKGROUND: _BACKGROUND,
    },
    "any_value_fits": {
        "instructions": (
            "Does any of these options fit as the value of the attribute "
            "'{attribute}' in the term '{term}', either exactly or as a "
            "supertype of the actual value? Options: {options}."
        ),
        EG_BACKGROUND: _BACKGROUND,
        "when_true": "At least one of the options fits.",
        "when_false": (
            "All options are incorrect, or imply extra information not "
            "present explicitly and unambiguously in the term."
        ),
    },
    "any_value_fits_narrow": {
        "instructions": (
            f"{_KEEP} Does the term justify any of these narrower options? "
            "Options: {options}."
        ),
        EG_BACKGROUND: _BACKGROUND,
        "when_true": "The term justifies at least one narrower option.",
        "when_false": (
            "Every option adds something that the term neither states nor "
            "necessarily implies."
        ),
    },
}


DEFAULT_S1_STATE = {
    "term": "{term}",
    "information_about_the_term": "{term_context}",
}
_LEFT_OUT = object()


def _fill(text: str, values: Mapping[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: values.get(m[1], m[0]), text)


def _fill_state(part: Any, values: Mapping[str, str]) -> Any:
    """\
Fill the texts of the state in. A text with an empty placeholder is left out, and
so is an object or a list that nothing is left of.
"""
    if isinstance(part, str):
        if any(values.get(n) == "" for n in PLACEHOLDER.findall(part)):
            return _LEFT_OUT
        return _fill(part, values)
    if isinstance(part, dict):
        filled: Any = {k: _fill_state(v, values) for k, v in part.items()}
        filled = {k: v for k, v in filled.items() if v is not _LEFT_OUT}
    elif isinstance(part, list):
        filled = [_fill_state(v, values) for v in part]
        filled = [v for v in filled if v is not _LEFT_OUT]
    else:
        return part
    return filled if filled or not part else _LEFT_OUT


class S1PromptFormat:
    """Forms the requests, with the custom texts in place of the default."""

    def __init__(self, custom: S1PromptParameters | None = None):
        changed = custom.model_dump() if custom else {}
        self.state_template = changed.pop("state", DEFAULT_S1_STATE)
        self.templates = {
            name: fields | changed.get(name, {})
            for name, fields in DEFAULT_S1_PROMPTS.items()
        }

    def state(self, term: str, context: str | None) -> dict:
        """What all questions of one request are about."""
        values = {"term": term, "term_context": context or ""}
        filled = _fill_state(self.state_template, values)
        return {} if filled is _LEFT_OUT else filled

    def _instructions(
        self, name: str, values: Mapping[str, str], note: str | None
    ) -> str:
        template = self.templates[name]
        instructions = _fill(template["instructions"], values)
        if not note:
            return instructions
        background = _fill(
            template[EG_BACKGROUND], {"eg_attribute_context": note}
        )
        return f"{instructions} {background}"

    def _noul(
        self, name: str, values: Mapping[str, str], note: str | None = None
    ) -> NoulModel:
        template = self.templates[name]
        return {
            "type": "noul",
            "instructions": self._instructions(name, values, note),
            "criteria": {
                "true": _fill(template["when_true"], values),
                "false": _fill(template["when_false"], values),
            },
        }

    def _choice(
        self,
        name: str,
        values: Mapping[str, str],
        options: Collection[str],
        note: str | None = None,
    ) -> ChoiceModel:
        return {
            "type": "choice",
            "instructions": self._instructions(name, values, note),
            "criteria": dict.fromkeys(sorted(options)),
        }

    def attribute_presence(
        self, term: str, attribute: str, note: str | None
    ) -> NoulModel:
        values = {"term": term, "attribute": attribute}
        return self._noul("attr_presence", values, note)

    def subsumption(self, term: str, supertype: str) -> NoulModel:
        values = {"term": term, "supertype": supertype}
        return self._noul("subsumption", values)

    def supertype(self, term: str, options: Collection[str]) -> ChoiceModel:
        return self._choice("supertype", {"term": term}, options)

    def attribute_value(
        self,
        term: str,
        attribute: str,
        options: Collection[str],
        note: str | None,
        current: str | None = None,
    ) -> ChoiceModel:
        values = {"term": term, "attribute": attribute}
        name = "attr_value"
        if current:
            values["current"] = current
            name = "attr_value_narrow"
        return self._choice(name, values, options, note)

    def any_value_fits(
        self,
        term: str,
        attribute: str,
        options: Collection[str],
        note: str | None,
        current: str | None = None,
    ) -> NoulModel:
        """Asked beside a value: a choice can not refuse its options."""
        values = {
            "term": term,
            "attribute": attribute,
            "options": "; ".join(sorted(options)),
        }
        name = "any_value_fits"
        if current:
            values["current"] = current
            name = "any_value_fits_narrow"
        return self._noul(name, values, note)


SAMPLE_TERM = "laparoscopic appendectomy"
SAMPLE_TERM_CONTEXT = "Removal of the appendix through small incisions."
SAMPLE_ATTRIBUTE = "Procedure site - Direct"
SAMPLE_ATTRIBUTE_CONTEXT = "The body structure that the procedure acts on."
SAMPLE_OPTIONS = ["Appendix structure", "Cecum structure"]
_CURRENT = "Intestinal structure"


def example(name: str, fmt: S1PromptFormat, filled: bool = True) -> Asked:
    """\
What is asked about a sample term by the question of the given kind, with or
without what is only there for some terms and attributes.
"""
    note = SAMPLE_ATTRIBUTE_CONTEXT if filled else None
    match name:
        case "supertype":
            question: Question = fmt.supertype(
                SAMPLE_TERM, ["Appendectomy", "Laparoscopic procedure"]
            )
        case "attr_presence":
            question = fmt.attribute_presence(
                SAMPLE_TERM, SAMPLE_ATTRIBUTE, note
            )
        case "subsumption":
            question = fmt.subsumption(SAMPLE_TERM, "Excision of appendix")
        case _:
            form = (
                fmt.any_value_fits
                if name.startswith("any_value_fits")
                else fmt.attribute_value
            )
            question = form(
                SAMPLE_TERM,
                SAMPLE_ATTRIBUTE,
                SAMPLE_OPTIONS,
                note,
                _CURRENT if name.endswith("_narrow") else None,
            )
    return {
        "state": fmt.state(
            SAMPLE_TERM, SAMPLE_TERM_CONTEXT if filled else None
        ),
        "questions": {name: question},
    }
