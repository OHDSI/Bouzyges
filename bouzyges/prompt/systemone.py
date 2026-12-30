"""\
The questions put to a System One model: what the LLM prompts ask, without what
only a text answer needs. They are fixed, custom prompts do not change them.
"""

from collections.abc import Collection

from bouzyges.prompt.base import PromptFormat

NO_ASSUMPTIONS = "Do not assume details that are not explicitly included in the term meaning."


def state(term: str, context: str | None) -> dict:
    """What all questions of one request are about."""
    if context:
        return {"term": term, "information_about_the_term": context}
    return {"term": term}


def _with_background(instructions: str, note: str | None) -> str:
    if note:
        return f"{instructions} {PromptFormat.ATTRIBUTE_BACKGROUND}{note}"
    return instructions


def _noul(instructions: str, true: str, false: str) -> dict:
    return {
        "type": "noul",
        "instructions": instructions,
        "criteria": {"true": true, "false": false},
    }


def _choice(instructions: str, options: Collection[str]) -> dict:
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": dict.fromkeys(sorted(options)),
    }


def attribute_presence(term: str, attribute: str, note: str | None) -> dict:
    return _noul(
        _with_background(
            f"Can the attribute '{attribute}' be safely assumed to be present "
            f"in the term '{term}'? The value of the attribute itself is not "
            "important, and may be vaguely or ambiguously defined, the "
            "question is about the presence of the attribute itself. "
            f"{NO_ASSUMPTIONS}",
            note,
        ),
        "The attribute is guaranteed present.",
        "The attribute is absent or not guaranteed present.",
    )


def subsumption(term: str, supertype: str) -> dict:
    return _noul(
        f"{PromptFormat.subsumption_question(term, supertype)} "
        f"{NO_ASSUMPTIONS}",
        "The term is a subtype of the concept.",
        "The term is not a subtype of the concept.",
    )


def supertype(term: str, options: Collection[str]) -> dict:
    return _choice(
        f"Given the term '{term}', what is the closest supertype or exact "
        f"equivalent of its meaning? {NO_ASSUMPTIONS}",
        options,
    )


def _keep(term: str, attribute: str, current: str) -> str:
    """The rule for going from a value to a narrower one."""
    return (
        f"The value of the attribute '{attribute}' in the term '{term}' is "
        f"currently '{current}'. Move to a narrower option only if the term "
        "states or necessarily implies what that option adds. Otherwise keep "
        "the current value."
    )


def attribute_value(
    term: str,
    attribute: str,
    options: Collection[str],
    note: str | None,
    current: str | None = None,
) -> dict:
    if current:
        return _choice(
            _with_background(_keep(term, attribute, current), note), options
        )
    return _choice(
        _with_background(
            f"Choose the value of the attribute '{attribute}' in the term "
            f"'{term}'. The answer should be the best matching option, either "
            "exact, or a likely supertype of an actual value. Avoid options "
            "that speculate about details not explicitly included in the term "
            "meaning.",
            note,
        ),
        options,
    )


def any_value_fits(
    term: str,
    attribute: str,
    options: Collection[str],
    note: str | None,
    current: str | None = None,
) -> dict:
    """Asked beside a value: a choice can not refuse its options."""
    listed = "; ".join(sorted(options))
    if current:
        return _noul(
            _with_background(
                f"{_keep(term, attribute, current)} Does the term justify any "
                f"of these narrower options? Options: {listed}.",
                note,
            ),
            "The term justifies at least one narrower option.",
            "Every option adds something that the term neither states nor "
            "necessarily implies.",
        )
    return _noul(
        _with_background(
            f"Does any of these options fit as the value of the attribute "
            f"'{attribute}' in the term '{term}', either exactly or as a "
            f"supertype of the actual value? Options: {listed}.",
            note,
        ),
        "At least one of the options fits.",
        "All options are incorrect, or imply extra information not present "
        "explicitly and unambiguously in the term.",
    )
