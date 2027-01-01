from __future__ import annotations

import dataclasses
import itertools
import json
from collections.abc import Collection, Mapping

from frozendict import frozendict
from pydantic import JsonValue
from openai.types.chat import ChatCompletionMessageParam

from bouzyges.parameters import (
    LLMParameters,
    PromptParameters,
    StructuredPromptParameters,
)
from bouzyges.prompt.base import (
    Prompt,
    PromptFormat,
    StructuredWords,
    keep_current_value,
)
from bouzyges.prompt.templates import (
    DEFAULT_TEMPLATES,
    STRUCTURED_TEMPLATES,
    Template,
    render,
)
from bouzyges.prompt.validation import words_from
from bouzyges.utils.exceptions import PrompterError
from bouzyges.utils.types import SCTDescription


class OpenAIPromptFormat(PromptFormat):
    """\
Default prompt format for the OpenAI API.

Outputs prompts as JSONs and contains sensible API option defaults. Custom
templates and words replace the default ones of the instance.
"""

    default_api_options = frozendict(
        # We want responses to use tokens we provide
        presence_penalty=-0.25,
        # max_tokens=1024,
    )
    templates: Mapping[str, Template] = DEFAULT_TEMPLATES

    def __init__(
        self,
        custom: PromptParameters | None = None,
        api_options: Mapping[str, JsonValue] | None = None,
    ):
        super().__init__()
        if api_options:
            # Sorted, so that the order in a file does not miss the cache
            merged = {
                **self.default_api_options,
                **dict(sorted(api_options.items())),
            }
            self.default_api_options = frozendict(
                (k, v) for k, v in merged.items() if v is not None
            )
        if custom is None:
            return
        self.templates = {
            name: getattr(custom, name) or default
            for name, default in DEFAULT_TEMPLATES.items()
        }
        self.words = words_from(custom.words)

    def _finalise_prompt(
        self,
        name: str,
        values: dict[str, str],
        options: frozenset[SCTDescription],
        escape_hatch: SCTDescription | None = None,
    ) -> Prompt:
        words = self.words
        values = {"yes": words.yes, "no": words.no, **values}
        values["escape_instruction"] = (
            words.escape_instruction.replace("{none}", words.none_word)
            if escape_hatch is not None
            else ""
        )
        return Prompt(
            render(self.templates[name], values),
            options,
            escape_hatch,
            self.default_api_options,
        )

    def _list_options(
        self,
        options: Collection[SCTDescription],
        allow_escape: bool,
        options_context: dict[SCTDescription, str] | None,
    ) -> str:
        text = ""
        for option in sorted(options):  # Sort for cache consistency
            text += f" - {self.wrap_term(option)}"
            if options_context and option in options_context:
                text += f": {options_context[option]}"
            text += "\n"
        # Remind of the escape hatch, just in case
        if allow_escape:
            words = self.words
            text += f" - {words.none_word}: {words.none_of_the_above}\n"
        return text

    def _escape_hatch(self, allow_escape: bool) -> SCTDescription | None:
        return self.words.none_word if allow_escape else None

    def form_supertype(
        self,
        term: str,
        options: Collection[SCTDescription],
        allow_escape: bool = True,
        term_context: str | None = None,
        options_context: dict[SCTDescription, str] | None = None,
    ) -> Prompt:
        if not options:
            self.logger.error("No options provided for supertype prompt")
            self.logger.debug(
                f"""Prompt context: {term_context}
  - Term: {term}
  - Options: {options}
  - Allowed escape: {allow_escape}
  - Term context: {term_context}
  - Options context: {json.dumps(options_context)}"""
            )
            raise ValueError("No options provided for supertype prompt")

        return self._finalise_prompt(
            "supertype",
            {
                "term": term,
                "term_context": term_context or "",
                "options": self._list_options(
                    options, allow_escape, options_context
                ),
            },
            frozenset(options),
            self._escape_hatch(allow_escape),
        )

    def form_attr_presence(
        self,
        term: str,
        attribute: SCTDescription,
        term_context: str | None = None,
        attribute_context: str | None = None,
    ) -> Prompt:
        return self._finalise_prompt(
            "attr_presence",
            {
                "term": term,
                "attribute": attribute,
                "term_context": term_context or "",
                "eg_attribute_context": attribute_context or "",
            },
            frozenset((self.words.yes, self.words.no)),
        )

    def form_attr_value(
        self,
        term: str,
        attribute: SCTDescription,
        options: Collection[SCTDescription],
        term_context: str | None = None,
        attribute_context: str | None = None,
        options_context: dict[SCTDescription, str] | None = None,
        allow_escape: bool = True,
        current_value: SCTDescription | None = None,
    ) -> Prompt:
        prompt = self._finalise_prompt(
            "attr_value",
            {
                "term": term,
                "attribute": attribute,
                "term_context": term_context or "",
                "eg_attribute_context": attribute_context or "",
                "options": self._list_options(
                    options, allow_escape, options_context
                ),
            },
            frozenset(options),
            self._escape_hatch(allow_escape),
        )
        if not current_value:
            return prompt
        rule: ChatCompletionMessageParam = {
            "role": "user",
            "content": keep_current_value(current_value),
        }
        return dataclasses.replace(
            prompt, prompt_message=(*prompt.prompt_message, rule)
        )

    def form_subsumption(
        self,
        term: str,
        prospective_supertype: SCTDescription,
        term_context: str | None = None,
        supertype_context: str | None = None,
        domain: str | None = None,
    ) -> Prompt:
        return self._finalise_prompt(
            "subsumption",
            {
                "term": term,
                "supertype": prospective_supertype,
                "term_context": term_context or "",
                "supertype_context": supertype_context or "",
                "domain": domain or "",
            },
            frozenset((self.words.yes, self.words.no)),
        )

    def form_note_compression(self, section: str) -> Prompt:
        """Ask to distil a section of the Editorial Guide."""
        return Prompt(
            render(self.templates["note_compression"], {"section": section})
        )


class StructuredPromptFormat(OpenAIPromptFormat):
    """\
Asks for a reply that a JSON schema restricts to the offered answers. Note
compression is free text, so it is asked as by the default format.
"""

    templates = {
        **STRUCTURED_TEMPLATES,
        "note_compression": DEFAULT_TEMPLATES["note_compression"],
    }
    words = StructuredWords()

    # Limits of the OpenAI API on the values of an enum
    MAX_VALUES = 1000
    FREE_VALUES = 250  # Up to this many, their length is not limited
    MAX_CHARACTERS = 15_000

    def __init__(
        self,
        custom: StructuredPromptParameters | None = None,
        api_options: Mapping[str, JsonValue] | None = None,
        note_compression: Template | None = None,
    ):
        super().__init__(api_options=api_options)
        templates = dict(type(self).templates)
        if note_compression:
            templates["note_compression"] = note_compression
        if custom is not None:
            for name in STRUCTURED_TEMPLATES:
                templates[name] = getattr(custom, name) or templates[name]
            self.words = words_from(custom.words, StructuredWords)
        self.templates = templates

    @staticmethod
    def wrap_term(term: str) -> str:
        return term

    def _finalise_prompt(
        self,
        name: str,
        values: dict[str, str],
        options: frozenset[SCTDescription],
        escape_hatch: SCTDescription | None = None,
    ) -> Prompt:
        prompt = super()._finalise_prompt(name, values, options, escape_hatch)
        answers = sorted(options)
        if escape_hatch is not None:
            answers.append(escape_hatch)
        schema = {
            "type": "object",
            # The order matters: the reasoning comes before the answer
            "properties": {
                "reasoning": {"type": "string"},
                "answer": {"type": "string", "enum": answers},
            },
            "required": ["reasoning", "answer"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }
        return dataclasses.replace(
            prompt,
            api_options=frozendict(
                {**prompt.api_options, "response_format": response_format}
            ),
        )

    def split_options(
        self, options: Collection[SCTDescription], allow_escape: bool
    ) -> list[Collection[SCTDescription]]:
        """\
The fewest parts of about equal size whose values each fit in one enum.
"""
        extra = [self.words.none_word] if allow_escape else []

        def fits(part: list[SCTDescription]) -> bool:
            values = [*part, *extra]
            return len(values) <= self.MAX_VALUES and (
                len(values) <= self.FREE_VALUES
                or sum(map(len, values)) <= self.MAX_CHARACTERS
            )

        ordered = sorted(options)  # For cache consistency
        # Ends: parts below FREE_VALUES fit whatever their length
        for count in itertools.count(1):
            size, larger = divmod(len(ordered), count)
            bounds = [i * size + min(i, larger) for i in range(count + 1)]
            parts = [ordered[a:b] for a, b in itertools.pairwise(bounds)]
            if all(map(fits, parts)):
                return parts

    def read_answer(
        self, reply: str, answers: Collection[SCTDescription]
    ) -> SCTDescription:
        """The answer in a reply, which has to be one of the offered ones."""
        try:
            answer = json.loads(reply)["answer"]
        except (ValueError, KeyError, TypeError) as e:
            raise PrompterError(
                "The reply is not the JSON object asked for. Does the server "
                "support response_format?"
            ) from e
        if answer not in list(answers):
            raise PrompterError(f"Not an offered answer: {answer!r}")
        return SCTDescription(answer)


def prompt_format_for(params: LLMParameters) -> OpenAIPromptFormat:
    """The format that the settings of the model ask for."""
    if params.structured_output:
        return StructuredPromptFormat(
            params.structured_prompts,
            params.api_options,
            params.prompts.note_compression,
        )
    return OpenAIPromptFormat(params.prompts, params.api_options)
