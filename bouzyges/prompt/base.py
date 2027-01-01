import json
from abc import ABC, abstractmethod
from collections.abc import Collection
from dataclasses import dataclass

from frozendict import frozendict
from openai.types.chat import ChatCompletionMessageParam

from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    BooleanAnswer,
    EscapeHatch,
    JsonDict,
    JsonPrimitive,
    SCTDescription,
)


@dataclass(frozen=True, slots=True)
class Prompt:
    """\
Represents a prompt for the LLM agent to answer.

Has option to store API parameters for the answer.
"""

    prompt_message: str | tuple[ChatCompletionMessageParam, ...]
    options: frozenset[SCTDescription] | None = None
    escape_hatch: SCTDescription | None = None
    api_options: frozendict[str, JsonPrimitive] | None = None

    def __hash__(self) -> int:
        # Messages are dicts, which can not be hashed themselves
        return hash(tuple(self.to_json().values()))

    def to_json(self) -> JsonDict:
        """Convert the prompt to a JSON-serializable format for caching."""
        if isinstance(self.prompt_message, str):
            message = self.prompt_message
        else:
            message = list(self.prompt_message)

        api_options = dict(self.api_options) if self.api_options else None

        return {
            "prompt_text": json.dumps(message, sort_keys=True),
            "prompt_is_json": not isinstance(self.prompt_message, str),
            "api_options": json.dumps(api_options),
        }  # pyright: ignore[reportReturnType]  # Ruff says it's okay


_ESCAPE_TEMPLATE = (
    "If all provided options are incorrect, or imply extra information "
    "not present explicitly and unambiguously in the term, reject them "
    "and finalize the answer with the word {none}. However, if any of the "
    "offered terms matches the question, you must select it."
)


@dataclass(frozen=True, slots=True)
class Words:
    """\
The words that answers are recognised by, without their square brackets, and
the texts that offer the escape from a choice.
"""

    aye: str = BooleanAnswer.YES[1:-1]
    nay: str = BooleanAnswer.NO[1:-1]
    none: str = EscapeHatch.WORD[1:-1]
    escape_instruction: str = _ESCAPE_TEMPLATE
    none_of_the_above: str = "None of the above"

    @property
    def yes(self) -> SCTDescription:
        return SCTDescription(f"[{self.aye}]")

    @property
    def no(self) -> SCTDescription:
        return SCTDescription(f"[{self.nay}]")

    @property
    def none_word(self) -> SCTDescription:
        return SCTDescription(f"[{self.none}]")


_STRUCTURED_ESCAPE_TEMPLATE = (
    "If all provided options are incorrect, or imply extra information "
    "not present explicitly and unambiguously in the term, reject them "
    "and answer {none}. However, if any of the offered terms matches the "
    "question, you must select it."
)


@dataclass(frozen=True, slots=True)
class StructuredWords(Words):
    """\
The values of a structured answer. There is no text to find them in, so they
have no brackets.
"""

    aye: str = "True"
    nay: str = "False"
    none: str = "None"
    escape_instruction: str = _STRUCTURED_ESCAPE_TEMPLATE

    @property
    def yes(self) -> SCTDescription:
        return SCTDescription(self.aye)

    @property
    def no(self) -> SCTDescription:
        return SCTDescription(self.nay)

    @property
    def none_word(self) -> SCTDescription:
        return SCTDescription(self.none)


def keep_current_value(current_value: str) -> str:
    """The rule for going from a value to a narrower one."""
    return (
        f"The value is currently '{current_value}', and the options are "
        "narrower. Move to an option only if the term states or necessarily "
        "implies what that option adds. Otherwise keep the current value by "
        "rejecting all options."
    )


class PromptFormat(ABC):
    """\
Abstract class for formatting prompts for the LLM agent.
"""

    ROLE = (
        "a domain expert system in clinical terminology who is helping to "
        "build a semantic representation of a concept in a clinical ontology "
        "by providing information about the concept's relationships to other "
        "concepts in the ontology"
    )
    TASK = (
        "to provide information about the given term supertypes, "
        "attributes, attribute values, and other relevant information as "
        "requested, inferring them only from the term meaning and the provided "
        "context"
    )

    REQUIREMENTS = (
        "in addition to providing accurate, factually correct information, "
        "it is critically important that you provide your answer in the "
        "format requested by the system, as answers will be parsed by a "
        "machine. Your answer should ALWAYS end with a line that says 'The "
        "answer is ' and the chosen option in square brackets"
    )
    # Precedes an attribute definition in presence and value questions
    ATTRIBUTE_BACKGROUND = (
        "Background only, explaining what the attribute means (decide from "
        "the term's wording): "
    )

    # Instruction to compress an Editorial Guide section into a definition
    NOTE_COMPRESSION = (
        "Distil the section into a definition of at most two sentences saying "
        "what the attribute means and when a term expresses it. Drop authoring "
        "and modelling advice. Add nothing that is not in the section."
    )

    NO_ASSUMPTIONS = (
        "Do not assume details that are not explicitly included in the term "
        "meaning, e.g. term 'operation on abdominal region' should NOT be "
        "assumed to be a laparoscopic operation, as access method is not "
        "specified in the term. "
    )
    # Applies to every task
    INSTRUCTIONS = NO_ASSUMPTIONS + (
        "Explain your reasoning briefly, in a few "
        "sentences, before the final line; answers without reasoning are "
        "unacceptable. The automated system will look for the last answer "
        "surrounded by square brackets, e.g. [answer], so only one of the "
        "options should be selected and returned in this format."
    )
    NO_SPECULATION = (
        "Avoid options that speculate about details not explicitly included "
        "in the term meaning. For example, if the question is 'What is the "
        "topography of the pulmonary tuberculosis?', and the options are "
    )
    # Applies only when choosing from a list of concepts
    CHOICE_INSTRUCTIONS = NO_SPECULATION + (
        "[Lung structure], [Heart structure], [Kidney structure], a good "
        "answer would end with the line 'The answer is [Lung structure]'."
    )

    # The same three, where the reply is a JSON object of a fixed schema
    STRUCTURED_REQUIREMENTS = (
        "in addition to providing accurate, factually correct information, "
        "it is critically important that you reply with the JSON object "
        "requested by the system, as replies will be parsed by a machine"
    )
    STRUCTURED_INSTRUCTIONS = NO_ASSUMPTIONS + (
        "Explain your reasoning briefly, in a few sentences, in 'reasoning', "
        "then put exactly one of the options in 'answer'; answers without "
        "reasoning are unacceptable."
    )
    STRUCTURED_CHOICE_INSTRUCTIONS = NO_SPECULATION + (
        "Lung structure, Heart structure, Kidney structure, a good answer "
        "would be Lung structure."
    )
    words: Words = Words()

    DOMAIN_STATEMENT = "The term is being modelled as a kind of '{domain}'."
    """Says which entry domain the term was found to be in"""

    @staticmethod
    def llm_subsumption_question(
        term: str, prospective_supertype: SCTDescription
    ) -> str:
        """\
Stricter than what System One is asked: an LLM argues from what is usual for a
term, and assumes a cause or setting that the term does not state.
"""
        return (
            f"Is the term '{term}' a subtype of the concept "
            f"'{prospective_supertype}'? It is a subtype only if everything "
            "the concept requires follows from the meaning of the term. What "
            "is merely typical, such as a cause or setting, or how a "
            "terminology classifies it, does not count."
        )

    @staticmethod
    def subsumption_question(
        term: str, prospective_supertype: SCTDescription
    ) -> str:
        return (
            f"Is the term '{term}' a subtype of the concept "
            f"'{prospective_supertype}'? It is a subtype only if every case "
            "of the term is necessarily a case of the concept, judging from "
            "what both mean; this may follow from their meanings without "
            "being stated in the term. If it is merely possible or usually "
            "so, the term is not a subtype."
        )

    def __init__(self):
        self.logger = LOGGER.getChild("PromptFormat")

    @staticmethod
    def wrap_term(term: str) -> str:
        """Wrap a term in square brackets."""
        return f"[{term}]"

    def split_options(
        self, options: Collection[SCTDescription], allow_escape: bool
    ) -> list[Collection[SCTDescription]]:
        """The parts of a list of options that one question each can hold."""
        return [options]

    @abstractmethod
    def form_supertype(
        self,
        term: str,
        options: Collection[SCTDescription],
        allow_escape: bool = True,
        term_context: str | None = None,
        options_context: dict[SCTDescription, str] | None = None,
    ) -> Prompt:
        """\
Format a prompt for the LLM agent to choose the best matching proximal ancestor
for a term.
"""

    @abstractmethod
    def form_attr_presence(
        self,
        term: str,
        attribute: SCTDescription,
        term_context: str | None = None,
        attribute_context: str | None = None,
    ) -> Prompt:
        """\
Format a prompt for the LLM agent to decide if an attribute is present in a
term.
"""

    @abstractmethod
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
        """\
Format a prompt for the LLM agent to choose the value of an attribute in a term.
"""

    @abstractmethod
    def form_subsumption(
        self,
        term: str,
        prospective_supertype: SCTDescription,
        term_context: str | None = None,
        supertype_context: str | None = None,
        domain: str | None = None,
    ) -> Prompt:
        """\
Format a prompt for the LLM agent to decide if a term is a subtype of an
existing (primitive) concept.
"""
