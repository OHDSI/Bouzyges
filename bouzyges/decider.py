"""\
The seam between a worker and the model: the worker collects the questions that
do not depend on each other, and a decider answers them.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Collection, Sequence

from bouzyges.prompter import Prompter
from bouzyges.utils.types import EscapeHatch, SCTDescription

# What is asked about, as the history names it, except for subsumption, which
# it records as "supertype" too
SUPERTYPE = "supertype"
"""Which entry domain the term is in; it can not be refused"""
ATTRIBUTE = "attribute"
"""Whether an attribute is present in the term"""
VALUE = "value"
"""Which value an attribute has; every option can be refused"""
SUBSUMPTION = "subsumption"
"""Whether the term is a subtype of a concept"""

LLM = "llm"


@dataclasses.dataclass(frozen=True)
class Question:
    """A closed question about a term."""

    kind: str
    subject: SCTDescription | None = None
    """The attribute, or the prospective supertype"""
    options: Collection[SCTDescription] = ()
    note: str | None = None
    """Editorial Guide definition of the attribute"""


@dataclasses.dataclass(frozen=True)
class Verdict:
    """The answer to a question, and who gave it."""

    answer: bool | SCTDescription | EscapeHatch
    by: str = LLM
    s1: dict | None = None
    """Scores of the System One model, if it was asked"""
    replayed: bool = False
    """Taken from the history of the run, not asked again"""

    def recorded_with(self) -> dict:
        """Fields of the decision event that describe the verdict."""
        fields: dict = {"replayed": self.replayed}
        if self.s1 is not None:
            fields["s1"] = self.s1
        return fields


def _ignore(index: int) -> None:
    _ = index


class Decider(ABC):
    @abstractmethod
    def decide(
        self,
        term: str,
        context: str | None,
        questions: Sequence[Question],
        asking: Callable[[int], None] = _ignore,
    ) -> AsyncIterator[tuple[int, Verdict]]:
        """\
Answer the questions, yielding each verdict with the index of its question as
soon as it is there, so that none is lost if a later one fails. `asking` is
called with the index of a question before it is put to a model.
"""

    def report_usage(self) -> None:
        """Log what the answers have cost."""


class LLMDecider(Decider):
    """Asks the prompter one question at a time."""

    def __init__(self, prompter: Prompter):
        self.prompter = prompter

    async def decide(
        self,
        term: str,
        context: str | None,
        questions: Sequence[Question],
        asking: Callable[[int], None] = _ignore,
    ) -> AsyncIterator[tuple[int, Verdict]]:
        for index, question in enumerate(questions):
            asking(index)
            yield index, Verdict(await self.ask(term, context, question))

    async def ask(
        self, term: str, context: str | None, question: Question
    ) -> bool | SCTDescription | EscapeHatch:
        match question.kind:
            case "supertype":
                return await self.prompter.prompt_supertype(
                    term, question.options, False, context
                )
            case "attribute":
                return await self.prompter.prompt_attr_presence(
                    term,
                    question.subject,
                    context,
                    attribute_context=question.note,
                )
            case "value":
                return await self.prompter.prompt_attr_value(
                    term,
                    question.subject,
                    question.options,
                    context,
                    attribute_context=question.note,
                    allow_escape=True,
                )
            case "subsumption":
                return await self.prompter.prompt_subsumption(
                    term,
                    prospective_supertype=question.subject,
                    term_context=context,
                )
            case _:
                raise ValueError(f"Unknown kind of question: {question.kind}")

    def report_usage(self) -> None:
        self.prompter.report_usage()
