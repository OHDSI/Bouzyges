"""\
The seam between a worker and the model: the worker collects the questions that
do not depend on each other, and a decider answers them.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncIterator,
    Callable,
    Collection,
    Iterator,
    Sequence,
)
from typing import cast

from bouzyges.history import asking_about
from bouzyges.parameters import SystemOneParameters
from bouzyges.prompt import systemone as s1_prompts
from bouzyges.prompter import Prompter
from bouzyges.systemone import (
    MAX_CHOICES,
    QUESTION_TOKEN_LIMIT,
    REQUEST_TOKEN_LIMIT,
    TOKEN_MARGIN,
    ChoiceAnswer,
    NoulAnswer,
    SystemOneClient,
    estimate_tokens,
)
from bouzyges.systemone import Answer as S1Answer
from bouzyges.systemone import Question as S1Question
from bouzyges.utils.constants import NULL_ANSWER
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
S1 = "s1"
# Who answers through a model, not a rule
MODELS = frozenset({LLM, S1})


@dataclasses.dataclass(frozen=True)
class Question:
    """A closed question about a term."""

    kind: str
    subject: SCTDescription | None = None
    """The attribute, or the prospective supertype"""
    options: Collection[SCTDescription] = ()
    note: str | None = None
    """Editorial Guide definition of the attribute"""
    current: SCTDescription | None = None
    """The value so far, which the options are narrower than"""
    domain: str | None = None
    """The entry domain of the term, told to the LLM about subsumption"""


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

    async def check_connection(self) -> None:
        """Raise if what this decider asks beside the LLM can not be used."""

    def describe(self) -> dict | None:
        """What answers before the LLM, for the header of the history."""
        return None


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
        with asking_about(question.kind):
            return await self._ask(term, context, question)

    async def _ask(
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
                    **{"current_value": question.current}
                    if question.current
                    else {},
                )
            case "subsumption":
                return await self.prompter.prompt_subsumption(
                    term,
                    prospective_supertype=question.subject,
                    term_context=context,
                    domain=question.domain,
                )
            case _:
                raise ValueError(f"Unknown kind of question: {question.kind}")

    def report_usage(self) -> None:
        self.prompter.report_usage()


class CascadeDecider(Decider):
    """\
Puts all the questions to a System One model in one request, or as few as they
fit in, and asks the LLM only those that it is not sure about.
"""

    def __init__(
        self,
        s1: SystemOneClient,
        llm: LLMDecider,
        parameters: SystemOneParameters,
    ):
        self.s1 = s1
        self.llm = llm
        self.parameters = parameters
        self.prompts = s1_prompts.S1PromptFormat(parameters.prompts)

    async def decide(
        self,
        term: str,
        context: str | None,
        questions: Sequence[Question],
        asking: Callable[[int], None] = _ignore,
    ) -> AsyncIterator[tuple[int, Verdict]]:
        state = self.prompts.state(term, context)
        unfit: list[int] = []
        # All that a request has paid for is yielded before the next one
        for batch, requests in self._batches(state, term, questions, unfit):
            for index in batch:
                asking(index)
            # One call is about questions of one kind
            with asking_about(questions[0].kind):
                answers = await self.s1.ask(state, requests)

            # For the LLM: the question to put, and the scores there are
            doubtful: list[tuple[int, Question, dict]] = []
            # What is settled goes first: it is recorded before the LLM is
            # asked
            for index in batch:
                answer, scores, narrowed = self._judge(
                    str(index), questions[index], answers
                )
                if answer is None:
                    doubtful.append((index, narrowed, scores))
                else:
                    yield index, Verdict(answer, S1, scores)

            # They were announced as asked already, before the request
            for index, question, scores in doubtful:
                reply = await self.llm.ask(term, context, question)
                yield index, Verdict(reply, LLM, scores)

        for index in unfit:
            asking(index)
            reply = await self.llm.ask(term, context, questions[index])
            yield index, Verdict(reply, LLM)

    def _batches(
        self,
        state: dict,
        term: str,
        questions: Sequence[Question],
        unfit: list[int],
    ) -> Iterator[tuple[list[int], dict[str, S1Question]]]:
        """\
The requests to make, each with the indices of the questions in it: as many as
fit, keeping together what one question takes. The indices of the questions that
System One can not be asked are added to `unfit`.
"""
        request_budget = REQUEST_TOKEN_LIMIT * TOKEN_MARGIN
        question_budget = QUESTION_TOKEN_LIMIT * TOKEN_MARGIN
        base = estimate_tokens(state)
        batch: list[int] = []
        requests: dict[str, S1Question] = {}
        size = base
        for index, question in enumerate(questions):
            if len(set(question.options)) > MAX_CHOICES:
                # HACK: a System One choice can not have this many options,
                # so the LLM gets the full list, at full price. We are not
                # happy about it and hope to fix it
                unfit.append(index)
                continue
            added = self._requests(str(index), term, question)
            sizes = [estimate_tokens({k: v}) for k, v in added.items()]
            if (
                base + max(sizes) > question_budget
                or base + sum(sizes) > request_budget
            ):
                # HACK: too long even alone, so likewise to the LLM in full
                unfit.append(index)
                continue
            if size + sum(sizes) > request_budget:
                yield batch, requests
                batch, requests, size = [], {}, base
            batch.append(index)
            requests |= added
            size += sum(sizes)
        if batch:
            yield batch, requests

    def _requests(
        self, name: str, term: str, question: Question
    ) -> dict[str, S1Question]:
        """The System One questions that one question takes."""
        subject, note = str(question.subject), question.note
        options = set(question.options)
        match question.kind:
            case "supertype":
                return {name: self.prompts.supertype(term, options)}
            case "attribute":
                return {
                    name: self.prompts.attribute_presence(term, subject, note)
                }
            case "value":
                return {
                    name: self.prompts.attribute_value(
                        term, subject, options, note, question.current
                    ),
                    f"{name}_fits": self.prompts.any_value_fits(
                        term, subject, options, note, question.current
                    ),
                }
            case "subsumption":
                return {name: self.prompts.subsumption(term, subject)}
            case _:
                raise ValueError(f"Unknown kind of question: {question.kind}")

    def _judge(
        self, name: str, question: Question, answers: dict[str, S1Answer]
    ) -> tuple[bool | SCTDescription | EscapeHatch | None, dict, Question]:
        """\
The answer if System One is sure of it, else None; its scores; and the question
to ask the LLM if it is not.
"""
        reject = self.parameters.noul_reject
        accept = self.parameters.noul_accept
        if question.kind in (ATTRIBUTE, SUBSUMPTION):
            yes = cast(NoulAnswer, answers[name])["noul"]
            answer = True if yes >= accept else None
            if answer is None and yes <= reject:
                answer = False
            return answer, {"noul": yes}, question

        probabilities = cast(ChoiceAnswer, answers[name])["probabilities"]
        options = sorted(set(question.options))
        ranked = {option: probabilities.get(option, 0) for option in options}
        # A description, as a prompter answers with one
        leader = SCTDescription(max(options, key=ranked.__getitem__))
        # Tolerance for the rounding of the difference
        floor = ranked[leader] - self.parameters.choice_band - 1e-9
        band = [option for option in options if ranked[option] >= floor]
        sure = (
            len(band) == 1
            and ranked[leader] >= self.parameters.choice_min_probability
        )
        scores: dict = {"probabilities": probabilities}
        if question.kind == SUPERTYPE:
            # One of them has to be chosen, so the LLM is offered all
            return (leader if sure else None), scores, question

        fits = cast(NoulAnswer, answers[f"{name}_fits"])["noul"]
        scores["fits"] = fits
        if fits <= reject:
            return NULL_ANSWER, scores, question
        if sure and fits >= accept:
            return leader, scores, question
        return None, scores, dataclasses.replace(question, options=band)

    def report_usage(self) -> None:
        self.llm.report_usage()
        self.s1.report_usage()

    async def check_connection(self) -> None:
        # What could not be checked is logged
        await self.s1.check_connection()

    def describe(self) -> dict:
        return {
            "endpoint": self.s1.endpoint,
            "model": self.s1.model,
            "prompts": self.prompts.templates,
            "state": self.prompts.state_template,
        }
