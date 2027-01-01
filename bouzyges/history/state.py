"""\
Reading the history: the state of every term of a run, folded from its lines.

A run can make several attempts at a term, one for every time it is resumed.
The last attempt that was done or has failed gives the term its outcome, and a
later one that is stopped, cut short or still running does not take it away.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import os
from collections.abc import Iterable

from bouzyges.utils.exceptions import OutputError

from .concepts import Attribute, Concepts, Node
from .lines import REJECTED, read_lines, read_new_lines
from .records import Decision, Ref, Value
from .writer import History

# States of an attempt, the first two of which have not ended
WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
STOPPED = "stopped"


@dataclasses.dataclass(frozen=True)
class Header:
    """What a run has recorded about itself when it began."""

    format: int | None
    """Schema version"""
    config: dict | None
    input_file: str | None
    snomed_release: str | None
    started: str | None = None
    """When the run was first started, as a time stamp"""


@dataclasses.dataclass
class Attempt:
    """One go at a term, as far as it got."""

    concepts: Concepts
    status: str = WAITING
    decisions: list[Decision] = dataclasses.field(default_factory=list)
    anchors: list[Ref] = dataclasses.field(default_factory=list)
    """Of the result"""
    values: list[Value] = dataclasses.field(default_factory=list)
    """Attributes of the result"""
    error: str | None = None

    @property
    def step(self) -> str:
        return self.concepts.step

    @property
    def nodes(self) -> dict[int, Node]:
        return self.concepts.nodes

    @property
    def attributes(self) -> dict[int, Attribute]:
        return self.concepts.attributes

    def count(self, states: Iterable[str]) -> int:
        """Of the concepts in one of these states."""
        return sum(node.state in states for node in self.nodes.values())


@dataclasses.dataclass
class TermState:
    """A term of a run."""

    job: str
    term: str
    vocab: str | None = None
    code: str | None = None
    latest: Attempt = dataclasses.field(
        default_factory=lambda: Attempt(Concepts({}))
    )
    outcome: Attempt | None = None
    """The last attempt that was done or has failed"""
    _answered: list[Decision] = dataclasses.field(default_factory=list)

    def shown(self, running: bool) -> Attempt:
        """\
The attempt that says how the term is doing, given whether the run is at work.
An attempt that is stopped, or that no one is working on, does not hide the
outcome of an earlier one.
"""
        if self.outcome and (not running or self.latest.status == STOPPED):
            return self.outcome
        return self.latest

    @property
    def done(self) -> bool:
        return self.outcome is not None and self.outcome.status == DONE

    @property
    def failed(self) -> bool:
        return self.outcome is not None and self.outcome.status == FAILED

    @property
    def rejected(self) -> bool:
        return self.failed and self.outcome.error == REJECTED

    @property
    def counted_decisions(self) -> list[Decision]:
        """\
The decisions that figures about a run are made of: those of one attempt, so
that a re-run is not counted twice. It is the one that gave the term its
outcome, or the latest if none has.
"""
        return (self.outcome or self.latest).decisions

    def answers(self, models: Iterable[str]) -> Answers:
        """What these models have answered in all attempts, to replay."""
        return Answers(d for d in self._answered if d.by in models)


class RunHistory:
    """The terms of a run as far as its history tells."""

    def __init__(self) -> None:
        self.terms: dict[str, TermState] = {}
        """By job, in the order first seen"""
        self.names: dict[int, str] = {}
        """Names of the concepts and attributes seen"""
        self.header: Header | None = None
        """As first recorded"""
        self.config: dict | None = None
        """Settings of the run, as last recorded"""
        self.usage: dict[tuple[str, str], list[int]] = {}
        """\
By model and question, over all attempts: requests, answers from the cache,
input and output tokens.
"""
        self.path: str | None = None
        self._offset = 0

    @classmethod
    def load(cls, path: str) -> RunHistory:
        """Read a whole history."""
        history = cls()
        history.path = path
        history._take(read_lines(path))
        return history

    def follow(self, path: str) -> None:
        """Take what `update` reads from this history, being written."""
        self.path = path
        self._offset = 0

    def update(self) -> list[str]:
        """\
Take in what the followed history has gained; return the jobs that this is
about, first seen first.
"""
        if self.path is None:
            return []
        events, self._offset = read_new_lines(self.path, self._offset)
        return self._take(events)

    def name(self, sctid: int) -> str:
        return self.names.get(sctid, str(sctid))

    def completed(self, jobs: Iterable[str] = ()) -> bool:
        """\
Whether no predicate is pending: every one seen, and every one of `jobs`, which
the input has, has an outcome.
"""
        return (
            bool(self.terms)
            and all(term.outcome for term in self.terms.values())
            and all(job in self.terms for job in jobs)
        )

    def _take(self, events: Iterable[dict]) -> list[str]:
        changed: dict[str, None] = {}
        for event in events:
            match event.get("event"):
                case "run":
                    self.config = event.get("config", self.config)
                    self.header = self.header or Header(
                        event.get("format"),
                        event.get("config"),
                        event.get("input_file"),
                        event.get("snomed_release"),
                        event.get("time"),
                    )
                case "usage":
                    totals = self.usage.setdefault(
                        (event["model"], event["question"]), [0, 0, 0, 0]
                    )
                    totals[1 if event["cached"] else 0] += 1
                    totals[2] += event["input_tokens"]
                    totals[3] += event["output_tokens"]
                case kind if job := event.get("job"):
                    self._apply(job, kind, event)
                    changed[job] = None
        return list(changed)

    def _apply(self, job: str, kind: str, event: dict) -> None:
        term = self.terms.get(job)
        if kind == "job":
            # Also a term that a resumed run starts over
            if term is None:
                term = self.terms[job] = TermState(job, event["term"])
            term.term = event["term"]
            term.vocab, term.code = event.get("vocab"), event.get("code")
            term.latest = Attempt(Concepts(self.names))
            return
        if term is None:
            term = self.terms[job] = TermState(
                job, job, latest=Attempt(Concepts(self.names))
            )
        attempt = term.latest
        concepts = attempt.concepts

        match kind:
            case "candidates":
                attempt.status = RUNNING
                concepts.candidates(
                    [(_ref(c), c["parents"]) for c in event["concepts"]]
                )
            case "asking":
                attempt.status = RUNNING
                concepts.asking(
                    event.get("question"),
                    _ref(event.get("concept")),
                    _ref(event.get("attribute")),
                    tuple(event.get("parents", ())),
                )
            case "decision":
                attempt.status = RUNNING
                decision = _decision(event)
                concepts.decide(decision)
                attempt.decisions.append(decision)
                # Replayed answers repeat what is above
                if decision.by != "rule" and not decision.replayed:
                    term._answered.append(decision)
            case "done":
                self._done(attempt, event)
                self._end(term, DONE)
            case "failed":
                attempt.error = event.get("error")
                concepts.no_longer_asking()
                self._end(term, FAILED)
            case "stopped":
                attempt.status, concepts.step = STOPPED, ""
                concepts.no_longer_asking()

    def _end(self, term: TermState, status: str) -> None:
        attempt = term.latest
        attempt.status, attempt.concepts.step = status, ""
        term.outcome = attempt

    def _done(self, attempt: Attempt, event: dict) -> None:
        concepts = attempt.concepts
        concepts.asking_attributes.clear()
        # A resumed history has no more than this of an unknown term
        attempt.anchors = [_ref(a) for a in event.get("anchors", ())]
        for anchor in attempt.anchors:
            concepts.ref(anchor)
        attempt.values = [
            Value(
                a["attribute"],
                a["value"],
                a.get("attribute_term"),
                a.get("value_term"),
            )
            for a in event.get("attributes", ())
        ]
        known = concepts.attributes
        concepts.attributes = {}
        for sctid, value, attribute_term, value_term in attempt.values:
            for concept, name in (
                (sctid, attribute_term),
                (value, value_term),
            ):
                if name:
                    self.names[concept] = name
            attribute = Attribute(sctid, value)
            if before := known.get(sctid):
                attribute.by = before.by
                if before.value == value:
                    attribute.value_by = before.value_by
            concepts.attributes[sctid] = attribute


def _ref(concept: dict | None) -> Ref | None:
    return Ref(concept["id"], concept.get("term")) if concept else None


def _decision(event: dict) -> Decision:
    return Decision(
        by=event["by"],
        question=event["question"],
        accepted=event["accepted"],
        concept=_ref(event.get("concept")),
        attribute=_ref(event.get("attribute")),
        parents=tuple(event.get("parents", ())),
        options=tuple(event.get("options", ())),
        reason=event.get("reason"),
        s1=event.get("s1"),
        replayed=event.get("replayed", False),
    )


def _question_key(
    question: str,
    attribute: int | None,
    concept: int | None,
    parents: Iterable[int],
    options: Iterable[int],
) -> tuple:
    return (
        question,
        attribute,
        concept,
        tuple(sorted(parents)),
        tuple(sorted(options)),
    )


class Answers:
    """\
The decisions of the models recorded about one job, to take in place of asking
again. Questions are told apart by what was asked, not by their order; one asked
more than once gets its answers in turn.
"""

    def __init__(self, decisions: Iterable[Decision] = ()) -> None:
        self._answers: dict[tuple, collections.deque[Decision]] = {}
        for decision in decisions:
            question, parents = decision.question, decision.parents
            concept = None
            # Only here is the concept what was asked about, not the answer
            if question == "supertype" and parents:
                concept = decision.concept.sctid
            key = _question_key(
                question,
                decision.attribute and decision.attribute.sctid,
                concept,
                parents,
                decision.options,
            )
            self._answers.setdefault(key, collections.deque()).append(decision)

    def take(
        self,
        question: str,
        *,
        attribute: int | None = None,
        concept: int | None = None,
        parents: Iterable[int] = (),
        options: Iterable[int] = (),
    ) -> Decision | None:
        """The recorded decision about this question, None if there is none."""
        key = _question_key(question, attribute, concept, parents, options)
        queue = self._answers.get(key)
        return queue.popleft() if queue else None


def reject_terms(path: str, jobs: set[str]) -> None:
    """\
Scrap what is recorded about the jobs that are done, but for the input row, and
record them as failed because they were rejected.
"""
    try:
        done = dict.fromkeys(
            job
            for job, term in RunHistory.load(path).terms.items()
            if job in jobs and term.done
        )
        kept, seen = [], set()
        for event in read_lines(path):
            job = event.get("job")
            if job not in done:
                kept.append(event)
            elif event["event"] == "job" and job not in seen:
                seen.add(job)
                kept.append(event)
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            for event in kept:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        rejected = History(f"{path}.tmp")
        for job in done:
            rejected.for_job(job).failed(REJECTED)
        os.replace(f"{path}.tmp", path)
    except OSError as e:
        raise OutputError(f"Could not write the run history: {e}") from e
