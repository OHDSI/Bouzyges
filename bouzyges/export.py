"""\
The results of a run made from its history: the files that the run would have
written in a given format, and figures about how its questions were answered.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import tempfile
from collections.abc import Iterable

from bouzyges.file_io import FileWriter
from bouzyges.history import Decision, RunHistory
from bouzyges.models import FailedTerm, WrappedResult
from bouzyges.parameters import IOParameters
from bouzyges.utils.types import OutFormat


@dataclasses.dataclass
class _Recorded:
    """As much of a portrait as the writer reads."""

    source_term: str
    metadata: dict
    attributes: dict = dataclasses.field(default_factory=dict)
    ancestor_anchors: list = dataclasses.field(default_factory=list)
    scg: str | None = None

    def to_scg(self) -> str | None:
        return self.scg


class _RecordedNames:
    """Stands in for the SNOMED server, with the names in the history."""

    def __init__(self) -> None:
        self.names: dict[int, str] = {}

    async def get_concepts(self, sctids: Iterable[int]) -> dict:
        return {
            sctid: collections.namedtuple("Named", "pt")(
                self.names.get(sctid, str(sctid))
            )
            for sctid in sctids
        }


@dataclasses.dataclass
class Export:
    main: str | None
    """Text of the output file, None if there is nothing to put in it"""
    failures: str | None
    """Text of the table of failed terms, which the CSV formats keep apart"""


async def export(
    history: RunHistory, format: OutFormat, parameters: IOParameters
) -> Export:
    names = _RecordedNames()
    results, failures = [], []
    # In the order that the terms got their outcomes
    for term in sorted(
        (term for term in history.terms.values() if term.outcome),
        key=lambda term: term.outcome.order,
    ):
        outcome = term.outcome
        portrait = _Recorded(
            term.term,
            {
                k: v
                for k, v in (("vocab", term.vocab), ("code", term.code))
                if v is not None
            },
        )
        if term.failed:
            failures.append(FailedTerm(portrait, outcome.error or ""))
            continue
        for value in outcome.values:
            portrait.attributes[value.attribute] = value.value
            for sctid, name in (
                (value.attribute, value.attribute_term),
                (value.value, value.value_term),
            ):
                if name:
                    names.names[sctid] = name
        anchors = {
            anchor.sctid: anchor.term or "Unknown" for anchor in outcome.anchors
        }
        portrait.ancestor_anchors = list(anchors)
        portrait.scg = outcome.scg
        results.append(WrappedResult(portrait, anchors))

    # Through the writer itself, so that this is what it would write
    with tempfile.TemporaryDirectory() as directory:
        writer = FileWriter(
            os.path.join(directory, "export"),
            write_parameters=parameters,
            append=True,
            format=format,
        )
        if results or format == "JSON":
            await writer.write_chosen(results, names)
        if failures:
            writer.write_failures(failures)

        def text(path: str) -> str | None:
            if not os.path.exists(path):
                return None
            with open(path, encoding="utf-8", newline="") as f:
                return f.read()

        return Export(
            text(writer.path),
            None if format == "JSON" else text(writer.failures_path),
        )


@dataclasses.dataclass
class Statistics:
    usage: list[tuple]
    """Model, question, requests, cached, input and output tokens"""
    shares: list[tuple]
    """Question, then how many the rules, System One and the LLM decided"""
    disagreements: int
    cascaded: int
    """Questions that the LLM answered after System One"""


def statistics(history: RunHistory) -> Statistics:
    """\
Requests are counted over all attempts, decisions only over those that got a
term its result.
"""
    shares: dict[str, collections.Counter] = {}
    disagreements = cascaded = 0
    for term in history.terms.values():
        for decision in term.counted_decisions:
            shares.setdefault(decision.question, collections.Counter())[
                decision.by
            ] += 1
            if decision.by == "llm" and (scores := decision.s1):
                cascaded += 1
                disagreements += _disagrees(decision, scores)

    return Statistics(
        [(*key, *totals) for key, totals in sorted(history.usage.items())],
        [
            (question, count["rule"], count["s1"], count["llm"])
            for question, count in sorted(shares.items())
        ],
        disagreements,
        cascaded,
    )


def _disagrees(decision: Decision, scores: dict) -> bool:
    """Whether the LLM answered other than System One leaned to."""
    if probabilities := scores.get("probabilities"):
        leader = None
        if scores.get("fits", 1) >= 0.5:
            leader = max(sorted(probabilities), key=probabilities.__getitem__)
        picked = None
        if decision.accepted:
            picked = decision.concept.term
        return picked != leader
    return (scores["noul"] >= 0.5) != decision.accepted
