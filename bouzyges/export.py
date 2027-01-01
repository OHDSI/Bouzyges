"""\
The results of a run made from its history: its output files in a given format,
and figures about how its questions were answered.
"""

from __future__ import annotations

import collections
import dataclasses

from bouzyges.file_io import Finished, Rendered, remove_stale, render, save
from bouzyges.history import Decision, RunHistory
from bouzyges.parameters import IOParameters
from bouzyges.utils.types import OutFormat


def export(
    history: RunHistory, format: OutFormat, parameters: IOParameters
) -> Rendered:
    """The text of the output files for the outcomes recorded in `history`."""
    terms = [
        Finished(
            term.term,
            term.vocab,
            term.code,
            term.outcome.anchors,
            term.outcome.values,
            (term.outcome.error or "") if term.failed else None,
        )
        for term in history.terms.values()
        if term.outcome
    ]
    started = history.header and history.header.started
    # The date is the start of the time stamp
    return render(terms, format, parameters, (started or "")[:10])


def write_output(
    history: RunHistory,
    path: str,
    format: OutFormat,
    parameters: IOParameters,
) -> None:
    """\
Write the output file of a run at `path`, with the table of failed terms that
goes with it, in place of what an earlier completion has left there.
"""
    rendered = export(history, format, parameters)
    save(rendered, path)
    remove_stale(rendered, path, table=format != "JSON")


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
Requests are counted over all attempts, decisions over one attempt of every
term.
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
