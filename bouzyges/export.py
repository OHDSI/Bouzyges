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
    events: Iterable[dict], format: OutFormat, parameters: IOParameters
) -> Export:
    names = _RecordedNames()
    rows: dict[str, dict] = {}
    ends: dict[str, dict] = {}
    for event in events:
        match event.get("event"):
            case "job":
                rows[event["job"]] = event
                ends.pop(event["job"], None)  # It is being run again
            case "done" | "failed":
                ends[event["job"]] = event

    results, failures = [], []
    for job, end in ends.items():
        row = rows[job]
        portrait = _Recorded(
            row["term"],
            {k: row[k] for k in ("vocab", "code") if row.get(k) is not None},
        )
        if end["event"] == "failed":
            failures.append(FailedTerm(portrait, end.get("error") or ""))
            continue
        for a in end.get("attributes", ()):
            portrait.attributes[a["attribute"]] = a["value"]
            for sctid, key in (
                (a["attribute"], "attribute_term"),
                (a["value"], "value_term"),
            ):
                if a.get(key):
                    names.names[sctid] = a[key]
        anchors = {a["id"]: a.get("term", "Unknown") for a in end["anchors"]}
        portrait.ancestor_anchors = list(anchors)
        portrait.scg = end.get("scg")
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


def statistics(events: Iterable[dict]) -> Statistics:
    """\
Requests are counted over all attempts, decisions over the latest of each term.
"""
    usage: dict[tuple, list[int]] = {}
    decisions: dict[str, list[dict]] = {}
    for event in events:
        match event.get("event"):
            case "usage":
                key = (event["model"], event["question"])
                totals = usage.setdefault(key, [0, 0, 0, 0])
                totals[1 if event["cached"] else 0] += 1
                totals[2] += event["input_tokens"]
                totals[3] += event["output_tokens"]
            case "job":
                decisions[event["job"]] = []
            case "decision":
                decisions.setdefault(event["job"], []).append(event)

    shares: dict[str, collections.Counter] = {}
    disagreements = cascaded = 0
    for event in (e for items in decisions.values() for e in items):
        shares.setdefault(event["question"], collections.Counter())[
            event["by"]
        ] += 1
        if event["by"] == "llm" and (scores := event.get("s1")):
            cascaded += 1
            disagreements += _disagrees(event, scores)

    return Statistics(
        [(*key, *totals) for key, totals in sorted(usage.items())],
        [
            (question, count["rule"], count["s1"], count["llm"])
            for question, count in sorted(shares.items())
        ],
        disagreements,
        cascaded,
    )


def _disagrees(decision: dict, scores: dict) -> bool:
    """Whether the LLM answered other than System One leaned to."""
    if probabilities := scores.get("probabilities"):
        leader = None
        if scores.get("fits", 1) >= 0.5:
            leader = max(sorted(probabilities), key=probabilities.__getitem__)
        picked = None
        if decision["accepted"]:
            picked = decision["concept"]["term"]
        return picked != leader
    return (scores["noul"] >= 0.5) != decision["accepted"]
