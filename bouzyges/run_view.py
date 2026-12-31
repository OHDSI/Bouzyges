"""\
What a run looks like, folded from the events of its history: how each term is
doing, the concepts that were considered for it and its attributes.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

# States of a term
WAITING = "waiting"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
STOPPED = "stopped"

# States of a concept in the hierarchy
CANDIDATE = "candidate"
ASKING = "asking"
ACCEPTED_LLM = "accepted by LLM"
ACCEPTED_RULE = "accepted by rule"
REJECTED_LLM = "rejected by LLM"
ACCEPTED_S1 = "accepted by System One"
REJECTED_S1 = "rejected by System One"
PRUNED = "pruned by rule"

ACCEPTED = (ACCEPTED_LLM, ACCEPTED_S1, ACCEPTED_RULE)
REJECTED = (REJECTED_LLM, REJECTED_S1, PRUNED)

# States of a concept by who decided, if it accepted or not
_STATES = {
    "llm": (ACCEPTED_LLM, REJECTED_LLM),
    "s1": (ACCEPTED_S1, REJECTED_S1),
    "rule": (ACCEPTED_RULE, PRUNED),
}
DECIDERS = {"llm": "LLM", "s1": "System One"}
"""Names of the models that decide"""

REASONS = {
    "only_entry_domain": "the only starting concept",
    "attribute_match": "attributes match its definition",
    "attribute_mismatch": "attributes contradict its definition",
    "descendant_of_rejected": "descendant of a rejected concept",
    "redundant_ancestor": "a more specific ancestor covers it",
}


@dataclasses.dataclass
class Node:
    """A concept that was considered as an ancestor of a term."""

    sctid: int
    parents: set[int] = dataclasses.field(default_factory=set)
    state: str = CANDIDATE
    reason: str | None = None


@dataclasses.dataclass
class Attribute:
    sctid: int
    value: int | None = None
    by: str | None = None
    """Which model found it present"""
    value_by: str | None = None
    """Which model chose the value"""


@dataclasses.dataclass
class Term:
    job: str
    term: str
    code: str | None = None
    status: str = WAITING
    step: str = ""
    nodes: dict[int, Node] = dataclasses.field(default_factory=dict)
    attributes: dict[int, Attribute] = dataclasses.field(default_factory=dict)
    anchors: list[int] = dataclasses.field(default_factory=list)
    scg: str | None = None
    error: str | None = None

    def count(self, states: Iterable[str]) -> int:
        return sum(node.state in states for node in self.nodes.values())


class RunView:
    """The terms of a run as far as its events tell."""

    def __init__(self) -> None:
        self.terms: dict[str, Term] = {}
        self.names: dict[int, str] = {}
        """Names of the concepts and attributes seen"""
        self.config: dict | None = None
        """Settings of the run, as last recorded"""

    def name(self, sctid: int) -> str:
        return self.names.get(sctid, str(sctid))

    def apply(self, events: Iterable[dict]) -> list[str]:
        """Take in events; return the jobs they are about, first seen first."""
        changed: dict[str, None] = {}
        for event in events:
            if event["event"] == "run":
                self.config = event.get("config", self.config)
            elif job := event.get("job"):
                self._apply(job, event)
                changed[job] = None
        return list(changed)

    def _apply(self, job: str, event: dict) -> None:
        if event["event"] == "job":
            # Also a term that a resumed run starts over
            self.terms[job] = Term(job, event["term"], event.get("code"))
            return
        term = self.terms.get(job)
        if term is None:
            term = self.terms[job] = Term(job, job)

        match event["event"]:
            case "candidates":
                term.status = RUNNING
                for concept in event["concepts"]:
                    node = self._node(term, concept, concept["parents"])
                    node.state, node.reason = CANDIDATE, None
                term.step = f"Judging {len(event['concepts'])} children"
            case "asking":
                term.status = RUNNING
                self._asking(term, event)
            case "decision":
                term.status = RUNNING
                self._decision(term, event)
            case "done":
                self._done(term, event)
            case "failed":
                term.status, term.step = FAILED, ""
                term.error = event.get("error")
                self._no_longer_asking(term)
            case "stopped":
                term.status, term.step = STOPPED, ""
                self._no_longer_asking(term)

    def _ref(self, concept: dict) -> int:
        sctid = concept["id"]
        if "term" in concept:
            self.names[sctid] = concept["term"]
        return sctid

    def _node(
        self, term: Term, concept: dict, parents: Iterable[int] = ()
    ) -> Node:
        sctid = self._ref(concept)
        node = term.nodes.get(sctid)
        if node is None:
            node = term.nodes[sctid] = Node(sctid)
        node.parents.update(parents)
        return node

    def _asking(self, term: Term, event: dict) -> None:
        if concept := event.get("concept"):
            node = self._node(term, concept, event.get("parents", ()))
            node.state, node.reason = ASKING, None
            term.step = f"Asking about {self.name(node.sctid)}"
        elif attribute := event.get("attribute"):
            sctid = self._ref(attribute)
            what = "value of " if event["question"] == "value" else ""
            term.step = f"Asking about {what}{self.name(sctid)}"
        else:
            term.step = "Asking for the starting concept"

    def _decision(self, term: Term, event: dict) -> None:
        accepted = event["accepted"]
        by = event["by"]
        attribute = event.get("attribute")
        concept = event.get("concept")
        if concept:
            self._ref(concept)

        match event["question"]:
            case "supertype":
                if concept is None:
                    return
                node = self._node(term, concept, event.get("parents", ()))
                accepted_state, rejected_state = _STATES[by]
                node.state = accepted_state if accepted else rejected_state
                node.reason = event.get("reason")
                verb = "Accepted" if accepted else "Rejected"
                term.step = f"{verb} {self.name(node.sctid)}"
            case "attribute":
                sctid = self._ref(attribute)
                if accepted:
                    found = term.attributes.setdefault(sctid, Attribute(sctid))
                    found.by = by
                else:
                    term.attributes.pop(sctid, None)
                term.step = f"Attribute {self.name(sctid)}"
            case "value":
                sctid = self._ref(attribute)
                if accepted:
                    value = term.attributes.setdefault(sctid, Attribute(sctid))
                    value.value = concept["id"]
                    value.value_by = by
                elif by == "rule":
                    # The chosen value left the range: to be chosen again
                    if sctid in term.attributes:
                        term.attributes[sctid].value = None
                        term.attributes[sctid].value_by = None
                elif not event.get("parents"):
                    # No value of the range fits. Declining to refine a
                    # value, which has it as a parent, keeps that one
                    term.attributes.pop(sctid, None)
                term.step = f"Value of {self.name(sctid)}"

    def _done(self, term: Term, event: dict) -> None:
        term.status, term.step = DONE, ""
        term.scg = event.get("scg")
        # A resumed history has no more than this of an unknown term
        term.anchors = [self._ref(a) for a in event.get("anchors", ())]
        known = term.attributes
        term.attributes = {}
        for a in event.get("attributes", ()):
            sctid, value = a["attribute"], a["value"]
            for concept, key in (
                (sctid, "attribute_term"),
                (value, "value_term"),
            ):
                if a.get(key):
                    self.names[concept] = a[key]
            attribute = Attribute(sctid, value)
            if before := known.get(sctid):
                attribute.by = before.by
                if before.value == value:
                    attribute.value_by = before.value_by
            term.attributes[sctid] = attribute

    def _no_longer_asking(self, term: Term) -> None:
        for node in term.nodes.values():
            if node.state == ASKING:
                node.state = CANDIDATE
