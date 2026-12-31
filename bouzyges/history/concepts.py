"""\
The concepts that were considered for a term and its attributes, as far as one
attempt at it has got.
"""

from __future__ import annotations

import dataclasses

from .records import Decision, Ref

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
REJECTED_CONCEPTS = (REJECTED_LLM, REJECTED_S1, PRUNED)

# States of a concept by who decided, if it accepted or not
_STATES = {
    "llm": (ACCEPTED_LLM, REJECTED_LLM),
    "s1": (ACCEPTED_S1, REJECTED_S1),
    "rule": (ACCEPTED_RULE, PRUNED),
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
class Concepts:
    """What the events of one attempt fold into."""

    names: dict[int, str]
    """Of the whole run, filled in as concepts are seen"""
    nodes: dict[int, Node] = dataclasses.field(default_factory=dict)
    attributes: dict[int, Attribute] = dataclasses.field(default_factory=dict)
    step: str = ""
    asking_attributes: set[int] = dataclasses.field(default_factory=set)
    """Attributes that a model has been asked about and has not answered"""

    def name(self, sctid: int) -> str:
        return self.names.get(sctid, str(sctid))

    def ref(self, concept: Ref) -> int:
        if concept.term is not None:
            self.names[concept.sctid] = concept.term
        return concept.sctid

    def _node(self, concept: Ref, parents) -> Node:
        sctid = self.ref(concept)
        node = self.nodes.get(sctid)
        if node is None:
            node = self.nodes[sctid] = Node(sctid)
        node.parents.update(parents)
        return node

    def candidates(self, concepts: list[tuple[Ref, list[int]]]) -> None:
        for concept, parents in concepts:
            node = self._node(concept, parents)
            node.state, node.reason = CANDIDATE, None
        self.step = f"Judging {len(concepts)} children"

    def asking(
        self,
        question: str,
        concept: Ref | None,
        attribute: Ref | None,
        parents: tuple[int, ...],
    ) -> None:
        if concept:
            node = self._node(concept, parents)
            node.state, node.reason = ASKING, None
            self.step = f"Asking about {self.name(node.sctid)}"
        elif attribute:
            sctid = self.ref(attribute)
            self.asking_attributes.add(sctid)
            what = "value of " if question == "value" else ""
            self.step = f"Asking about {what}{self.name(sctid)}"
        else:
            self.step = "Asking for the starting concept"

    def decide(self, decision: Decision) -> None:
        accepted = decision.accepted
        by = decision.by
        attribute = decision.attribute
        concept = decision.concept
        if concept:
            self.ref(concept)
        if attribute:
            self.asking_attributes.discard(attribute.sctid)

        match decision.question:
            case "supertype":
                if concept is None:
                    return
                node = self._node(concept, decision.parents)
                accepted_state, rejected_state = _STATES[by]
                node.state = accepted_state if accepted else rejected_state
                node.reason = decision.reason
                verb = "Accepted" if accepted else "Rejected"
                self.step = f"{verb} {self.name(node.sctid)}"
            case "attribute":
                sctid = self.ref(attribute)
                if accepted:
                    found = self.attributes.setdefault(sctid, Attribute(sctid))
                    found.by = by
                else:
                    self.attributes.pop(sctid, None)
                self.step = f"Attribute {self.name(sctid)}"
            case "value":
                sctid = self.ref(attribute)
                if accepted:
                    value = self.attributes.setdefault(sctid, Attribute(sctid))
                    value.value = concept.sctid
                    value.value_by = by
                elif by == "rule":
                    # The chosen value left the range: to be chosen again
                    if sctid in self.attributes:
                        self.attributes[sctid].value = None
                        self.attributes[sctid].value_by = None
                elif not decision.parents:
                    # No value of the range fits. Declining to refine a
                    # value, which has it as a parent, keeps that one
                    self.attributes.pop(sctid, None)
                self.step = f"Value of {self.name(sctid)}"

    def no_longer_asking(self) -> None:
        self.asking_attributes.clear()
        for node in self.nodes.values():
            if node.state == ASKING:
                node.state = CANDIDATE
