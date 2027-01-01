from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from frozendict import frozendict

from bouzyges.utils.constants.sctid import IS_A, ROOT_CONCEPT
from bouzyges.utils.types import (
    SCTID,
    ECLExpression,
    JsonPrimitive,
    SCGExpression,
    SCTDescription,
    Url,
)


## SNOMED CT modelling dataclasses
@dataclass(frozen=True, slots=True)
class AttributeRelationship:
    """Represents a SNOMED CT attribute-value pair relationship."""

    attribute: SCTID
    value: SCTID


@dataclass(frozen=True, slots=True)
class AttributeGroup:
    """Represents a SNOMED CT attribute group."""

    relationships: frozenset[AttributeRelationship]


@dataclass(frozen=True, slots=True)
class Concept:
    """Represents a SNOMED CT concept."""

    sctid: SCTID
    pt: SCTDescription
    fsn: SCTDescription
    groups: frozenset[AttributeGroup]
    ungrouped: frozenset[AttributeRelationship]
    defined: bool
    # Inferred direct 'Is a' parents
    parents: frozenset[SCTID] = frozenset()
    active: bool = True

    @classmethod
    def from_rela_json(cls, relationship_data: list[dict]):
        # Get concept proper info
        # Everyone is expected to have at least an 'Is a' relationship
        # Except root, but encountering it is an error
        if len(relationship_data) == 0:
            raise ValueError("No relationships found; could it be a root?")

        specimen = relationship_data[0]["source"]
        sctid = SCTID(specimen["conceptId"])
        pt = SCTDescription(specimen["pt"]["term"])
        fsn = SCTDescription(specimen["fsn"]["term"])
        defined = specimen["definitionStatus"] == "FULLY_DEFINED"

        # Get relationships
        groups: dict[int, set[AttributeRelationship]] = {}
        ungrouped: set[AttributeRelationship] = set()
        parents: set[SCTID] = set()
        for relationship in relationship_data:
            attribute = SCTID(relationship["type"]["conceptId"])
            # Collect 'Is a' relationships separately
            if attribute == IS_A:
                parents.add(SCTID(relationship["target"]["conceptId"]))
                continue
            value = SCTID(relationship["target"]["conceptId"])
            group = relationship["groupId"]
            rel = AttributeRelationship(attribute, value)
            if group == 0:
                ungrouped.add(rel)
            else:
                groups.setdefault(group, set()).add(rel)

        return cls(
            sctid=sctid,
            pt=pt,
            fsn=fsn,
            groups=frozenset(
                AttributeGroup(frozenset(relationships))
                for relationships in groups.values()
            ),
            ungrouped=frozenset(ungrouped),
            defined=defined,
            parents=frozenset(parents),
        )

    @classmethod
    def from_json(cls, json_data: dict):
        groups: dict[int, set[AttributeRelationship]] = {}
        ungrouped: set[AttributeRelationship] = set()
        parents: set[SCTID] = set()
        for relationship in json_data["relationships"]:
            if not relationship["active"]:
                continue

            attribute = SCTID(relationship["type"]["conceptId"])
            # Collect 'Is a' relationships separately
            if attribute == IS_A:
                if (
                    relationship.get("characteristicType")
                    or "INFERRED_RELATIONSHIP"
                ) == "INFERRED_RELATIONSHIP":
                    parents.add(SCTID(relationship["target"]["conceptId"]))
                continue
            value = SCTID(relationship["target"]["conceptId"])
            rel = AttributeRelationship(attribute, value)
            if (group := relationship["groupId"]) == 0:
                ungrouped.add(rel)
            else:
                groups.setdefault(group, set()).add(rel)

        match json_data["definitionStatus"]:
            case "FULLY_DEFINED":
                defined = True
            case "PRIMITIVE":
                defined = False
            case _:
                raise (ValueError("Unknown definition status"))

        return cls(
            sctid=SCTID(json_data["conceptId"]),
            pt=SCTDescription(json_data["pt"]["term"]),
            fsn=SCTDescription(json_data["fsn"]["term"]),
            groups=frozenset(
                AttributeGroup(frozenset(relationships))
                for relationships in groups.values()
            ),
            ungrouped=frozenset(ungrouped),
            defined=defined,
            parents=frozenset(parents),
            active=json_data.get("active", True),
        )


@dataclass(frozen=True, slots=True)
class MRCMDomainRefsetEntry:
    """\
Represents an entry in the MRCM domain reference set.

Used mainly to obtain an entry ancestor anchor for a semantic portrait. Contains
more useful information for domain modelling, but it is not yet well explored.
"""

    # Concept properties
    sctid: SCTID
    term: SCTDescription

    # Additional fields
    domain_constraint: ECLExpression
    guide_link: Url  # For eventual RAG connection
    # Currently uses unparseable extension of ECL grammar,
    # but one day we will use it
    domain_template: ECLExpression
    parent_domain: ECLExpression | None = None
    proximal_primitive_refinement: ECLExpression | None = None

    @classmethod
    def from_json(cls, json_data: dict):
        af = json_data["additionalFields"]
        dom = af.get("parentDomain")
        prf = af.get("proximalPrimitiveRefinement")

        return cls(
            sctid=SCTID(json_data["referencedComponent"]["conceptId"]),
            term=SCTDescription(json_data["referencedComponent"]["pt"]["term"]),
            domain_template=ECLExpression(
                # Use precoordination: stricter
                af["domainTemplateForPrecoordination"]
            ),
            domain_constraint=ECLExpression(af["domainConstraint"]),
            guide_link=Url(af["guideURL"]),
            parent_domain=ECLExpression(dom) if dom else None,
            proximal_primitive_refinement=ECLExpression(prf) if prf else None,
        )


# Solving for presence vs. absence of attributes is way, way easier than solving
# quantitative problems. For now, Cardinality will likely be ignored.
@dataclass(frozen=True, slots=True)
class Cardinality:
    """\
Represents a cardinality of an attribute in a group or a definition.
"""

    min: int
    max: None | int


@dataclass(frozen=True, slots=True)
class AttributeDomain:
    """\
Represents a domain of applications of an attribute.
"""

    sctid: SCTID
    pt: SCTDescription
    domain_id: SCTID
    grouped: bool
    cardinality: Cardinality
    in_group_cardinality: Cardinality


@dataclass(frozen=True, slots=True)
class AttributeRange:
    """\
Represents a range of values of an attribute.
"""

    sctid: SCTID
    pt: SCTDescription
    range_constraint: ECLExpression
    attribute_rule: ECLExpression
    contentType: str


@dataclass(frozen=True, slots=True)
class AttributeConstraints:
    """\
Represents information about an attribute obtained from a known set of parent
concepts.
"""

    sctid: SCTID
    pt: SCTDescription
    attribute_domain: frozenset[AttributeDomain]
    # May actually not be required
    # because /mrcm/{branch}/attribute-values/ exists
    attribute_range: frozenset[AttributeRange]

    @classmethod
    def from_json(cls, json_data: dict):
        return cls(
            sctid=SCTID(json_data["conceptId"]),
            pt=SCTDescription(json_data["pt"]["term"]),
            attribute_domain=frozenset(
                AttributeDomain(
                    sctid=SCTID(json_data["conceptId"]),
                    pt=SCTDescription(json_data["pt"]["term"]),
                    domain_id=SCTID(ad["domainId"]),
                    grouped=ad["grouped"],
                    cardinality=Cardinality(
                        ad["attributeCardinality"]["min"],
                        ad["attributeCardinality"].get("max"),
                    ),
                    in_group_cardinality=Cardinality(
                        ad["attributeInGroupCardinality"]["min"],
                        ad["attributeInGroupCardinality"].get("max"),
                    ),
                )
                for ad in json_data["attributeDomain"]
            ),
            attribute_range=frozenset(
                AttributeRange(
                    sctid=SCTID(json_data["conceptId"]),
                    pt=SCTDescription(json_data["pt"]["term"]),
                    range_constraint=ECLExpression(ar["rangeConstraint"]),
                    attribute_rule=ECLExpression(ar["attributeRule"]),
                    contentType=ar["contentType"],
                )
                for ar in json_data["attributeRange"]
            ),
        )


## Mutable portrait
@dataclass
class SemanticPortrait:
    """\
Represents an interactively built semantic portrait of a source concept."""

    def __init__(
        self,
        term: str,
        context: Iterable[str] | None = None,
        metadata: frozendict[str, JsonPrimitive] = frozendict(),
    ) -> None:
        self.source_term: str = term
        self.context: Sequence[str] | None = (
            tuple(context) if context is not None else None
        )
        self.ancestor_anchors: set[SCTID] = set()
        # Name of the entry domain the walk started from, without its tag
        self.domain: str | None = None

        self.unchecked_attributes: set[SCTID] = set()
        self.attributes: dict[SCTID, SCTID] = {}
        self.rejected_attributes: set[SCTID] = set()
        # Attributes the LLM was already asked about, whatever the answer
        self.asked_attributes: set[SCTID] = set()
        self.rejected_supertypes: set[SCTID] = set()

        self.relevant_constraints: dict[SCTID, AttributeConstraints] = {}

        self.metadata: frozendict[str, JsonPrimitive] = metadata

    @property
    def job_id(self) -> str:
        """\
Identifies the input row by its vocabulary, code, term and context: equal rows
are one job.
"""
        row = [
            self.metadata.get("vocab"),
            self.metadata.get("code"),
            self.source_term,
            list(self.context or ()),
        ]
        return hashlib.sha256(json.dumps(row).encode()).hexdigest()[:16]

    def to_scg(self: SemanticPortrait) -> SCGExpression:
        """\
Convert a SemanticPortrait to a SNOMED CT Post-Coordinated Expression
"""
        return scg_expression(self.ancestor_anchors, self.attributes)


def scg_expression(
    anchors: Iterable[int], attributes: Mapping[int, int]
) -> SCGExpression:
    """The Post-Coordinated Expression of these anchors and attributes."""
    # Always Subtype
    prefix = "<<<"
    focus_concepts = "+".join(str(a) for a in sorted(anchors))
    pairs = ",".join(f"{a}={v}" for a, v in attributes.items())
    return SCGExpression(
        prefix
        + (focus_concepts or str(ROOT_CONCEPT))
        + ":" * bool(pairs)
        + pairs
    )


class WrappedResult:
    """\
Represents a completed semantic portrait with additional metadata.
"""

    def __init__(
        self,
        portrait: SemanticPortrait,
        name_map: Mapping[SCTID, SCTDescription],
        attribute_names: Mapping[SCTID, SCTDescription] | None = None,
    ) -> None:
        self.portrait: SemanticPortrait = portrait
        self.name_map: Mapping[SCTID, SCTDescription] = name_map
        # Of the attributes and their values, for the history
        self.attribute_names = attribute_names or {}


class FailedTerm:
    """\
A source term that no result could be obtained for, and why.
"""

    def __init__(self, portrait: SemanticPortrait, error: str) -> None:
        self.portrait: SemanticPortrait = portrait
        self.error: str = error
