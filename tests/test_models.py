import dataclasses
import unittest

from frozendict import frozendict

from bouzyges.models import (
    AttributeConstraints,
    AttributeRelationship,
    Cardinality,
    Concept,
    MRCMDomainRefsetEntry,
    SemanticPortrait,
    WrappedResult,
)
from bouzyges.utils.constants.sctid import ROOT_CONCEPT
from bouzyges.utils.types import SCTID

IS_A = 116680003


def rela(source_id, type_id, target, group=0, status="PRIMITIVE"):
    return {
        "source": {
            "conceptId": str(source_id),
            "pt": {"term": f"pt {source_id}"},
            "fsn": {"term": f"fsn {source_id}"},
            "definitionStatus": status,
        },
        "type": {"conceptId": str(type_id)},
        "target": {"conceptId": str(target)},
        "groupId": group,
    }


def full_json(relationships, status="FULLY_DEFINED"):
    return {
        "conceptId": "7",
        "pt": {"term": "Seven"},
        "fsn": {"term": "Seven (finding)"},
        "definitionStatus": status,
        "relationships": relationships,
    }


def json_rel(type_id, target, group=0, active=True, characteristic=None):
    out = {
        "active": active,
        "type": {"conceptId": str(type_id)},
        "target": {"conceptId": str(target)},
        "groupId": group,
    }
    if characteristic is not None:
        out["characteristicType"] = characteristic
    return out


class TestConceptFromRelaJson(unittest.TestCase):
    def test_parents_attributes_and_groups(self):
        concept = Concept.from_rela_json(
            [
                rela(7, IS_A, 1),
                rela(7, IS_A, 2),
                rela(7, 100, 200, group=0),
                rela(7, 101, 201, group=1),
                rela(7, 102, 202, group=1),
                rela(7, 101, 203, group=2),
            ]
        )
        self.assertEqual(concept.sctid, 7)
        self.assertEqual((concept.pt, concept.fsn), ("pt 7", "fsn 7"))
        self.assertFalse(concept.defined)
        self.assertEqual(concept.parents, {1, 2})
        self.assertEqual(concept.ungrouped, {AttributeRelationship(100, 200)})
        self.assertCountEqual(
            [g.relationships for g in concept.groups],
            [
                {
                    AttributeRelationship(101, 201),
                    AttributeRelationship(102, 202),
                },
                {AttributeRelationship(101, 203)},
            ],
        )

    def test_definition_status(self):
        concept = Concept.from_rela_json(
            [rela(7, IS_A, 1, status="FULLY_DEFINED")]
        )
        self.assertTrue(concept.defined)

    def test_no_relationships_is_refused(self):
        with self.assertRaises(ValueError):
            Concept.from_rela_json([])


class TestConceptFromJson(unittest.TestCase):
    def test_only_active_inferred_parents(self):
        concept = Concept.from_json(
            full_json(
                [
                    json_rel(IS_A, 1, characteristic="INFERRED_RELATIONSHIP"),
                    json_rel(IS_A, 2, characteristic="STATED_RELATIONSHIP"),
                    json_rel(
                        IS_A,
                        3,
                        active=False,
                        characteristic="INFERRED_RELATIONSHIP",
                    ),
                    # Characteristic type absent counts as inferred
                    json_rel(IS_A, 4),
                ]
            )
        )
        self.assertEqual(concept.parents, {1, 4})

    def test_inactive_attributes_are_skipped(self):
        concept = Concept.from_json(
            full_json([json_rel(100, 200), json_rel(101, 201, active=False)])
        )
        self.assertEqual(concept.ungrouped, {AttributeRelationship(100, 200)})
        self.assertEqual(concept.groups, frozenset())

    def test_grouping(self):
        concept = Concept.from_json(
            full_json(
                [
                    json_rel(100, 200, 1),
                    json_rel(101, 201, 1),
                    json_rel(100, 200, 2),
                ]
            )
        )
        self.assertEqual(len(concept.groups), 2)

    def test_definition_status_mapping(self):
        self.assertTrue(
            Concept.from_json(full_json([], "FULLY_DEFINED")).defined
        )
        self.assertFalse(Concept.from_json(full_json([], "PRIMITIVE")).defined)
        with self.assertRaises(ValueError):
            Concept.from_json(full_json([], "INFERRED"))

    def test_identity_fields_and_immutability(self):
        concept = Concept.from_json(full_json([]))
        self.assertEqual(
            (concept.sctid, concept.pt, concept.fsn),
            (7, "Seven", "Seven (finding)"),
        )
        self.assertIsInstance(concept.sctid, SCTID)
        self.assertEqual(concept.parents, frozenset())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            concept.pt = "x"  # type: ignore[misc]
        hash(concept)


def constraints_json():
    return {
        "conceptId": "363698007",
        "pt": {"term": "Finding site"},
        "attributeDomain": [
            {
                "domainId": "404684003",
                "grouped": True,
                "attributeCardinality": {"min": 0},
                "attributeInGroupCardinality": {"min": 0, "max": 1},
            },
            {
                "domainId": "71388002",
                "grouped": False,
                "attributeCardinality": {"min": 1, "max": 2},
                "attributeInGroupCardinality": {"min": 0, "max": 0},
            },
        ],
        "attributeRange": [
            {
                "rangeConstraint": "<< 1 |A (x)|",
                "attributeRule": "r1",
                "contentType": "ALL",
            },
            {
                "rangeConstraint": "<< 2 |B (x)|",
                "attributeRule": "r2",
                "contentType": "NEW_PRECOORDINATED",
            },
        ],
    }


class TestAttributeConstraints(unittest.TestCase):
    def test_fields_are_frozensets(self):
        c = AttributeConstraints.from_json(constraints_json())
        self.assertIsInstance(c.attribute_domain, frozenset)
        self.assertIsInstance(c.attribute_range, frozenset)
        self.assertEqual(len(c.attribute_domain), 2)
        self.assertEqual(
            {r.contentType for r in c.attribute_range},
            {"ALL", "NEW_PRECOORDINATED"},
        )

    def test_cardinalities_default_to_unbounded(self):
        c = AttributeConstraints.from_json(constraints_json())
        grouped = next(d for d in c.attribute_domain if d.grouped)
        self.assertEqual(grouped.cardinality, Cardinality(0, None))
        self.assertEqual(grouped.in_group_cardinality, Cardinality(0, 1))
        self.assertEqual(grouped.domain_id, 404684003)
        self.assertEqual(
            (grouped.sctid, grouped.pt), (363698007, "Finding site")
        )

    def test_equal_json_gives_equal_hashable_constraints(self):
        a = AttributeConstraints.from_json(constraints_json())
        b = AttributeConstraints.from_json(constraints_json())
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b}), 1)

    def test_range_order_does_not_matter(self):
        data = constraints_json()
        reversed_data = constraints_json()
        reversed_data["attributeRange"].reverse()
        self.assertEqual(
            AttributeConstraints.from_json(data),
            AttributeConstraints.from_json(reversed_data),
        )

    def test_merging_ranges_by_union(self):
        a = AttributeConstraints.from_json(constraints_json())
        other = constraints_json()
        other["attributeRange"] = [
            {
                "rangeConstraint": "<< 3 |C (x)|",
                "attributeRule": "r3",
                "contentType": "ALL",
            }
        ]
        b = AttributeConstraints.from_json(other)
        merged = dataclasses.replace(
            a, attribute_range=a.attribute_range | b.attribute_range
        )
        self.assertEqual(len(merged.attribute_range), 3)


class TestMRCMEntry(unittest.TestCase):
    @staticmethod
    def entry_json(**fields):
        return {
            "referencedComponent": {
                "conceptId": "404684003",
                "pt": {"term": "Clinical finding"},
            },
            "additionalFields": {
                "domainConstraint": "<< 404684003",
                "domainTemplateForPrecoordination": "pre",
                "domainTemplateForPostcoordination": "post",
                "guideURL": "http://example.invalid/g",
                **fields,
            },
        }

    def test_uses_precoordination_template_and_none_for_blanks(self):
        entry = MRCMDomainRefsetEntry.from_json(
            self.entry_json(parentDomain="", proximalPrimitiveRefinement="")
        )
        self.assertEqual(entry.domain_template, "pre")
        self.assertIsNone(entry.parent_domain)
        self.assertIsNone(entry.proximal_primitive_refinement)
        self.assertEqual(
            (entry.sctid, entry.term), (404684003, "Clinical finding")
        )

    def test_optional_fields_are_kept(self):
        entry = MRCMDomainRefsetEntry.from_json(
            self.entry_json(
                parentDomain="<< 1", proximalPrimitiveRefinement="x"
            )
        )
        self.assertEqual(entry.parent_domain, "<< 1")
        self.assertEqual(entry.proximal_primitive_refinement, "x")


class TestSemanticPortrait(unittest.TestCase):
    def test_starts_empty(self):
        p = SemanticPortrait("Liver abscess")
        self.assertEqual(p.source_term, "Liver abscess")
        for field in (
            p.ancestor_anchors,
            p.unchecked_attributes,
            p.attributes,
            p.rejected_attributes,
            p.asked_attributes,
            p.rejected_supertypes,
            p.relevant_constraints,
        ):
            self.assertFalse(field)
        self.assertEqual(p.metadata, frozendict())

    def test_instances_do_not_share_mutable_state(self):
        a, b = SemanticPortrait("a"), SemanticPortrait("b")
        a.asked_attributes.add(SCTID(1))
        a.ancestor_anchors.add(SCTID(2))
        a.attributes[SCTID(3)] = SCTID(4)
        self.assertEqual(b.asked_attributes, set())
        self.assertEqual(b.ancestor_anchors, set())
        self.assertEqual(b.attributes, {})

    def test_context_is_a_tuple_copy(self):
        source = ["a", "b"]
        p = SemanticPortrait("t", source)
        source.append("c")
        self.assertEqual(p.context, ("a", "b"))

    def test_metadata_is_kept(self):
        meta = frozendict({"code": "X1", "vocab": "V"})
        self.assertEqual(SemanticPortrait("t", metadata=meta).metadata, meta)

    def test_scg_without_anchors_falls_back_to_root(self):
        self.assertEqual(SemanticPortrait("t").to_scg(), f"<<<{ROOT_CONCEPT}")

    def test_scg_with_anchor_only(self):
        p = SemanticPortrait("t")
        p.ancestor_anchors = {SCTID(64572001)}
        self.assertEqual(p.to_scg(), "<<<64572001")

    def test_scg_with_attributes_and_several_anchors(self):
        p = SemanticPortrait("t")
        p.ancestor_anchors = {SCTID(1), SCTID(2)}
        p.attributes = {SCTID(363698007): SCTID(10200004), SCTID(5): SCTID(6)}
        scg = p.to_scg()
        self.assertTrue(scg.startswith("<<<"))
        focus, attributes = scg[3:].split(":")
        self.assertEqual(sorted(focus.split("+")), ["1", "2"])
        self.assertEqual(attributes, "363698007=10200004,5=6")

    def test_wrapped_result_holds_portrait_and_names(self):
        p = SemanticPortrait("t")
        names = {SCTID(1): "One"}
        result = WrappedResult(p, names)
        self.assertIs(result.portrait, p)
        self.assertIs(result.name_map, names)


if __name__ == "__main__":
    unittest.main()
