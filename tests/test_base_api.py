"""Shared logic of snomed/base.py against an in-memory backend."""

import unittest

import httpx2

from bouzyges.models import MRCMDomainRefsetEntry, SemanticPortrait
from tests.fakes import (
    HierarchyBackend,
    make_concept,
    make_constraints,
    make_range,
)
from bouzyges.utils.constants.sctid import ROOT_CONCEPT
from bouzyges.utils.types import SCTID

# Clinical tree
FINDING, DISEASE, DEFINED, PRIM_LEAF, GROUPED, OTHER = (
    SCTID(n) for n in (1, 10, 20, 30, 40, 50)
)
BOTH = SCTID(60)
# Attributes and values
ATTR, SUB_ATTR, ATTR_B = SCTID(100), SCTID(102), SCTID(101)
VAL, SUB_VAL, VAL_B, OTHER_VAL = SCTID(200), SCTID(201), SCTID(300), SCTID(999)


def build_backend() -> HierarchyBackend:
    return HierarchyBackend(
        [
            make_concept(1),
            make_concept(10, parents=[1]),
            make_concept(
                20, defined=True, parents=[10], ungrouped=[(100, 200)]
            ),
            make_concept(30, parents=[10], ungrouped=[(100, 200)]),
            make_concept(
                40,
                defined=True,
                parents=[10],
                groups=[[(100, 200), (101, 300)]],
            ),
            make_concept(50, parents=[1]),
            make_concept(60, parents=[10, 50]),
            make_concept(100),
            make_concept(101),
            make_concept(102, parents=[100]),
            make_concept(200),
            make_concept(201, parents=[200]),
            make_concept(300),
        ]
    )


def portrait(anchors, attributes=None) -> SemanticPortrait:
    p = SemanticPortrait("source term")
    p.ancestor_anchors = set(anchors)
    p.attributes = dict(attributes or {})
    return p


class TestSubsumptionGates(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = build_backend()

    async def check(self, predicate, anchors, attributes=None) -> bool:
        return await self.api.check_inferred_subsumption(
            self.api.hierarchy[predicate], portrait(anchors, attributes)
        )

    # PPP gate
    async def test_ppp_gate_rejects_anchor_above_the_ppp(self):
        self.assertFalse(await self.check(PRIM_LEAF, {FINDING}))

    async def test_ppp_gate_accepts_anchor_equal_to_ppp(self):
        self.assertTrue(await self.check(PRIM_LEAF, {DISEASE}, {ATTR: VAL}))

    async def test_ppp_gate_accepts_anchor_below_the_ppp(self):
        self.assertTrue(await self.check(PRIM_LEAF, {DEFINED}, {ATTR: VAL}))

    async def test_ppp_gate_needs_every_ppp_covered_across_anchors(self):
        # 60 is primitive with parents 10 and 50: both are its PPP
        self.assertFalse(await self.check(BOTH, {DEFINED}))
        self.assertFalse(await self.check(BOTH, {OTHER}))
        self.assertTrue(await self.check(BOTH, {DEFINED, OTHER}))

    async def test_empty_anchors_never_satisfy_a_ppp(self):
        self.assertFalse(await self.check(DEFINED, set()))

    # Attribute gate
    async def test_attribute_gate_rejects_missing_attribute(self):
        self.assertFalse(await self.check(DEFINED, {DISEASE}, {}))

    async def test_attribute_gate_accepts_exact_pair(self):
        self.assertTrue(await self.check(DEFINED, {DISEASE}, {ATTR: VAL}))

    async def test_attribute_gate_accepts_more_specific_value(self):
        self.assertTrue(await self.check(DEFINED, {DISEASE}, {ATTR: SUB_VAL}))

    async def test_attribute_gate_accepts_more_specific_attribute(self):
        self.assertTrue(await self.check(DEFINED, {DISEASE}, {SUB_ATTR: VAL}))

    async def test_attribute_gate_rejects_unrelated_value(self):
        self.assertFalse(await self.check(DEFINED, {DISEASE}, {ATTR: VAL_B}))

    async def test_attribute_gate_rejects_unrelated_attribute(self):
        self.assertFalse(await self.check(DEFINED, {DISEASE}, {ATTR_B: VAL}))

    async def test_attribute_gate_does_not_accept_less_specific_value(self):
        # Portrait has the parent value, concept demands the child
        api = HierarchyBackend(
            [
                make_concept(1),
                make_concept(
                    5, defined=True, parents=[1], ungrouped=[(100, 201)]
                ),
                make_concept(100),
                make_concept(200),
                make_concept(201, parents=[200]),
            ]
        )
        concept = api.hierarchy[SCTID(5)]
        self.assertFalse(
            await api.check_inferred_subsumption(
                concept, portrait({FINDING}, {ATTR: VAL})
            )
        )

    async def test_grouped_relationships_are_all_required(self):
        self.assertFalse(await self.check(GROUPED, {DISEASE}, {ATTR: VAL}))
        self.assertTrue(
            await self.check(GROUPED, {DISEASE}, {ATTR: VAL, ATTR_B: VAL_B})
        )

    async def test_extra_portrait_attributes_do_not_matter(self):
        self.assertTrue(
            await self.check(DEFINED, {DISEASE}, {ATTR: VAL, ATTR_B: OTHER_VAL})
        )

    async def test_concept_without_attributes_passes_the_attribute_gate(self):
        self.assertTrue(await self.check(DISEASE, {FINDING}, {}))

    # Definition status is the caller's business
    async def test_status_does_not_change_the_verdict(self):
        defined, primitive = (
            self.api.hierarchy[DEFINED],
            self.api.hierarchy[PRIM_LEAF],
        )
        self.assertTrue(defined.defined)
        self.assertFalse(primitive.defined)
        self.assertEqual(defined.ungrouped, primitive.ungrouped)
        for anchors, attrs in (
            ({DISEASE}, {ATTR: VAL}),
            ({DISEASE}, {}),
            ({FINDING}, {ATTR: VAL}),
        ):
            p = portrait(anchors, attrs)
            self.assertEqual(
                await self.api.check_inferred_subsumption(defined, p),
                await self.api.check_inferred_subsumption(primitive, p),
            )


class TestAncestorsAndSubsumption(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = build_backend()

    async def test_redundant_ancestors_are_removed(self):
        p = portrait({FINDING, DISEASE, DEFINED, OTHER})
        await self.api.remove_redundant_ancestors(p)
        self.assertEqual(p.ancestor_anchors, {DEFINED, OTHER})

    async def test_redundant_ancestors_are_found_in_either_order(self):
        # A set has no order to rely on: ask about each pair both ways
        asked = []

        async def never(child, parent, self_is_parent=True):
            asked.append((child, parent))
            return False

        self.api.is_concept_descendant_of = never  # type: ignore[method-assign]
        await self.api.remove_redundant_ancestors(portrait({DEFINED, OTHER}))
        self.assertCountEqual(asked, [(DEFINED, OTHER), (OTHER, DEFINED)])

    async def test_unrelated_ancestors_stay(self):
        p = portrait({DEFINED, OTHER})
        await self.api.remove_redundant_ancestors(p)
        self.assertEqual(p.ancestor_anchors, {DEFINED, OTHER})

    async def test_single_and_empty_anchor_sets_are_untouched(self):
        for anchors in ({DISEASE}, set()):
            p = portrait(anchors)
            await self.api.remove_redundant_ancestors(p)
            self.assertEqual(p.ancestor_anchors, anchors)

    async def test_descendant_verdicts_are_cached_both_ways(self):
        self.assertTrue(
            await self.api.is_concept_descendant_of(DEFINED, FINDING)
        )
        self.assertFalse(
            await self.api.is_concept_descendant_of(FINDING, DEFINED)
        )
        self.assertTrue(
            await self.api.is_concept_descendant_of(DEFINED, FINDING)
        )
        self.assertFalse(
            await self.api.is_concept_descendant_of(FINDING, DEFINED)
        )
        self.assertEqual(len(self.api.descendant_checks), 2)

    async def test_self_is_parent_flag_is_answered_without_backend(self):
        self.assertTrue(
            await self.api.is_concept_descendant_of(DISEASE, DISEASE)
        )
        self.assertFalse(
            await self.api.is_concept_descendant_of(DISEASE, DISEASE, False)
        )
        self.assertEqual(self.api.descendant_checks, [])

    async def test_attr_val_pair_descendant_needs_both_parts(self):
        from bouzyges.models import AttributeRelationship as Rel

        parent = Rel(ATTR, VAL)
        self.assertTrue(
            await self.api.is_attr_val_descendant_of(
                Rel(SUB_ATTR, SUB_VAL), parent
            )
        )
        self.assertFalse(
            await self.api.is_attr_val_descendant_of(
                Rel(SUB_ATTR, VAL_B), parent
            )
        )
        self.assertFalse(
            await self.api.is_attr_val_descendant_of(
                Rel(ATTR_B, SUB_VAL), parent
            )
        )


class TestFilterBadDescendants(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = build_backend()

    async def test_frozenset_of_bad_parents(self):
        kept = await self.api.filter_bad_descendants(
            {DEFINED, PRIM_LEAF, OTHER}, frozenset({DISEASE})
        )
        self.assertEqual(kept, {OTHER})

    async def test_no_bad_parents_keeps_everything_without_backend_calls(self):
        kept = await self.api.filter_bad_descendants(
            [DEFINED, OTHER], frozenset()
        )
        self.assertEqual(kept, {DEFINED, OTHER})
        self.assertEqual(self.api.filter_calls, [])

    async def test_bad_parent_itself_is_dropped_without_backend_call(self):
        kept = await self.api.filter_bad_descendants({DISEASE}, {DISEASE})
        self.assertEqual(kept, set())
        self.assertEqual(self.api.filter_calls, [])

    async def test_cached_verdicts_are_not_asked_again(self):
        await self.api.is_concept_descendant_of(DEFINED, DISEASE)
        kept = await self.api.filter_bad_descendants(
            {DEFINED, OTHER}, frozenset({DISEASE})
        )
        self.assertEqual(kept, {OTHER})
        # Only the child with no cached verdict goes to the backend
        self.assertEqual(self.api.filter_calls, [({OTHER}, {DISEASE})])

    async def test_backend_gets_a_copy_of_bad_parents(self):
        bad = {DISEASE}
        await self.api.filter_bad_descendants({OTHER}, bad)
        bad.add(SCTID(12345))
        self.assertEqual(self.api.filter_calls[0][1], {DISEASE})

    async def test_accepts_generator_of_children(self):
        kept = await self.api.filter_bad_descendants(
            (c for c in (DEFINED, OTHER)), {DISEASE}
        )
        self.assertEqual(kept, {OTHER})


class TestConceptCache(unittest.IsolatedAsyncioTestCase):
    async def test_get_concepts_fetches_only_missing_and_skips_unknown(self):
        api = build_backend()
        await api.get_concept(DISEASE)
        got = await api.get_concepts([DISEASE, DEFINED, SCTID(424242)])
        self.assertEqual(set(got), {DISEASE, DEFINED})
        # The cached one is not asked for again; the unknown one is asked for
        self.assertEqual(sorted(api.fetched), [DISEASE, DEFINED, 424242])

    async def test_get_concepts_with_nothing_missing_does_not_fetch(self):
        api = build_backend()
        await api.get_concepts([DISEASE])
        api.fetched.clear()
        await api.get_concepts([DISEASE])
        self.assertEqual(api.fetched, [])


class TestPPPFailure(unittest.IsolatedAsyncioTestCase):
    async def test_failed_walk_can_be_retried(self):
        api = build_backend()
        calls = []
        original = api._ppp_direct

        async def flaky(concept):
            calls.append(concept)
            if len(calls) == 1:
                raise RuntimeError("server hiccup")
            return await original(concept)

        api._ppp_direct = flaky  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            await api.get_concept_ppp(PRIM_LEAF)
        self.assertEqual(await api.get_concept_ppp(PRIM_LEAF), {DISEASE})


class TestAttributeValues(unittest.IsolatedAsyncioTestCase):
    LOGGER_NAME = "Bouzyges.HierarchyBackend"

    def setUp(self) -> None:
        self.api = build_backend()

    async def values(self, *ranges):
        p = SemanticPortrait("t")
        p.relevant_constraints[ATTR] = make_constraints(100, *ranges)
        return await self.api.get_attribute_values(p, ATTR)

    async def test_parses_disjunction_into_parents(self):
        got = await self.values(
            make_range(
                100,
                "<< 123456 |Alpha (disorder)| OR << 654321 |Beta (finding)|",
            )
        )
        self.assertEqual(got, {123456: "Alpha", 654321: "Beta"})

    async def test_prefers_content_types_in_order(self):
        got = await self.values(
            make_range(100, "<< 111111 |All (x)|", "ALL"),
            make_range(100, "<< 222222 |Pre (x)|", "PRECOORDINATED"),
            make_range(100, "<< 333333 |New (x)|", "NEW_PRECOORDINATED"),
            make_range(100, "<< 444444 |Post (x)|", "POSTCOORDINATED"),
        )
        self.assertEqual(got, {333333: "New"})

    async def test_falls_back_to_less_preferred_content_type(self):
        got = await self.values(
            make_range(100, "<< 111111 |All (x)|", "ALL"),
            make_range(100, "<< 444444 |Post (x)|", "POSTCOORDINATED"),
        )
        self.assertEqual(got, {111111: "All"})

    async def test_postcoordinated_only_means_no_values(self):
        with self.assertLogs(self.LOGGER_NAME, "WARNING"):
            got = await self.values(
                make_range(100, "<< 444444 |P (x)|", "POSTCOORDINATED")
            )
        self.assertEqual(got, {})

    async def test_no_ranges_means_no_values_and_warns(self):
        with self.assertLogs(self.LOGGER_NAME, "WARNING"):
            self.assertEqual(await self.values(), {})

    async def test_several_ranges_of_one_type_pick_the_smallest_and_warn(self):
        high = make_range(100, "<< 900000 |High (x)|")
        low = make_range(100, "<< 100000 |Low (x)|")
        for order in ((high, low), (low, high)):
            with self.assertLogs(self.LOGGER_NAME, "WARNING") as logs:
                got = await self.values(*order)
            self.assertEqual(got, {100000: "Low"})
            self.assertIn("2 ALL ranges", logs.output[0])

    async def test_single_range_does_not_warn(self):
        with self.assertNoLogs(self.LOGGER_NAME, "WARNING"):
            await self.values(make_range(100, "<< 100000 |Low (x)|"))


class TestRangeParsing(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.api = build_backend()

    async def parse(self, rc):
        return await self.api._range_constraint_to_parents(rc)

    async def test_root_is_dropped_among_several_parents(self):
        got = await self.parse(
            f"<< {ROOT_CONCEPT} |Root concept (root)| "
            "OR << 123456 |Alpha (disorder)|"
        )
        self.assertEqual(got, {123456: "Alpha"})

    async def test_root_alone_is_kept(self):
        got = await self.parse(f"<< {ROOT_CONCEPT} |Root concept (root)|")
        self.assertEqual(set(got), {ROOT_CONCEPT})

    async def test_real_root_term_is_parsed(self):
        got = await self.parse(
            f"<< {ROOT_CONCEPT} |SNOMED CT Concept (SNOMED RT+CTV3)|"
            " OR << 123456 |Alpha (disorder)|"
        )
        self.assertEqual(got, {123456: "Alpha"})
        self.assertNotIn(ROOT_CONCEPT, got)

    # The term must not span '|', or ' AND << ...' is swallowed into one term
    async def test_conjunction_is_refused(self):
        with self.assertRaises(NotImplementedError):
            await self.parse(
                "<< 123456 |Alpha (disorder)| AND << 654321 |Beta (finding)|"
            )

    async def test_descendants_only_stands_for_the_children(self):
        async def children(sctid, require_property=None):
            return {sctid + 1: f"Child of {sctid}"}

        self.api.get_concept_children = children  # type: ignore[method-assign]
        got = await self.parse(
            "< 123456 |Alpha (disorder)| OR << 654321 |Beta (finding)| "
            "OR 777777 |True (qualifier value)|"
        )
        self.assertEqual(
            got, {123457: "Child of 123456", 654321: "Beta", 777777: "True"}
        )
        # Taken in by another part, the concept stands for itself
        got = await self.parse(
            "< 123456 |Alpha (disorder)| OR << 123456 |Alpha (disorder)|"
        )
        self.assertEqual(got, {123456: "Alpha"})

    async def test_multiword_semantic_tag(self):
        got = await self.parse("<< 123456 |Body thing (body structure)|")
        self.assertEqual(got, {123456: "Body thing"})

    async def test_anything_but_plain_subsumption_is_refused(self):
        for rc in (
            "> 123456 |Alpha (disorder)|",
            "<< 123456",
            "",
        ):
            with (
                self.subTest(rc=rc),
                self.assertRaises(NotImplementedError),
                self.assertLogs("Bouzyges.HierarchyBackend", "ERROR"),
            ):
                await self.parse(rc)


class TestInit(unittest.IsolatedAsyncioTestCase):
    async def test_init_pings_and_loads_mrcm_entries(self):
        entry = MRCMDomainRefsetEntry(
            sctid=SCTID(404684003),
            term="Clinical finding",  # type: ignore[arg-type]
            domain_constraint="<< 404684003",  # type: ignore[arg-type]
            guide_link="http://example.invalid/guide",
            domain_template="x",  # type: ignore[arg-type]
        )
        pinged = []

        class Backend(HierarchyBackend):
            def __init__(self, url, http_client=None):
                super().__init__([])
                self.async_client = http_client

            async def ping(self):
                pinged.append(True)
                return True

            async def get_mrcm_entries(self):
                return [entry]

        client = httpx2.AsyncClient()
        try:
            api = await Backend.init("http://x.test/", client)
        finally:
            await client.aclose()
        self.assertEqual(pinged, [True])
        self.assertEqual(api.mrcm_entries, [entry])
        self.assertIs(api.async_client, client)


if __name__ == "__main__":
    unittest.main()
