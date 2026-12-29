import logging
import unittest
from types import SimpleNamespace

from bouzyges.core.worker import BouzygesWorker
from bouzyges.models import (
    AttributeConstraints,
    AttributeRange,
    SemanticPortrait,
)
from bouzyges.utils.types import SCTID, EscapeHatch, SCTDescription

# Hierarchy: FINDING > DISEASE > LEAF (LEAF needs attribute SUB_ATTR)
FINDING, DISEASE, LEAF = SCTID(1), SCTID(2), SCTID(3)
EVENT = SCTID(4)  # A second entry domain
BASE_ATTR, SUB_ATTR = SCTID(100), SCTID(101)
V1, V1_CHILD, V2, V2_CHILD = SCTID(50), SCTID(51), SCTID(10), SCTID(11)
NAMES = {
    FINDING: "Finding",
    DISEASE: "Disease",
    LEAF: "Leaf",
    BASE_ATTR: "Base attribute",
    SUB_ATTR: "Sub-domain attribute",
    V1: "Value one",
    V1_CHILD: "Value one child",
    V2: "Value two",
    V2_CHILD: "Value two child",
}
CHILDREN = {FINDING: [DISEASE], DISEASE: [LEAF]}
# Value -> parents, for range checks
VALUE_PARENTS: dict[SCTID, set[SCTID]] = {}


def constraints(attr: SCTID, *ranges: SCTID) -> AttributeConstraints:
    return AttributeConstraints(
        sctid=attr,
        pt=SCTDescription(NAMES[attr]),
        attribute_domain=frozenset(),
        attribute_range=frozenset(
            AttributeRange(
                sctid=attr,
                pt=SCTDescription(NAMES[attr]),
                range_constraint=f"<< {r} |{NAMES[r]} (x)|",
                attribute_rule="",
                contentType="ALL",
            )
            for r in ranges
        ),
    )


class FakeSnomed:
    """Stub of the terminology server calls the worker makes."""

    mrcm_entries = [SimpleNamespace(term="Finding", sctid=FINDING)]
    # Two, so that the model is asked which
    entry_domains = [
        SimpleNamespace(sctid=FINDING, pt="Finding", fsn="Finding (finding)"),
        SimpleNamespace(sctid=EVENT, pt="Event", fsn="Event (event)"),
    ]
    # Two, so that the model is asked which
    entry_domains = [
        SimpleNamespace(sctid=FINDING, pt="Finding", fsn="Finding (finding)"),
        SimpleNamespace(sctid=EVENT, pt="Event", fsn="Event (event)"),
    ]

    def __init__(self, sub_domain: bool = True, range_change: bool = False):
        self.sub_domain = sub_domain
        self.range_change = range_change
        self.suggestion_calls: list[set[SCTID]] = []

    async def get_attribute_suggestions(self, parent_ids):
        anchors = set(parent_ids)
        self.suggestion_calls.append(anchors)
        out = {BASE_ATTR: constraints(BASE_ATTR, V1)}
        deep = DISEASE in anchors
        if deep and self.sub_domain:
            out[SUB_ATTR] = constraints(SUB_ATTR, V1)
        if deep and self.range_change:
            out[BASE_ATTR] = constraints(BASE_ATTR, V2)
        return out

    async def get_attribute_values(self, portrait, attribute):
        # Like the real one: smallest range constraint wins
        rc = min(
            portrait.relevant_constraints[attribute].attribute_range,
            key=lambda r: r.range_constraint,
        )
        sctid = SCTID(int(rc.range_constraint.split()[1]))
        return {sctid: SCTDescription(NAMES[sctid])}

    async def get_concept_children(self, parent):
        if parent in CHILDREN:
            return {c: NAMES[c] for c in CHILDREN[parent]}
        return {}

    async def filter_bad_descendants(self, children, bad_parents):
        return set(children) - set(bad_parents)

    async def get_concepts(self, sctids):
        return {
            c: SimpleNamespace(sctid=c, pt=NAMES[c], defined=True)
            for c in sctids
        }

    async def check_inferred_subsumption(self, child, portrait):
        if child.sctid == LEAF:
            return SUB_ATTR in portrait.attributes
        return True

    async def is_concept_descendant_of(
        self, child, parent, self_is_parent=True
    ):
        if child == parent:
            return self_is_parent
        return parent in VALUE_PARENTS.get(child, set())

    async def remove_redundant_ancestors(self, portrait):
        pass

    async def get_concept(self, sctid):
        return SimpleNamespace(sctid=sctid, pt=NAMES[sctid])


class FakePrompter:
    def __init__(self, present=(BASE_ATTR, SUB_ATTR)):
        self.present = {NAMES[a] for a in present}
        self.presence_asked: list[str] = []
        self.values_asked: list[str] = []

    async def prompt_supertype(self, term, decode, *args):
        return SCTDescription("Finding")

    async def prompt_attr_presence(
        self, term, attribute, context=None, attribute_context=None
    ):
        self.presence_asked.append(attribute)
        return attribute in self.present

    async def prompt_attr_value(
        self,
        term,
        attribute,
        options,
        term_context=None,
        attribute_context=None,
        allow_escape=True,
    ):
        self.values_asked.append(attribute)
        options = list(options)
        return options[0] if options else EscapeHatch.WORD

    async def prompt_subsumption(self, *args, **kwargs):
        return True

    def report_usage(self):
        pass


class FakeWriter:
    async def write_chosen(self, results, snomed):
        pass


def make_worker(snomed: FakeSnomed, prompter: FakePrompter):
    # Skip __init__: it needs a full Bouzyges and a configured file writer
    worker = BouzygesWorker.__new__(BouzygesWorker)
    worker.source_term = "term"
    worker.portrait = SemanticPortrait("term")
    worker.logger = logging.getLogger("test")
    worker.snomed = snomed
    worker.prompter = prompter
    worker._BouzygesWorker__mrcm_entries = snomed.mrcm_entries
    worker._BouzygesWorker__llm_rejected = set()
    worker.writer = FakeWriter()
    return worker


class TestAttributeRefresh(unittest.IsolatedAsyncioTestCase):
    async def run_worker(self, snomed=None, prompter=None):
        snomed = snomed or FakeSnomed()
        prompter = prompter or FakePrompter()
        worker = make_worker(snomed, prompter)
        await worker._run(lambda w: None)
        return worker, snomed, prompter

    async def test_sub_domain_attribute_asked_once_and_opens_gate(self):
        worker, snomed, prompter = await self.run_worker()
        portrait = worker.portrait

        self.assertEqual(
            prompter.presence_asked.count(NAMES[SUB_ATTR]),
            1,
        )
        self.assertEqual(prompter.presence_asked.count(NAMES[BASE_ATTR]), 1)
        self.assertIn(SUB_ATTR, portrait.attributes)
        # The gate on the new attribute admitted the deeper anchor
        self.assertEqual(portrait.ancestor_anchors, {FINDING, DISEASE, LEAF})
        # Before refinement, only the first anchor; then the refresh
        self.assertEqual(snomed.suggestion_calls[0], {FINDING})
        self.assertIn(DISEASE, snomed.suggestion_calls[1])

    async def test_no_change_is_one_round(self):
        snomed = FakeSnomed(sub_domain=False)
        worker, snomed, prompter = await self.run_worker(snomed)
        # Initial query plus exactly one refresh
        self.assertEqual(len(snomed.suggestion_calls), 2)
        self.assertEqual(prompter.presence_asked, [NAMES[BASE_ATTR]])
        self.assertNotIn(LEAF, worker.portrait.ancestor_anchors)

    async def test_absent_answers_not_asked_again(self):
        prompter = FakePrompter(present=(BASE_ATTR,))
        worker, _snowstorm, prompter = await self.run_worker(prompter=prompter)
        self.assertEqual(
            sorted(prompter.presence_asked),
            sorted([NAMES[BASE_ATTR], NAMES[SUB_ATTR]]),
        )
        self.assertEqual(
            worker.portrait.asked_attributes, {BASE_ATTR, SUB_ATTR}
        )

        # More refreshes ask nothing new
        for _ in range(2):
            self.assertFalse(await worker.refresh_attributes())
        self.assertEqual(len(prompter.presence_asked), 2)

    async def test_new_domain_all_rejected_ends_after_one_refresh(self):
        prompter = FakePrompter(present=(BASE_ATTR,))
        worker, snomed, prompter = await self.run_worker(prompter=prompter)
        # Initial query plus one refresh that found only a rejected attribute
        self.assertEqual(len(snomed.suggestion_calls), 2)
        self.assertNotIn(SUB_ATTR, worker.portrait.attributes)
        self.assertNotIn(LEAF, worker.portrait.ancestor_anchors)

    async def test_changed_range_reopens_value(self):
        snomed = FakeSnomed(sub_domain=False, range_change=True)
        worker, snomed, prompter = await self.run_worker(snomed)
        portrait = worker.portrait
        # Value chosen from the first range no longer fits the merged range
        self.assertEqual(prompter.values_asked.count(NAMES[BASE_ATTR]), 2)
        self.assertEqual(portrait.attributes[BASE_ATTR], V2)
        self.assertEqual(prompter.presence_asked, [NAMES[BASE_ATTR]])
        self.assertEqual(
            len(portrait.relevant_constraints[BASE_ATTR].attribute_range), 2
        )

    async def test_unchanged_range_keeps_value(self):
        worker, _snowstorm, prompter = await self.run_worker()
        self.assertEqual(worker.portrait.attributes[BASE_ATTR], V1)
        self.assertEqual(prompter.values_asked.count(NAMES[BASE_ATTR]), 1)

    async def test_update_anchors_reports_single_refinement(self):
        worker = make_worker(FakeSnomed(), FakePrompter())
        worker.portrait.ancestor_anchors = {FINDING}
        self.assertTrue(await worker.update_anchors())
        self.assertIn(DISEASE, worker.portrait.ancestor_anchors)
        # Converged: LEAF is gated off, so no further change
        self.assertFalse(await worker.update_anchors())


if __name__ == "__main__":
    unittest.main()


class TestMergeAndPick(unittest.IsolatedAsyncioTestCase):
    async def test_merge_is_idempotent(self):
        from bouzyges.core.worker import _merge_constraints

        a = constraints(BASE_ATTR, V1)
        b = constraints(BASE_ATTR, V2)
        once = _merge_constraints(a, b)
        self.assertEqual(len(once.attribute_range), 2)
        self.assertEqual(_merge_constraints(once, b), once)
        self.assertEqual(_merge_constraints(once, once), once)
        self.assertEqual(_merge_constraints(a, a), a)

    async def test_pick_is_deterministic_with_two_same_type_ranges(self):
        from bouzyges.snomed.snowstorm import SnowstormAPI

        picked = []

        class Stub:
            CONTENT_TYPE_PREFERENCE = SnowstormAPI.CONTENT_TYPE_PREFERENCE
            logger = logging.getLogger("stub")

            async def _range_constraint_to_parents(self, rc):
                picked.append(rc)
                return {}

        for order in ((V1, V2), (V2, V1)):
            portrait = SemanticPortrait("t")
            portrait.relevant_constraints[BASE_ATTR] = constraints(
                BASE_ATTR, *order
            )
            with self.assertLogs("stub", "WARNING"):
                await SnowstormAPI.get_attribute_values(
                    Stub(), portrait, BASE_ATTR
                )
        self.assertEqual(len(picked), 2)
        self.assertEqual(picked[0], picked[1])
        self.assertIn(f"<< {V2} ", picked[0])  # "<< 10" sorts before "<< 50"
