"""BouzygesWorker behaviours beside the attribute refresh (see
test_worker_attribute_refresh.py): anchors, escape answers, set-up."""

import logging
import unittest
from unittest import mock
from types import SimpleNamespace

from bouzyges.core.worker import BouzygesWorker
from bouzyges.history import History
from bouzyges.models import SemanticPortrait
from tests.test_worker_attribute_refresh import (
    BASE_ATTR,
    DISEASE,
    FINDING,
    LEAF,
    NAMES,
    FakePrompter,
    EVENT,
    FakeSnomed,
    make_worker,
)
from bouzyges.utils.constants import NULL_ANSWER
from bouzyges.utils.exceptions import BouzygesError
from bouzyges.utils.types import SCTID, EscapeHatch, SCTDescription

OTHER = SCTID(4)  # primitive sibling of DISEASE under FINDING


class FakeSnomedWithSibling(FakeSnomed):
    async def get_concept_children(self, parent):
        if parent == FINDING:
            return {DISEASE: "Disease", OTHER: "Other"}
        if parent == DISEASE:
            return {LEAF: "Leaf"}
        return {}

    async def get_concepts(self, sctids):
        names = {**NAMES, OTHER: "Other"}
        return {
            c: SimpleNamespace(sctid=c, pt=names[c], defined=c != OTHER)
            for c in sctids
        }


class SubsumptionPrompter(FakePrompter):
    def __init__(self, accept=()):
        super().__init__()
        self.accept = set(accept)
        self.subsumption_asked: list[str] = []

    async def prompt_subsumption(
        self, term, prospective_supertype, term_context=None, **kwargs
    ):
        self.subsumption_asked.append(prospective_supertype)
        return prospective_supertype in self.accept


class TestAnchors(unittest.IsolatedAsyncioTestCase):
    def worker(self, accept=()):
        prompter = SubsumptionPrompter(accept)
        worker = make_worker(FakeSnomedWithSibling(), prompter)
        worker.portrait.ancestor_anchors = {FINDING}
        return worker, prompter

    async def test_only_primitive_children_are_put_to_the_agent(self):
        worker, prompter = self.worker(accept={"Other"})
        self.assertTrue(await worker.update_anchors())
        # DISEASE is fully defined: inference alone admits it
        self.assertEqual(prompter.subsumption_asked, ["Other"])
        self.assertEqual(
            worker.portrait.ancestor_anchors, {FINDING, DISEASE, OTHER}
        )

    async def test_agent_refusal_is_final_for_the_term(self):
        worker, prompter = self.worker(accept=())
        await worker.update_anchors()
        self.assertNotIn(OTHER, worker.portrait.ancestor_anchors)
        self.assertIn(OTHER, worker.portrait.rejected_supertypes)
        # A second pass does not ask again
        self.assertFalse(await worker.update_anchors())
        self.assertEqual(prompter.subsumption_asked, ["Other"])

    async def test_inference_refusal_is_recorded_but_not_as_agent_refusal(self):
        worker, prompter = self.worker()
        await worker.update_anchors()
        # LEAF needs an attribute the portrait does not have yet
        self.assertIn(LEAF, worker.portrait.rejected_supertypes)
        self.assertNotIn("Leaf", prompter.subsumption_asked)
        self.assertNotIn(LEAF, worker._BouzygesWorker__llm_rejected)
        self.assertIn(OTHER, worker._BouzygesWorker__llm_rejected)

    async def test_full_run_keeps_agent_refusals_and_reopens_gated_ones(self):
        worker, prompter = self.worker(accept=())
        worker.portrait.ancestor_anchors = set()  # _run picks the first anchor
        await worker._run(lambda w: None)
        anchors = worker.portrait.ancestor_anchors
        self.assertEqual(anchors, {FINDING, DISEASE, LEAF})
        self.assertEqual(prompter.subsumption_asked, ["Other"])
        self.assertIn(OTHER, worker.portrait.rejected_supertypes)

    async def test_update_anchors_without_children_reports_no_change(self):
        worker, _ = self.worker()
        worker.portrait.ancestor_anchors = {LEAF}
        self.assertFalse(await worker.update_anchors())
        self.assertEqual(worker.portrait.ancestor_anchors, {LEAF})

    async def test_known_anchors_are_not_reconsidered(self):
        worker, prompter = self.worker(accept={"Other"})
        worker.portrait.ancestor_anchors = {FINDING, OTHER}
        await worker.update_anchors()
        self.assertEqual(prompter.subsumption_asked, [])


class TestInitializeSupertypes(unittest.IsolatedAsyncioTestCase):
    def worker(self, answer, context=None):
        asked = []

        class Prompter(FakePrompter):
            async def prompt_supertype(self, term, decode, *args):
                asked.append((term, dict(decode), args))
                return answer

        worker = make_worker(FakeSnomed(), Prompter())
        worker.portrait = SemanticPortrait("term", context)
        return worker, asked

    async def test_answer_becomes_the_first_anchor(self):
        worker, asked = self.worker(SCTDescription("Finding"), ["a", "b"])
        await worker.initialize_supertypes()
        self.assertEqual(worker.portrait.ancestor_anchors, {FINDING})
        _term, decode, args = asked[0]
        self.assertEqual(decode, {"Finding": FINDING, "Event": EVENT})
        # escape not allowed; context is joined
        self.assertEqual(args, (False, "a; b"))

    async def test_domain_is_kept_without_its_semantic_tag(self):
        worker, _ = self.worker(SCTDescription("term1"))
        domain = worker.snomed.entry_domains[0]
        worker.snomed.entry_domains = [
            domain.__class__(
                **vars(domain) | {"fsn": SCTDescription("A (b) c (finding)")}
            )
        ]
        await worker.initialize_supertypes()
        self.assertEqual(worker.portrait.domain, "A (b) c")

    async def test_no_context_is_passed_as_none(self):
        worker, asked = self.worker(SCTDescription("Finding"))
        await worker.initialize_supertypes()
        self.assertIsNone(asked[0][2][1])

    async def test_preset_anchors_are_refused_before_asking(self):
        worker, asked = self.worker(SCTDescription("Finding"))
        worker.portrait.ancestor_anchors = {FINDING}
        with self.assertRaises(BouzygesError):
            await worker.initialize_supertypes()
        self.assertEqual(asked, [])

    # The escape answer is itself an SCTDescription, so the first case arm
    # takes it and looks it up as a term; the sentinel object matches no arm
    async def test_escape_answer_is_reported_as_an_error(self):
        for answer in (EscapeHatch.WORD, NULL_ANSWER):
            worker, _ = self.worker(answer)
            with self.assertRaises(BouzygesError):
                await worker.initialize_supertypes()


class TestUnresolvedAttributes(unittest.IsolatedAsyncioTestCase):
    async def prepared(self, answer):
        class Prompter(FakePrompter):
            async def prompt_attr_value(self, *args, **kwargs):
                return answer

        worker = make_worker(FakeSnomed(), Prompter())
        worker.portrait.ancestor_anchors = {FINDING}
        await worker.populate_attribute_candidates()
        return worker

    async def test_chosen_value_is_recorded_and_attribute_is_settled(self):
        worker = await self.prepared(SCTDescription("Value one"))
        await worker.populate_unchecked_attributes()
        self.assertEqual(worker.portrait.attributes[BASE_ATTR], SCTID(50))
        self.assertEqual(worker.portrait.unchecked_attributes, set())
        self.assertNotIn(BASE_ATTR, worker.portrait.rejected_attributes)

    # The escape answer must reject the attribute whichever form it arrives in
    # ("[NONE]" ends in StopIteration, the sentinel is silently dropped)
    async def test_escape_answer_rejects_the_attribute(self):
        for answer in (EscapeHatch.WORD, NULL_ANSWER):
            worker = await self.prepared(answer)
            await worker.populate_unchecked_attributes()
            self.assertIn(BASE_ATTR, worker.portrait.rejected_attributes)
            self.assertNotIn(BASE_ATTR, worker.portrait.attributes)

    async def test_unknown_value_raises_bouzyges_error(self):
        worker = await self.prepared(SCTDescription("no such option"))
        with self.assertRaises(BouzygesError):
            await worker.populate_unchecked_attributes()

    async def test_attribute_without_values_is_rejected_unasked(self):
        worker = await self.prepared(SCTDescription("never asked"))
        worker.snomed.get_attribute_values = mock.AsyncMock(return_value={})  # type: ignore[method-assign]
        await worker.populate_unchecked_attributes()
        self.assertIn(BASE_ATTR, worker.portrait.rejected_attributes)
        self.assertEqual(worker.prompter.values_asked, [])  # type: ignore[attr-defined]


class TestConstruction(unittest.TestCase):
    @staticmethod
    def bouzyges():
        return SimpleNamespace(
            logger=logging.getLogger("test.worker"),
            snomed=SimpleNamespace(mrcm_entries=[]),
            prompter=None,
            guide=None,
            run_dir="",
            history=History(),
            answers={},
        )

    def test_agent_refusals_start_from_the_portrait_and_are_copied(self):
        portrait = SemanticPortrait("Liver abscess")
        portrait.rejected_supertypes = {SCTID(7)}
        worker = BouzygesWorker(0, portrait, self.bouzyges())  # type: ignore[arg-type]
        portrait.rejected_supertypes.add(SCTID(8))
        self.assertEqual(worker._BouzygesWorker__llm_rejected, {7})

    def test_logger_name_carries_index_and_initials(self):
        worker = BouzygesWorker(
            3, SemanticPortrait("liver abscess"), self.bouzyges()
        )  # type: ignore[arg-type]
        self.assertTrue(worker.logger.name.endswith("Worker 3:LA"))

    # A word made of punctuation only (a dash, a slash) has no initial
    def test_term_with_a_punctuation_only_word_is_accepted(self):
        BouzygesWorker(0, SemanticPortrait("Fracture - open"), self.bouzyges())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
