"""What the history of a run says about its terms."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from bouzyges import history
from bouzyges.export import export, statistics
from bouzyges.history import (
    REJECTED,
    History,
    Ref,
    RunHistory,
    Value,
    reject_terms,
)
from bouzyges.models import SemanticPortrait
from bouzyges.parameters import OutputParameters
from tests.test_history import HistoryCase
from tests.test_worker_attribute_refresh import (
    BASE_ATTR,
    DISEASE,
    FINDING,
    LEAF,
    FakePrompter,
    FakeSnomed,
    make_worker,
)


class Recorded(unittest.TestCase):
    """A history being written and followed."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / history.HISTORY_FILE
        self.run_log = History(str(self.path), rules=True)
        self.log = self.run_log.for_job("j")
        self.view = RunHistory()
        self.view.follow(str(self.path))

    def term(self, job="j") -> history.TermState:
        self.view.update()
        return self.view.terms[job]

    def start(self, job="j", term="Term") -> History:
        log = self.run_log.for_job(job)
        log.term_started(vocab="v", code=job, term=term)
        return log


class TestConcepts(Recorded):
    def setUp(self):
        super().setUp()
        self.start()

    def test_candidate_is_asked_about_and_decided(self):
        self.log.candidates([(Ref(2, "Child"), [1])])
        term = self.term()
        self.assertEqual(term.latest.status, history.RUNNING)
        self.assertEqual(term.latest.nodes[2].state, history.CANDIDATE)

        self.log.asking("supertype", concept=Ref(2, "C"))
        self.view.update()
        self.assertEqual(term.latest.nodes[2].state, history.ASKING)
        self.assertEqual(term.latest.step, "Asking about C")

        self.log.decision("llm", "supertype", False, concept=Ref(2, "C"))
        self.view.update()
        self.assertEqual(term.latest.nodes[2].state, history.REJECTED_LLM)
        self.assertEqual(term.latest.nodes[2].parents, {1})

    def test_latest_decision_wins(self):
        concept = Ref(2, "Child")
        self.log.decision(
            "rule",
            "supertype",
            False,
            concept=concept,
            reason="attribute_mismatch",
        )
        self.log.decision("llm", "supertype", True, concept=concept)
        node = self.term().latest.nodes[2]
        self.assertEqual((node.state, node.reason), ("accepted by LLM", None))

    def test_states_of_rules(self):
        self.log.decision(
            "rule",
            "supertype",
            True,
            concept=Ref(1, "A"),
            reason="attribute_match",
        )
        self.log.decision(
            "rule",
            "supertype",
            False,
            concept=Ref(1),
            reason="redundant_ancestor",
        )
        self.assertEqual(self.term().latest.nodes[1].state, history.PRUNED)
        self.assertEqual(self.view.name(1), "A")

    def test_attributes_and_their_values(self):
        attribute = Ref(10, "Site")

        def value(accepted, concept, parents, by="llm", **fields):
            self.log.decision(
                by,
                "value",
                accepted,
                attribute=attribute,
                concept=concept,
                parents=parents,
                **fields,
            )

        self.log.decision("llm", "attribute", True, attribute=attribute)
        value(True, Ref(11, "Limb"), [])
        # Declining to refine the value keeps it
        value(False, None, [11])
        term = self.term()
        self.assertEqual(term.latest.attributes[10].value, 11)

        value(False, Ref(11), None, by="rule", reason="out_of_range")
        self.view.update()
        self.assertIsNone(term.latest.attributes[10].value)

        value(False, None, [])
        self.view.update()
        self.assertEqual(term.latest.attributes, {})

    def test_attribute_without_values_is_dropped(self):
        attribute = Ref(10, "Site")
        self.log.decision("llm", "attribute", True, attribute=attribute)
        self.log.decision(
            "rule",
            "attribute",
            False,
            attribute=attribute,
            reason="no_values",
        )
        self.assertEqual(self.term().latest.attributes, {})

    def test_ends_of_an_attempt(self):
        self.log.asking("supertype", concept=Ref(2, "C"))
        self.log.stopped(cancelled=True)
        term = self.term()
        self.assertEqual(term.latest.status, history.STOPPED)
        self.assertIsNone(term.outcome)
        self.assertEqual(term.latest.nodes[2].state, history.CANDIDATE)

        self.log.failed("no")
        self.view.update()
        self.assertEqual(
            (term.outcome.status, term.outcome.error), ("failed", "no")
        )

        self.log.done([Ref(2, "C")], [Value(10, 11)])
        self.view.update()
        self.assertTrue(term.done)
        self.assertEqual([a.sctid for a in term.outcome.anchors], [2])
        self.assertEqual(term.outcome.attributes[10].value, 11)

    def test_resumed_history_starts_a_term_over(self):
        self.log.decision("llm", "supertype", True, concept=Ref(1, "A"))
        self.log.failed("no")
        with self.path.open("a", encoding="utf-8") as f:
            f.write('{"event": "run", "config": {"format": "SCG"}}\n')
        self.start()
        term = self.term()
        self.assertEqual(
            (term.latest.status, term.latest.nodes), (history.WAITING, {})
        )
        self.assertEqual(self.view.config, {"format": "SCG"})


class TestOutcomes(Recorded):
    """An attempt that does not finish takes no outcome away."""

    def failed_then(self, error="boom") -> history.TermState:
        """A failed term whose retry was stopped."""
        self.start().decision("llm", "supertype", True, concept=Ref(1, "A"))
        self.log.failed(error)
        self.start()
        self.log.stopped(cancelled=True)
        return self.term()

    def exported(self) -> dict:
        self.view.update()
        text = asyncio.run(export(self.view, "JSON", OutputParameters())).main
        return json.loads(text)

    def test_stopped_retry_of_a_failure_stays_failed(self):
        term = self.failed_then()
        self.assertTrue(term.failed)
        for running in (True, False):
            shown = term.shown(running)
            self.assertEqual(
                (shown.status, shown.error), (history.FAILED, "boom")
            )
        self.assertEqual(
            [f["term"] for f in self.exported()["failed"]], ["Term"]
        )

    def test_retry_under_way_is_shown_as_such(self):
        self.start()
        self.log.failed("boom")
        self.start()
        term = self.term()
        self.assertEqual(term.shown(running=True).status, history.WAITING)
        # Cut short by a crash, it has no end
        self.assertEqual(term.shown(running=False).error, "boom")
        self.assertTrue(term.failed)

    def test_stopped_retry_of_a_rejected_result_stays_rejected(self):
        self.start().done([], [])
        reject_terms(str(self.path), {"j"})
        self.start()
        self.log.stopped(cancelled=False)
        self.view = RunHistory.load(str(self.path))
        term = self.view.terms["j"]
        self.assertTrue(term.rejected)
        self.assertEqual(self.exported()["failed"][0]["error"], REJECTED)

    def test_term_that_never_had_an_outcome_is_stopped(self):
        self.start()
        self.log.stopped(cancelled=True)
        term = self.term()
        self.assertEqual(term.shown(running=False).status, history.STOPPED)
        self.assertFalse(term.done or term.failed)
        self.assertEqual(self.exported(), {"items": []})

    def test_export_makes_the_expression_the_run_would_write(self):
        # Ids that a set yields in the order they were put in
        portrait = SemanticPortrait("Term")
        portrait.ancestor_anchors = {9, 1}
        portrait.attributes = {20: 21, 10: 11}
        self.start().done(
            [Ref(1), Ref(9)], [Value(20, 21, "b", "c"), Value(10, 11, "a", "d")]
        )
        [item] = self.exported()["items"]
        self.assertEqual(item["scg"], "<<<1+9:20=21,10=11")
        self.assertEqual(item["scg"], portrait.to_scg())

    def test_decisions_of_one_attempt_of_every_term_are_counted(self):
        # The stopped retry is not the attempt that gave the outcome
        self.failed_then()
        self.log.decision("llm", "supertype", True, concept=Ref(1, "A"))
        # With no outcome, only the latest attempt counts
        for job, end in (("done", "done"), ("open", None), ("open", None)):
            log = self.start(job)
            log.decision("llm", "attribute", True, attribute=Ref(10))
            log.usage("llm", "attribute", "m", 3, 1, False)
            if end:
                log.done([], [])
        self.view.update()
        figures = statistics(self.view)
        self.assertEqual(
            figures.shares,
            [("attribute", 0, 0, 2), ("supertype", 0, 0, 1)],
        )
        # Requests are counted over all attempts
        self.assertEqual(figures.usage, [("m", "attribute", 3, 0, 9, 3)])

    def test_answers_of_all_attempts_are_replayed(self):
        answers = self.failed_then().answers({"llm"})
        self.assertIsNotNone(answers.take("supertype"))


class TestFollowing(Recorded):
    def test_changed_jobs_come_in_the_order_of_the_history(self):
        jobs = [str(number) for number in range(20)]
        for job in jobs:
            self.start(job)
        self.assertEqual(self.view.update(), jobs)

    def test_only_completed_lines_are_read_once(self):
        line = '{"event": "job", "job": "%s", "term": "T"}'
        self.assertEqual(self.view.update(), [])
        self.path.write_text(line % "a" + "\n" + (line % "b")[:9], "utf-8")
        self.assertEqual(self.view.update(), ["a"])
        with self.path.open("a", encoding="utf-8") as f:
            f.write((line % "b")[9:] + "\n")
        self.assertEqual(self.view.update(), ["b"])
        self.assertEqual(self.view.update(), [])


class TestWorkerEvents(HistoryCase):
    async def test_a_run_folds_into_its_result(self):
        snomed = FakeSnomed()

        async def primitive(sctids):
            concepts = await FakeSnomed.get_concepts(snomed, sctids)
            for concept in concepts.values():
                concept.defined = False
            return concepts

        snomed.get_concepts = primitive
        worker = make_worker(snomed, FakePrompter())
        worker.history = History(str(self.path), "job", rules=True)
        await worker._run(lambda w: None)

        kinds = [(e["event"], e.get("question")) for e in self.events()]
        for question in ("supertype", "attribute", "value"):
            asked = kinds.index(("asking", question))
            self.assertIn(("decision", question), kinds[asked:])

        term = RunHistory.load(str(self.path)).terms["job"].latest
        self.assertEqual(
            {sctid: node.state for sctid, node in term.nodes.items()},
            dict.fromkeys((FINDING, DISEASE, LEAF), history.ACCEPTED_LLM),
        )
        self.assertEqual(term.nodes[LEAF].parents, {DISEASE})
        self.assertEqual(
            {a: v.value for a, v in term.attributes.items()},
            worker.portrait.attributes,
        )
        self.assertIn(BASE_ATTR, term.attributes)


if __name__ == "__main__":
    unittest.main()
