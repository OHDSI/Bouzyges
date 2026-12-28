"""What the run screen makes of a history."""

import json
import tempfile
import unittest
from pathlib import Path

from bouzyges import run_view
from bouzyges.history import HistoryTail, History, concept_ref, read_history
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


def decision(by, question, accepted, job="j", **fields) -> dict:
    return {
        "event": "decision",
        "job": job,
        "by": by,
        "question": question,
        "accepted": accepted,
        **fields,
    }


def event(kind, job="j", **fields) -> dict:
    return {"event": kind, "job": job, **fields}


class TestRunView(unittest.TestCase):
    def view(self, *events) -> run_view.RunView:
        view = run_view.RunView()
        view.apply([event("job", term="Term"), *events])
        return view

    def test_candidate_is_asked_about_and_decided(self):
        view = self.view(
            event(
                "candidates",
                concepts=[concept_ref(2, "Child") | {"parents": [1]}],
            )
        )
        term = view.terms["j"]
        self.assertEqual(term.status, run_view.RUNNING)
        self.assertEqual(term.nodes[2].state, run_view.CANDIDATE)

        view.apply(
            [event("asking", question="supertype", concept=concept_ref(2, "C"))]
        )
        self.assertEqual(term.nodes[2].state, run_view.ASKING)
        self.assertEqual(term.step, "Asking about C")

        view.apply(
            [decision("llm", "supertype", False, concept=concept_ref(2, "C"))]
        )
        self.assertEqual(term.nodes[2].state, run_view.REJECTED_LLM)
        self.assertEqual(term.nodes[2].parents, {1})

    def test_latest_decision_wins(self):
        concept = concept_ref(2, "Child")
        view = self.view(
            decision(
                "rule",
                "supertype",
                False,
                concept=concept,
                reason="attribute_mismatch",
            ),
            decision("llm", "supertype", True, concept=concept),
        )
        node = view.terms["j"].nodes[2]
        self.assertEqual((node.state, node.reason), ("accepted by LLM", None))

    def test_states_of_rules(self):
        view = self.view(
            decision(
                "rule",
                "supertype",
                True,
                concept=concept_ref(1, "A"),
                reason="attribute_match",
            ),
            decision(
                "rule",
                "supertype",
                False,
                concept={"id": 1},
                reason="redundant_ancestor",
            ),
        )
        term = view.terms["j"]
        self.assertEqual(term.nodes[1].state, run_view.PRUNED)
        self.assertEqual(view.name(1), "A")

    def test_attributes_and_their_values(self):
        attribute = concept_ref(10, "Site")
        view = self.view(
            decision("llm", "attribute", True, attribute=attribute),
            decision(
                "llm",
                "value",
                True,
                attribute=attribute,
                concept=concept_ref(11, "Limb"),
                parents=[],
            ),
            # Declining to refine the value keeps it
            decision(
                "llm",
                "value",
                False,
                attribute=attribute,
                concept=None,
                parents=[11],
            ),
        )
        term = view.terms["j"]
        self.assertEqual(term.attributes[10].value, 11)

        out = decision(
            "rule",
            "value",
            False,
            attribute=attribute,
            concept={"id": 11},
            reason="out_of_range",
        )
        view.apply([out])
        self.assertIsNone(term.attributes[10].value)

        view.apply(
            [
                decision(
                    "llm",
                    "value",
                    False,
                    attribute=attribute,
                    concept=None,
                    parents=[],
                )
            ]
        )
        self.assertEqual(term.attributes, {})

    def test_attribute_without_values_is_dropped(self):
        attribute = concept_ref(10, "Site")
        view = self.view(
            decision("llm", "attribute", True, attribute=attribute),
            decision(
                "rule",
                "attribute",
                False,
                attribute=attribute,
                reason="no_values",
            ),
        )
        self.assertEqual(view.terms["j"].attributes, {})

    def test_ends_of_a_term(self):
        concept = concept_ref(2, "C")
        asking = event("asking", question="supertype", concept=concept)
        view = self.view(asking, event("stopped", reason="cancelled"))
        term = view.terms["j"]
        self.assertEqual(term.status, run_view.STOPPED)
        self.assertEqual(term.nodes[2].state, run_view.CANDIDATE)

        view.apply([event("failed", error="no")])
        self.assertEqual((term.status, term.error), ("failed", "no"))

        view.apply(
            [
                event(
                    "done",
                    anchors=[concept],
                    attributes=[{"attribute": 10, "value": 11}],
                    scg="=== 2",
                )
            ]
        )
        self.assertEqual((term.status, term.anchors), ("done", [2]))
        self.assertEqual(term.attributes[10].value, 11)

    def test_resumed_history_starts_a_term_over(self):
        view = self.view(
            decision("llm", "supertype", True, concept=concept_ref(1, "A")),
            event("failed", error="no"),
            {"event": "run", "config": {"format": "SCG"}},
            event("job", term="Term"),
        )
        term = view.terms["j"]
        self.assertEqual((term.status, term.nodes), (run_view.WAITING, {}))
        self.assertEqual(view.config, {"format": "SCG"})

    def test_changed_jobs_come_in_the_order_of_the_history(self):
        jobs = [str(number) for number in range(20)]
        view = run_view.RunView()
        changed = view.apply(event("job", job, term=job) for job in jobs)
        self.assertEqual(changed, jobs)


class TestTail(unittest.TestCase):
    def test_only_completed_lines_are_read_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.jsonl"
            tail = HistoryTail(str(path))
            self.assertEqual(tail.read(), [])
            path.write_text('{"a": 1}\n{"b"', encoding="utf-8")
            self.assertEqual(tail.read(), [{"a": 1}])
            with path.open("a", encoding="utf-8") as f:
                f.write(": 2}\n")
            self.assertEqual(tail.read(), [{"b": 2}])
            self.assertEqual(tail.read(), [])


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

        events = read_history(str(self.path))
        kinds = [(e["event"], e.get("question")) for e in events]
        for question in ("supertype", "attribute", "value"):
            asked = kinds.index(("asking", question))
            self.assertIn(("decision", question), kinds[asked:])

        view = run_view.RunView()
        view.apply(json.loads(json.dumps(events)))
        term = view.terms["job"]
        self.assertEqual(
            {sctid: node.state for sctid, node in term.nodes.items()},
            dict.fromkeys((FINDING, DISEASE, LEAF), run_view.ACCEPTED_LLM),
        )
        self.assertEqual(term.nodes[LEAF].parents, {DISEASE})
        self.assertEqual(
            {a: v.value for a, v in term.attributes.items()},
            worker.portrait.attributes,
        )
        self.assertIn(BASE_ATTR, term.attributes)


if __name__ == "__main__":
    unittest.main()
