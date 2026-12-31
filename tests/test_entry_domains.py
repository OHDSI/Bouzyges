"""Where terms start from: the setting, its check and the window's list."""

import asyncio
import dataclasses
import unittest

from fakes import HierarchyBackend, make_concept
from gui_support import WindowTest
from test_worker_attribute_refresh import FINDING, FakeSnomed, make_worker

from bouzyges.parameters import PARAMS, SnomedParameters
from bouzyges.snomed.base import SnomedAPI
from bouzyges.utils.constants.sctid import DRUG_DOMAINS
from bouzyges.utils.exceptions import BouzygesError, SnomedAPIError
from bouzyges.utils.types import SCTID

TOP, SUB, OTHER, RETIRED = map(SCTID, (100001, 100002, 100003, 100004))


class Backend(HierarchyBackend):
    async def _fetch_concept(self, sctid):
        if sctid not in self.hierarchy:
            raise SnomedAPIError("unknown")
        return self.hierarchy[sctid]


def backend() -> SnomedAPI:
    return Backend(
        [
            make_concept(TOP),
            make_concept(SUB, parents=[TOP]),
            make_concept(OTHER),
            dataclasses.replace(make_concept(RETIRED), active=False),
        ]
    )


class TestSetting(unittest.TestCase):
    def test_repeats_and_an_empty_list_are_refused(self):
        with self.assertRaisesRegex(ValueError, "more than once: 2"):
            SnomedParameters(entry_domain_sctid=[2, 1, 2])
        with self.assertRaises(ValueError):
            SnomedParameters(entry_domain_sctid=[])


class TestLoading(unittest.IsolatedAsyncioTestCase):
    async def test_loaded_in_a_stable_order(self):
        api = backend()
        await api.load_entry_domains([OTHER, TOP])
        self.assertEqual([c.sctid for c in api.entry_domains], [TOP, OTHER])

    async def test_unusable_sctids_are_all_named(self):
        with self.assertRaisesRegex(
            BouzygesError, "100004: Inactive concept.*999999: Not an active"
        ):
            await backend().load_entry_domains([TOP, RETIRED, 999999])

    async def test_subtype_among_them_is_warned_about(self):
        with self.assertLogs("Bouzyges", "WARNING") as logs:
            await backend().load_entry_domains([TOP, SUB])
        self.assertIn(f"({SUB}) is a subtype of", "".join(logs.output))


class TestDrugDomainWarning(unittest.IsolatedAsyncioTestCase):
    async def test_entry_under_or_above_a_drug_domain_is_warned_about(self):
        product, package = map(SCTID, DRUG_DOMAINS)
        drug = SCTID(100005)
        api = Backend(
            [
                make_concept(TOP),
                make_concept(product, parents=[TOP]),
                make_concept(package, parents=[product]),
                make_concept(drug, parents=[product]),
                make_concept(OTHER),
            ]
        )
        for sctid, warned in ((drug, 1), (TOP, 1), (OTHER, 0)):
            found, _ = await api.find_entry_domains([sctid])
            warnings = await api.entry_domain_warnings(found.values())
            self.assertEqual(len(warnings), warned, sctid)


class TestSingleDomain(unittest.IsolatedAsyncioTestCase):
    async def test_used_without_asking(self):
        snomed = FakeSnomed()
        snomed.entry_domains = snomed.entry_domains[:1]
        worker = make_worker(snomed, None)  # No prompter to ask
        await worker.initialize_supertypes()
        self.assertEqual(worker.portrait.ancestor_anchors, {FINDING})


class TestList(WindowTest):
    def setUp(self) -> None:
        super().setUp()
        self.window = self.open_window()
        self.page = self.window.snomed
        self.list = self.page.entry_domains
        self.api = backend()

        async def look_up(sctids):
            found, problems = await self.api.find_entry_domains(sctids)
            warnings = await self.api.entry_domain_warnings(found.values())
            return found, problems, warnings

        self.list.look_up = look_up

    def type_(self, *sctids: int) -> None:
        while len(self.list.rows) < len(sctids):
            self.list.add_button.click()
        for row, sctid in zip(self.list.rows, sctids):
            row.edit.setText(str(sctid))

    def terms(self) -> list[str]:
        return [row.term.text() for row in self.list.rows]

    def test_rows_edit_the_setting(self):
        self.type_(TOP, OTHER, SUB)
        self.assertEqual(PARAMS.snomed.entry_domain_sctid, [TOP, OTHER, SUB])
        self.list.rows[1].remove.click()
        self.assertEqual(PARAMS.snomed.entry_domain_sctid, [TOP, SUB])

    def test_last_row_stays_and_a_blank_one_stops_the_run(self):
        self.list.rows[1].remove.click()
        self.assertFalse(self.list.rows[0].remove.isEnabled())
        self.assertEqual(self.page.problems(), [])
        self.list.add_button.click()
        self.assertIn("empty SCTID", " ".join(self.page.problems()))

    def test_repeated_sctid_stops_the_run(self):
        self.type_(TOP, TOP)
        self.assertIn(f"more than once: {TOP}", " ".join(self.page.problems()))
        self.window.refresh()
        self.assertFalse(self.window.review.run_button.isEnabled())

    def test_verify_shows_terms_beside_the_fields(self):
        self.type_(TOP, SUB)
        asyncio.run(self.list.verification.run())
        self.assertEqual(
            self.terms(), [self.api.hierarchy[c].pt for c in (TOP, SUB)]
        )
        self.assertIn("is a subtype", self.list.verification.status.text())

    def test_verify_says_what_is_wrong_and_edits_clear_it(self):
        self.type_(TOP, RETIRED)
        asyncio.run(self.list.verification.run())
        self.assertEqual(self.terms()[1], "Inactive concept")
        self.assertIn(
            "Verification failed", self.list.verification.status.text()
        )
        self.type_(TOP, OTHER)
        self.assertEqual(self.terms(), ["", ""])
        self.assertEqual(self.list.verification.status.text(), "")


if __name__ == "__main__":
    unittest.main()
