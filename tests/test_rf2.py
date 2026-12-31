"""The backend that reads an RF2 Snapshot, on an invented release."""

import datetime
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bouzyges.models import (
    AttributeGroup,
    AttributeRelationship,
    Cardinality,
    SemanticPortrait,
)
from bouzyges.snomed import AVAILABLE_SCHEMAS, RF2API
from bouzyges.snomed.rf2_release import RF2Error
from bouzyges.utils.types import SCTID

from tests import rf2_fixture as fx

HAVE_RUSTWORKX = True
try:
    import rustworkx  # noqa: F401
except ImportError:  # pragma: no cover
    HAVE_RUSTWORKX = False

SITE_RANGES = {fx.rc(fx.BODY), fx.rc(fx.LUNG)}


def rel(attribute: int, value: int) -> AttributeRelationship:
    return AttributeRelationship(SCTID(attribute), SCTID(value))


class ReleaseCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.snapshot = fx.write_release(Path(directory.name))

    async def load(self, url: str | None = None) -> RF2API:
        api = await RF2API.init(url or str(self.snapshot), mock.Mock())
        assert isinstance(api, RF2API)
        return api

    def file(self, pattern: str) -> Path:
        (path,) = self.snapshot.glob(pattern)
        return path


@unittest.skipUnless(HAVE_RUSTWORKX, "the 'rf2' extra is not installed")
class TestContent(ReleaseCase):
    async def asyncSetUp(self) -> None:
        self.api = await self.load()

    def test_is_selectable(self):
        self.assertIs(AVAILABLE_SCHEMAS["rf2"], RF2API)

    async def test_release_date_is_that_of_the_core_module(self):
        self.assertIsNone(await self.api.get_release_date())

        core = "900000000000207008"
        path = self.file("Terminology/sct2_Concept_Snapshot_*.txt")
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        rows = [row.split("\t") for row in rows]
        # effectiveTime, active and moduleId; the last concept is inactive
        rows[0][1:4] = "20240101", "1", core
        rows[-1][1:4] = "20250201", "0", core  # a retirement counts
        rows[1][1:4] = "20260301", "1", "1"  # another module does not
        lines = [header, *map("\t".join, rows)]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        api = await self.load()
        self.assertEqual(
            await api.get_release_date(), datetime.date(2025, 2, 1)
        )

    async def test_mrcm_entries_of_the_whitelisted_supertypes(self):
        self.assertEqual(
            [(e.sctid, e.term) for e in self.api.mrcm_entries],
            [(fx.PROCEDURE, "Action (thing)"), (fx.FINDING, "Sign (thing)")],
        )
        self.assertEqual(
            self.api.mrcm_entries[1].domain_constraint, fx.rc(fx.FINDING)
        )

    async def test_concept_has_us_terms_groups_and_parents(self):
        concept = await self.api.get_concept(SCTID(fx.RARE_LUNG_DISORDER))
        self.assertEqual(concept.pt, "Odd bellows illness (thing)")
        self.assertEqual(concept.fsn, "Odd bellows illness (thing)")
        self.assertTrue(concept.defined)
        self.assertEqual(concept.parents, {fx.LUNG_DISORDER})
        self.assertEqual(
            concept.groups,
            {
                AttributeGroup(
                    frozenset(
                        {
                            rel(fx.SITE, fx.LEFT_LUNG),
                            rel(fx.MORPHOLOGY, fx.SWELLING),
                        }
                    )
                )
            },
        )
        self.assertEqual(concept.ungrouped, {rel(fx.SIDE, fx.LEFT)})

    async def test_inactive_relationships_are_ignored(self):
        concept = await self.api.get_concept(SCTID(fx.DISORDER))
        self.assertFalse(concept.ungrouped)
        lung = await self.api.get_concept(SCTID(fx.LUNG_DISORDER))
        self.assertEqual(lung.parents, {fx.DISORDER})

    async def test_inactive_and_unknown_concepts(self):
        for sctid in fx.RETIRED, 5:
            with self.assertRaises(RF2Error):
                await self.api.get_concept(SCTID(sctid))
        found = await self.api.get_concepts(
            map(SCTID, (fx.LUNG, fx.RETIRED, 5))
        )
        self.assertEqual(set(found), {fx.LUNG})

    async def test_children(self):
        children = await self.api.get_concept_children(SCTID(fx.ROOT))
        self.assertEqual(list(children), sorted(children))
        self.assertEqual(children[SCTID(fx.FINDING)], "Sign (thing)")
        self.assertNotIn(fx.RETIRED, children)
        self.assertEqual(
            await self.api.get_concept_children(SCTID(fx.LEFT_LUNG)), {}
        )
        self.assertEqual(await self.api.get_concept_children(SCTID(5)), {})
        with self.assertRaises(NotImplementedError):
            await self.api.get_concept_children(SCTID(fx.ROOT), {"a": 1})

    async def test_subsumption(self):
        check = self.api.is_concept_descendant_of
        rare, finding = SCTID(fx.RARE_LUNG_DISORDER), SCTID(fx.FINDING)
        self.assertTrue(await check(rare, finding))
        self.assertFalse(await check(finding, rare))
        self.assertTrue(await check(rare, rare))
        self.assertFalse(await check(rare, rare, self_is_parent=False))
        self.assertFalse(await check(rare, SCTID(fx.PROCEDURE)))
        self.assertFalse(await check(SCTID(5), finding))
        self.assertFalse(await check(finding, SCTID(5)))

    async def test_filtering_of_bad_descendants(self):
        children = map(SCTID, (fx.LUNG_DISORDER, fx.SCAN, fx.LUNG))
        left = await self.api.filter_bad_descendants(
            children, {SCTID(fx.DISORDER), SCTID(fx.BODY), SCTID(5)}
        )
        self.assertEqual(left, {fx.SCAN})

    async def test_proximal_primitive_parents(self):
        ppp = await self.api.get_concept_ppp(SCTID(fx.RARE_LUNG_DISORDER))
        self.assertEqual(ppp, {fx.DISORDER})

    async def suggest(self, *parents: int):
        return await self.api.get_attribute_suggestions(map(SCTID, parents))

    async def test_suggestions_by_hierarchy(self):
        suggestions = await self.suggest(fx.LUNG_DISORDER)
        # Neither 'Is a' nor the inactive attribute
        self.assertEqual(list(suggestions), [fx.SITE, fx.MORPHOLOGY])
        site = suggestions[SCTID(fx.SITE)]
        self.assertEqual(site.pt, "Place (thing)")
        (domain,) = site.attribute_domain
        self.assertEqual(domain.domain_id, fx.FINDING)
        self.assertIs(domain.grouped, True)  # The latest item
        self.assertEqual(domain.cardinality, Cardinality(0, None))
        self.assertEqual(domain.in_group_cardinality, Cardinality(0, 1))
        # Latest per content type, no post-coordination ranges
        self.assertEqual(
            {(r.contentType, r.range_constraint) for r in site.attribute_range},
            {("ALL", fx.rc(fx.BODY)), ("PRECOORDINATED", fx.rc(fx.LUNG))},
        )

    async def test_suggestions_include_the_domain_concept_itself(self):
        self.assertEqual(
            list(await self.suggest(fx.PROCEDURE)), [fx.SITE]
        )  # MORPHOLOGY is inactive there, SIDE is post-coordination only

    async def test_suggestions_by_reference_set_membership(self):
        side = (await self.suggest(fx.LEFT_LUNG))[SCTID(fx.SIDE)]
        self.assertEqual(
            [r.range_constraint for r in side.attribute_range], [fx.rc(fx.LEFT)]
        )
        # An inactive membership does not count
        self.assertEqual(await self.suggest(fx.BODY), {})

    async def test_suggestions_for_several_parents(self):
        suggestions = await self.suggest(fx.SCAN, fx.LUNG, fx.DISORDER)
        self.assertEqual(list(suggestions), [fx.SITE, fx.MORPHOLOGY, fx.SIDE])
        domains = suggestions[SCTID(fx.SITE)].attribute_domain
        self.assertEqual(
            {d.domain_id for d in domains}, {fx.FINDING, fx.PROCEDURE}
        )
        self.assertEqual(await self.suggest(5), {})

    async def test_values_of_a_suggested_attribute(self):
        portrait = SemanticPortrait("something")
        portrait.relevant_constraints.update(await self.suggest(fx.DISORDER))
        self.assertEqual(
            await self.api.get_attribute_values(portrait, SCTID(fx.SITE)),
            {fx.LUNG: "Bellows"},
        )

    async def test_same_results_after_a_reload(self):
        again = await self.load()
        parents = fx.SCAN, fx.LUNG, fx.DISORDER
        first = await self.suggest(*parents)
        second = await again.get_attribute_suggestions(map(SCTID, parents))
        self.assertEqual(list(first.items()), list(second.items()))
        self.assertEqual(self.api.mrcm_entries, again.mrcm_entries)
        sctids = list(map(SCTID, fx.CONCEPTS))
        self.assertEqual(
            await self.api.get_concepts(sctids),
            await again.get_concepts(sctids),
        )


class TestErrors(ReleaseCase):
    async def assert_fails(self, message: str, url: str | None = None):
        with self.assertRaisesRegex(RF2Error, message):
            await self.load(url)

    async def test_without_the_extra(self):
        with mock.patch.dict(sys.modules, {"rustworkx": None}):
            await self.assert_fails("uv sync --extra rf2")

    async def test_no_path(self):
        await self.assert_fails(r"snomed\.url", " ")


@unittest.skipUnless(HAVE_RUSTWORKX, "the 'rf2' extra is not installed")
class TestBrokenRelease(ReleaseCase):
    async def assert_fails(self, message: str, url: str | None = None):
        with self.assertRaisesRegex(RF2Error, message):
            await self.load(url)

    def replace(self, pattern: str, old: str, new: str) -> None:
        path = self.file(pattern)
        content = path.read_bytes()
        self.assertIn(old.encode(), content)
        path.write_bytes(content.replace(old.encode(), new.encode(), 1))

    async def test_not_a_directory(self):
        await self.assert_fails("Not a directory", str(self.snapshot / "no"))

    async def test_missing_file(self):
        self.file("Refset/Content/*").unlink()
        await self.assert_fails("SimpleSnapshot.*found: none")

    async def test_two_files_of_a_kind(self):
        path = self.file("Terminology/sct2_Concept_*")
        shutil.copy(path, path.with_name("sct2_Concept_Snapshot_X_1.txt"))
        await self.assert_fails("exactly one file")

    async def test_unreadable_file(self):
        path = self.file("Terminology/sct2_Concept_*")
        path.unlink()
        path.mkdir()
        await self.assert_fails("Could not read .*sct2_Concept")

    async def test_missing_column(self):
        self.replace("Terminology/sct2_Concept_*", "definitionStatusId", "x")
        await self.assert_fails("missing column.*definitionStatusId")

    async def test_short_row(self):
        path = self.file("Terminology/sct2_Relationship_*")
        with path.open("ab") as file:
            file.write(b"1\t2\r\n")
        await self.assert_fails(
            "sct2_Relationship.*, line .*expected 10 columns, got 2"
        )

    async def test_bad_number(self):
        self.replace("Terminology/sct2_Concept_*", str(fx.ROOT), "banana")
        await self.assert_fails("sct2_Concept.*, line 2: .*banana")

    async def test_bad_encoding(self):
        path = self.file("Terminology/sct2_Description_*")
        path.write_bytes(path.read_bytes() + b"\xff\r\n")
        await self.assert_fails("Could not parse .*sct2_Description")

    async def test_unsupported_domain_constraint(self):
        path = self.file("Refset/Metadata/*MRCMDomain*")
        old, new = f"<< {fx.FINDING} ", f"< {fx.FINDING} "
        path.write_bytes(path.read_bytes().replace(old.encode(), new.encode()))
        await self.assert_fails("Unsupported MRCM domain constraint")

    async def test_compound_domain_constraint(self):
        both = fx.rc(fx.FINDING, fx.PROCEDURE)
        self.replace(
            "Refset/Metadata/*MRCMDomain*",
            f"\t\t{fx.rc(fx.PROCEDURE)}",
            f"\t\t{both}",
        )
        await self.assert_fails("Unsupported MRCM domain constraint")

    async def test_concept_without_a_preferred_term(self):
        path = self.file("Refset/Language/*")
        lines = path.read_bytes().split(b"\r\n")
        path.write_bytes(b"\r\n".join(lines[:1]) + b"\r\n")
        await self.assert_fails("No en-US preferred term")


if __name__ == "__main__":
    unittest.main()
