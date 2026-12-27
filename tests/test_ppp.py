import asyncio
import unittest

from bouzyges.models import Concept
from bouzyges.snomed import SnomedAPI
from bouzyges.utils.types import SCTID, SCTDescription


def concept(sctid: int, defined: bool, parents: tuple[int, ...]) -> Concept:
    return Concept(
        sctid=SCTID(sctid),
        pt=SCTDescription(str(sctid)),
        fsn=SCTDescription(str(sctid)),
        groups=frozenset(),
        ungrouped=frozenset(),
        defined=defined,
        parents=frozenset(SCTID(p) for p in parents),
    )


# 1 (primitive root)
# 2 (defined, parent 1)
# 3 (primitive, parent 1)
# 4 (defined, parents 2 and 3)
# 5 (any status, parent 4)
HIERARCHY = {
    c.sctid: c
    for c in (
        concept(1, False, ()),
        concept(2, True, (1,)),
        concept(3, False, (1,)),
        concept(4, True, (2, 3)),
        concept(5, False, (4,)),
        concept(6, True, (4,)),
    )
}


class FakeBackend(SnomedAPI):
    """Serves concepts from memory and counts lookups."""

    def __init__(self) -> None:
        super().__init__("http://unused/")
        self.lookups: list[SCTID] = []
        self.descendant_checks: list[tuple[SCTID, SCTID]] = []

    async def ping(self) -> bool:
        return True

    async def get_mrcm_entries(self):
        return []

    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        self.lookups.append(sctid)
        return HIERARCHY[sctid]

    async def _fetch_concepts(self, sctids) -> dict[SCTID, Concept]:
        self.lookups.extend(sctids)
        return {sctid: HIERARCHY[sctid] for sctid in sctids}

    async def get_concept_children(self, parent, require_property=None):
        return {
            c.sctid: c.pt for c in HIERARCHY.values() if parent in c.parents
        }

    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        self.descendant_checks.append((child, parent))
        seen, todo = set(), [child]
        while todo:
            for p in HIERARCHY[todo.pop()].parents:
                if p == parent:
                    return True
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return False

    async def _filter_descendants(self, candidates, parents):
        return {
            c
            for c in candidates
            if any([await self._is_descendant_of(c, p) for p in parents])
        }

    async def get_attribute_suggestions(self, parent_ids):
        return {}


class TestPPP(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = FakeBackend()

    async def test_primitive_parent_is_ppp(self) -> None:
        self.assertEqual(await self.api.get_concept_ppp(SCTID(3)), {SCTID(1)})

    async def test_climbs_through_defined_parents(self) -> None:
        # 4 is defined with parents 2 (defined) and 3 (primitive)
        self.assertEqual(
            await self.api.get_concept_ppp(SCTID(4)),
            {SCTID(1), SCTID(3)},
        )

    async def test_own_status_is_irrelevant(self) -> None:
        # 5 is primitive, 6 is defined; both hang under 4
        # 4 is defined, so both resolve through it
        expected = {SCTID(1), SCTID(3)}
        self.assertEqual(await self.api.get_concept_ppp(SCTID(5)), expected)
        self.assertEqual(await self.api.get_concept_ppp(SCTID(6)), expected)

    async def test_descendants_reuse_cached_ancestor(self) -> None:
        await self.api.get_concept_ppp(SCTID(4))
        self.api.lookups.clear()

        await self.api.get_concept_ppp(SCTID(5))

        # Only 5 itself is fetched; 4 is cached and 4 and 2 are not walked again
        self.assertEqual(self.api.lookups, [SCTID(5)])

    async def test_concurrent_requests_share_one_walk(self) -> None:
        await asyncio.gather(
            self.api.get_concept_ppp(SCTID(4)),
            self.api.get_concept_ppp(SCTID(4)),
        )
        self.assertEqual(self.api.lookups.count(SCTID(4)), 1)

    async def test_result_is_a_copy(self) -> None:
        first = await self.api.get_concept_ppp(SCTID(3))
        first.add(SCTID(999))
        self.assertEqual(await self.api.get_concept_ppp(SCTID(3)), {SCTID(1)})


if __name__ == "__main__":
    unittest.main()


class TestSharedLogic(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = FakeBackend()

    async def test_concepts_are_cached(self) -> None:
        await self.api.get_concept(SCTID(3))
        await self.api.get_concept(SCTID(3))
        got = await self.api.get_concepts([SCTID(3), SCTID(4)])
        self.assertEqual(set(got), {SCTID(3), SCTID(4)})
        self.assertEqual(self.api.lookups, [SCTID(3), SCTID(4)])

    async def test_descendant_checks_are_cached(self) -> None:
        self.assertTrue(
            await self.api.is_concept_descendant_of(SCTID(5), SCTID(1))
        )
        self.assertTrue(
            await self.api.is_concept_descendant_of(SCTID(5), SCTID(1))
        )
        self.assertEqual(len(self.api.descendant_checks), 1)
        self.assertTrue(
            await self.api.is_concept_descendant_of(SCTID(1), SCTID(1))
        )
        self.assertFalse(
            await self.api.is_concept_descendant_of(SCTID(1), SCTID(1), False)
        )

    async def test_filter_bad_descendants(self) -> None:
        kept = await self.api.filter_bad_descendants(
            {SCTID(2), SCTID(3), SCTID(5), SCTID(6)}, {SCTID(4), SCTID(2)}
        )
        # 4 is parent of 5 and 6; 2 itself is a bad parent
        self.assertEqual(kept, {SCTID(3)})
        self.assertEqual(
            await self.api.filter_bad_descendants({SCTID(3)}, set()), {SCTID(3)}
        )

    async def test_ppp_hook_can_be_overridden(self) -> None:
        class Overriding(FakeBackend):
            async def _ppp_direct(self, concept):
                return {SCTID(42)}

        self.assertEqual(
            await Overriding().get_concept_ppp(SCTID(5)), {SCTID(42)}
        )
