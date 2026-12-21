import json
import unittest
from pathlib import Path
from urllib.parse import parse_qs

import httpx2

from models import Cardinality
from snomed import HermesAPI
from snomed.hermes import attribute_constraints_from_json
from utils.exceptions import SnowstormRequestError
from utils.types import SCTID

FIXTURES = Path(__file__).parent / "fixtures" / "hermes"


def fixture(name: str):
    return json.loads((FIXTURES / name).read_text())


class FakeHermes:
    """Answers Hermes routes from fixtures; records requests."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path.removeprefix("/v1/snomed/")
        query = parse_qs(request.url.query.decode())
        match path:
            case "status":
                body = {"version": "1.4", "releases": ["20261201"]}
            case "concepts/73211009/extended":
                body = fixture("extended_73211009.json")
            case "concepts/73211009/properties":
                body = fixture("properties_73211009.json")
            case "concepts/404684003/preferred":
                body = fixture("preferred_404684003.json")
            case "mrcm-domains":
                body = fixture("mrcm_domains.json")
            case "mrcm-domain-attributes":
                body = fixture("mrcm_domain_attributes.json")
            case "expand" if query["ecl"] == ["<!73211009"]:
                body = fixture("expand_children_73211009.json")
            case "intersect":
                # Only 44054006 descends from 73211009
                body = [
                    c
                    for c in map(int, query["conceptId"])
                    if c == 44054006 and query["ecl"] == ["<73211009"]
                ]
            case _:
                return httpx2.Response(404, text="Not Found")
        return httpx2.Response(200, json=body)


class TestHermesAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = FakeHermes()
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self.server))
        self.api = HermesAPI("http://hermes.test:8090", client)

    async def asyncTearDown(self) -> None:
        await self.api.async_client.aclose()

    async def test_ping(self) -> None:
        self.assertTrue(await self.api.ping())

    async def test_concept(self) -> None:
        concept = await self.api.get_concept(SCTID(73211009))
        self.assertEqual(concept.pt, "Diabetes mellitus")
        self.assertEqual(concept.fsn, "Diabetes mellitus (disorder)")
        self.assertFalse(concept.defined)
        self.assertEqual(concept.parents, {SCTID(126877002), SCTID(362969004)})
        # Is a is not an attribute; group 1 holds the only relationship
        self.assertEqual(concept.ungrouped, frozenset())
        (group,) = concept.groups
        (rel,) = group.relationships
        self.assertEqual((rel.attribute, rel.value), (363698007, 113331007))

    async def test_concept_is_cached(self) -> None:
        await self.api.get_concept(SCTID(73211009))
        n = len(self.server.requests)
        await self.api.get_concepts([SCTID(73211009)])
        self.assertEqual(len(self.server.requests), n)

    async def test_unknown_concepts_are_left_out(self) -> None:
        got = await self.api.get_concepts([SCTID(73211009), SCTID(1)])
        self.assertEqual(set(got), {SCTID(73211009)})

    async def test_unknown_concept_raises(self) -> None:
        with self.assertRaises(SnowstormRequestError):
            await self.api.get_concept(SCTID(1))

    async def test_children_use_preferred_terms_once(self) -> None:
        children = await self.api.get_concept_children(SCTID(73211009))
        self.assertEqual(set(children), {SCTID(199223000), SCTID(123763000)})
        self.assertEqual(children[SCTID(123763000)], "Houssay's syndrome")
        with self.assertRaises(NotImplementedError):
            await self.api.get_concept_children(
                SCTID(73211009), {"definitionStatus": "PRIMITIVE"}
            )

    async def test_descendant_checks(self) -> None:
        self.assertTrue(
            await self.api.is_concept_descendant_of(
                SCTID(44054006), SCTID(73211009)
            )
        )
        self.assertFalse(
            await self.api.is_concept_descendant_of(
                SCTID(22298006), SCTID(73211009)
            )
        )

    async def test_filter_bad_descendants(self) -> None:
        kept = await self.api.filter_bad_descendants(
            {SCTID(44054006), SCTID(22298006)}, {SCTID(73211009)}
        )
        self.assertEqual(kept, {SCTID(22298006)})

    async def test_mrcm_entries_are_whitelisted(self) -> None:
        entries = await self.api.get_mrcm_entries()
        # Basic dose form is not a whitelisted supertype
        (entry,) = entries
        self.assertEqual(entry.sctid, 404684003)
        self.assertEqual(entry.term, "Clinical finding")
        self.assertIsNone(entry.parent_domain)
        self.assertIsNone(entry.proximal_primitive_refinement)
        self.assertEqual(entry.guide_link, "http://example.invalid/guide")

    async def test_attribute_suggestions_request(self) -> None:
        await self.api.get_attribute_suggestions([SCTID(1), SCTID(2)])
        (request,) = [
            r
            for r in self.server.requests
            if "mrcm-domain-attributes" in r.url.path
        ]
        query = parse_qs(request.url.query.decode())
        self.assertEqual(query["parentId"], ["1", "2"])
        self.assertEqual(query["proximalPrimitiveModeling"], ["true"])

    async def test_attribute_suggestions(self) -> None:
        got = await self.api.get_attribute_suggestions([SCTID(404684003)])
        constraints = got[SCTID(42752001)]
        self.assertEqual(constraints.pt, "Due to")
        (domain,) = constraints.attribute_domain
        self.assertEqual(domain.domain_id, 404684003)
        self.assertEqual(domain.cardinality, Cardinality(0, None))
        self.assertEqual(domain.in_group_cardinality, Cardinality(0, 1))
        (range_,) = constraints.attribute_range
        self.assertEqual(range_.contentType, "ALL")


class TestAttributeAdapter(unittest.TestCase):
    def test_early_route_shape(self) -> None:
        item = fixture("mrcm_domain_attributes_early.json")[0]
        constraints = attribute_constraints_from_json(item)
        self.assertEqual(constraints.sctid, 419066007)
        self.assertEqual(constraints.pt, "Finding informer")
        (domain,) = constraints.attribute_domain
        self.assertTrue(domain.grouped)
        self.assertEqual(domain.cardinality, Cardinality(0, None))
        self.assertEqual(domain.in_group_cardinality, Cardinality(0, 1))
        (range_,) = constraints.attribute_range
        self.assertEqual(range_.contentType, "ALL")


if __name__ == "__main__":
    unittest.main()
