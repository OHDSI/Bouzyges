import json
import unittest
from pathlib import Path
from urllib.parse import parse_qs

import httpx2

from bouzyges.models import Cardinality
from bouzyges.snomed import HermesAPI
from bouzyges.snomed.hermes import attribute_constraints_from_json
from bouzyges.utils.exceptions import SnomedRequestError
from bouzyges.utils.types import SCTID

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
        # The routes of the fork, which have to be asked for
        self.api = HermesAPI("http://hermes.test:8090", client, False)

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
        with self.assertRaises(SnomedRequestError):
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


DOMAIN_REFSET, RANGE_REFSET = 723561005, 723562003
ALL, PRE, POST = 723596005, 723594008, 723595009
FINDING, FORM = 404684003, 736478001


def domain_item(attribute, domain, content=ALL, **extra):
    return {
        "refsetId": DOMAIN_REFSET,
        "referencedComponentId": attribute,
        "domainId": domain,
        "grouped": True,
        "attributeCardinality": "0..*",
        "attributeInGroupCardinality": "0..1",
        "ruleStrengthId": 723597001,
        "contentTypeId": content,
        "active": True,
        "effectiveTime": "2026-07-01",
        **extra,
    }


def range_item(attribute, rule, content=ALL, **extra):
    return {
        "refsetId": RANGE_REFSET,
        "referencedComponentId": attribute,
        "rangeConstraint": rule,
        "attributeRule": f"rule {rule}",
        "ruleStrengthId": 723597001,
        "contentTypeId": content,
        "active": True,
        "effectiveTime": "2026-07-01",
        **extra,
    }


# Attribute 1 applies in findings; 2 in dose forms only; 3 is only
# postcoordinated; 4 is "is a"; 5 has stale and inactive items
REFSETS = {
    1: [
        {"refsetId": 900000000000497000, "referencedComponentId": 1},
        domain_item(1, FINDING),
        domain_item(1, FORM, POST),
        range_item(1, "<< 1001", ALL),
        range_item(1, "<< 1002", POST),
        {"refsetId": 999, "contentTypeId": "not-a-refset-of-ours"},
    ],
    2: [domain_item(2, FORM), range_item(2, "<< 1003")],
    3: [domain_item(3, FINDING, POST), range_item(3, "<< 1004", POST)],
    4: [domain_item(4, FINDING), range_item(4, "<< 1005")],
    5: [
        domain_item(5, FINDING, PRE),
        domain_item(5, FINDING, PRE, effectiveTime="2025-01-01"),
        domain_item(5, FORM, ALL, active=False),
        range_item(5, "<< 1006", PRE),
        range_item(5, "<< 1007", PRE, effectiveTime="2027-01-01"),
        range_item(5, "<< 1008", ALL, active=False),
        range_item(5, "<< 1009", POST),
    ],
}


class FakeUpstreamHermes:
    """Answers the upstream routes the workaround uses; records requests."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []

    def count(self, path: str) -> int:
        return sum(r.url.path.endswith(path) for r in self.requests)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path.removeprefix("/v1/snomed/")
        query = parse_qs(request.url.query.decode())
        match path:
            case "expand" if query["ecl"] == ["<<723604009"]:
                body = [{"conceptId": DOMAIN_REFSET, "term": "x"}]
            case "expand" if query["ecl"] == ["<<723592007"]:
                body = [{"conceptId": RANGE_REFSET, "term": "x"}]
            case "expand":
                body = [
                    {
                        "id": i,
                        "conceptId": i,
                        "term": f"t{i}",
                        "preferredTerm": f"pt{i}",
                    }
                    for i in (1, 2, 3, 4, 5)
                ]
                body[3]["conceptId"] = 116680003  # IS_A
            case "mrcm-domains":
                body = [
                    {
                        "active": True,
                        "referencedComponentId": FINDING,
                        "proximalPrimitiveConstraint": "<< 404684003",
                    },
                    {
                        "active": True,
                        "referencedComponentId": FORM,
                        "proximalPrimitiveConstraint": "<< 736478001",
                    },
                    {
                        "active": False,
                        "referencedComponentId": 1,
                        "proximalPrimitiveConstraint": "<< 1",
                    },
                ]
            case "intersect":
                # Parents 10.. are findings, parents 20.. are dose forms
                wanted = {"<< 404684003": 10, "<< 736478001": 20}
                body = [
                    c
                    for c in map(int, query["conceptId"])
                    if c // 10 == wanted.get(query["ecl"][0], 0) // 10
                ]
            case _ if path.endswith("/refsets"):
                body = REFSETS[int(path.split("/")[1])]
            case _:
                return httpx2.Response(404, text="Not Found")
        return httpx2.Response(200, json=body)


class TestUpstreamOnlySuggestions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = FakeUpstreamHermes()
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self.server))
        self.api = HermesAPI("http://hermes.test:8090", client, True)

    async def asyncTearDown(self) -> None:
        await self.api.async_client.aclose()

    async def test_flag_off_uses_the_fork_route(self) -> None:
        server = FakeHermes()
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
        api = HermesAPI("http://hermes.test:8090", client, False)
        await api.get_attribute_suggestions([SCTID(404684003)])
        self.assertEqual(
            [r.url.path.rsplit("/", 1)[1] for r in server.requests],
            ["mrcm-domain-attributes"],
        )
        await client.aclose()

    async def test_flag_is_read_from_parameters(self) -> None:
        self.assertTrue(HermesAPI("http://hermes.test").upstream_only)

    async def test_attribute_list_request(self) -> None:
        await self.api.get_attribute_suggestions([SCTID(10)])
        (request,) = [
            r
            for r in self.server.requests
            if parse_qs(r.url.query.decode()).get("ecl", [""])[0][:1] == "^"
        ]
        query = parse_qs(request.url.query.decode())
        self.assertEqual(query["ecl"], ["^(<<723604009) {{ d active = true }}"])
        self.assertEqual(query["preferred"], ["true"])
        self.assertEqual(request.headers["Accept-Language"], "en-US")
        self.assertFalse(
            any(
                "mrcm-domain-attributes" in r.url.path
                for r in self.server.requests
            )
        )

    async def test_selection(self) -> None:
        got = await self.api.get_attribute_suggestions([SCTID(10)])
        # 2 is a dose form attribute, 3 postcoordinated only, IS_A is dropped
        self.assertEqual(set(got), {1, 5})
        one = got[SCTID(1)]
        self.assertEqual(one.pt, "pt1")
        # Items of other refsets are ignored, as is the POST domain item
        (domain,) = one.attribute_domain
        self.assertEqual(domain.domain_id, FINDING)
        self.assertEqual(domain.cardinality, Cardinality(0, None))
        self.assertEqual(domain.in_group_cardinality, Cardinality(0, 1))
        (range_,) = one.attribute_range
        self.assertEqual(range_.contentType, "ALL")
        self.assertEqual(range_.range_constraint, "<< 1001")

    async def test_stale_and_inactive_items_are_dropped(self) -> None:
        got = await self.api.get_attribute_suggestions([SCTID(10)])
        (domain,) = got[SCTID(5)].attribute_domain
        self.assertEqual(domain.domain_id, FINDING)  # Inactive FORM is gone
        (range_,) = got[SCTID(5)].attribute_range
        self.assertEqual(range_.range_constraint, "<< 1007")  # Latest PRE
        self.assertEqual(range_.contentType, "PRECOORDINATED")

    async def test_domains_follow_parents(self) -> None:
        got = await self.api.get_attribute_suggestions([SCTID(21)])
        self.assertEqual(set(got), {2})
        got = await self.api.get_attribute_suggestions([SCTID(11), SCTID(21)])
        self.assertEqual(set(got), {1, 2, 5})

    async def test_parents_are_chunked(self) -> None:
        self.api.MAX_INTERSECT_CONCEPTS = 2
        await self.api.get_attribute_suggestions(
            [SCTID(20 + i) for i in range(5)]
        )
        sizes = [
            len(parse_qs(r.url.query.decode())["conceptId"])
            for r in self.server.requests
            if r.url.path.endswith("intersect")
            and parse_qs(r.url.query.decode())["ecl"] == ["<< 404684003"]
        ]
        self.assertEqual(sizes, [2, 2, 1])

    async def test_requests_are_cached(self) -> None:
        await self.api.get_attribute_suggestions([SCTID(10)])
        before = len(self.server.requests)
        await self.api.get_attribute_suggestions([SCTID(10)])
        self.assertEqual(len(self.server.requests), before)

        await self.api.get_attribute_suggestions([SCTID(21)])
        # Only the domains of the new parents are checked
        new = self.server.requests[before:]
        self.assertTrue(new)
        self.assertTrue(all(r.url.path.endswith("intersect") for r in new))
        self.assertEqual(self.server.count("mrcm-domains"), 1)
        self.assertEqual(self.server.count("/1/refsets"), 1)
        self.assertEqual(self.server.count("expand"), 3)


class TestForkRouteContentTypes(unittest.IsolatedAsyncioTestCase):
    async def test_only_suggested_content_types_are_kept(self) -> None:
        def item(attribute, domain_content, *range_contents):
            cardinality = {"min": 0}
            return {
                "conceptId": attribute,
                "term": f"attribute {attribute}",
                "attributeDomain": [
                    {
                        "domainId": FINDING,
                        "grouped": True,
                        "attributeCardinality": cardinality,
                        "attributeInGroupCardinality": cardinality,
                        "contentTypeId": domain_content,
                    }
                ],
                "attributeRange": [
                    {
                        "rangeConstraint": f"<< {content}",
                        "attributeRule": "rule",
                        "contentTypeId": content,
                    }
                    for content in range_contents
                ],
            }

        items = [item(1001, ALL, PRE, POST), item(1002, POST, POST)]
        transport = httpx2.MockTransport(
            lambda _: httpx2.Response(200, json=items)
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            api = HermesAPI("http://hermes.test", client, upstream_only=False)
            suggestions = await api.get_attribute_suggestions([SCTID(FINDING)])

        self.assertEqual(list(suggestions), [1001])
        self.assertEqual(
            [r.contentType for r in suggestions[SCTID(1001)].attribute_range],
            ["PRECOORDINATED"],
        )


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
