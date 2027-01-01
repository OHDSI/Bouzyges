"""HermesAPI edge cases on hand-built responses (see test_hermes.py for the
fixture-driven happy paths)."""

import unittest
from unittest import mock
from urllib.parse import parse_qs

import httpx2
import tenacity

from bouzyges.snomed import HermesAPI
from bouzyges.snomed.hermes import (
    attribute_constraints_from_json,
    concept_from_json,
)
from bouzyges.utils.constants.sctid import (
    FSN_TYPE_ID,
    FULLY_DEFINED_ID,
    PRIMITIVE_ID,
    SYNONYM_TYPE_ID,
)
from bouzyges.utils.exceptions import SnomedRequestError
from bouzyges.utils.types import SCTID


def description(term, *, type_id=FSN_TYPE_ID, active=True, preferred=()):
    return {
        "term": term,
        "typeId": type_id,
        "active": active,
        "preferredIn": list(preferred),
    }


def extended(sctid, *, parents=(1,), descriptions=None, status=PRIMITIVE_ID):
    return {
        "concept": {"id": sctid, "definitionStatusId": status},
        "descriptions": descriptions
        if descriptions is not None
        else [description(f"fsn {sctid}", preferred=[1])],
        "directParentRelationships": {"116680003": list(parents)}
        if parents is not None
        else {},
        "preferredDescription": {"term": f"pt {sctid}"},
    }


class TestConceptParsing(unittest.TestCase):
    def test_fsn_preferred_in_a_refset_wins_over_earlier_ones(self):
        data = extended(
            5,
            descriptions=[
                description("stale fsn", active=False, preferred=[1]),
                description("other fsn"),
                description("real fsn", preferred=[900000000000509007]),
                description(
                    "a synonym", type_id=SYNONYM_TYPE_ID, preferred=[1]
                ),
            ],
        )
        self.assertEqual(concept_from_json(data, {}).fsn, "real fsn")

    def test_first_active_fsn_when_none_is_preferred(self):
        data = extended(
            5,
            descriptions=[
                description("inactive", active=False),
                description("first active"),
                description("second active"),
            ],
        )
        self.assertEqual(concept_from_json(data, {}).fsn, "first active")

    def test_definition_status(self):
        self.assertTrue(
            concept_from_json(extended(5, status=FULLY_DEFINED_ID), {}).defined
        )
        self.assertFalse(concept_from_json(extended(5), {}).defined)

    def test_properties_shapes(self):
        properties = {
            "0": {
                "116680003": [1, 2],  # Is a is not an attribute
                "100": 200,  # scalar value
            },
            "1": {"101": [301, 302], "102": "#5"},  # list; concrete value
            "2": {"101": 301},
        }
        concept = concept_from_json(extended(5), properties)

        def pairs(rels):
            return {(r.attribute, r.value) for r in rels}

        self.assertEqual(pairs(concept.ungrouped), {(100, 200)})
        self.assertCountEqual(
            [pairs(g.relationships) for g in concept.groups],
            [{(101, 301), (101, 302)}, {(101, 301)}],
        )
        self.assertEqual(concept.parents, {1})

    # Hermes may serve a concept with no inferred 'Is a' (a root): the parser
    # indexes the key unconditionally
    def test_parentless_concept_has_no_parents(self):
        concept = concept_from_json(extended(138875005, parents=None), {})
        self.assertEqual(concept.parents, frozenset())

    def test_absent_parent_mapping_has_no_parents(self):
        data = extended(138875005)
        del data["directParentRelationships"]
        self.assertEqual(concept_from_json(data, {}).parents, frozenset())


class TestAttributeAdapter(unittest.TestCase):
    @staticmethod
    def item(**overrides):
        base = {
            "conceptId": 42,
            "term": "Some attribute",
            "attributeDomain": [
                {
                    "domainId": 404684003,
                    "grouped": False,
                    "attributeCardinality": "1..3",
                    "attributeInGroupCardinality": "0..*",
                    "contentTypeId": 723596005,
                }
            ],
            "attributeRange": [
                {
                    "rangeConstraint": "<< 5 |X (y)|",
                    "attributeRule": "r",
                    "contentTypeId": 723593002,
                }
            ],
        }
        return {**base, **overrides}

    def test_cardinality_strings_and_content_type_ids(self):
        constraints = attribute_constraints_from_json(self.item())
        self.assertEqual(constraints.pt, "Some attribute")
        (domain,) = constraints.attribute_domain
        self.assertEqual(
            (domain.cardinality.min, domain.cardinality.max), (1, 3)
        )
        self.assertEqual(
            (domain.in_group_cardinality.min, domain.in_group_cardinality.max),
            (0, None),
        )
        (range_,) = constraints.attribute_range
        self.assertEqual(range_.contentType, "NEW_PRECOORDINATED")

    def test_pt_object_wins_over_term(self):
        constraints = attribute_constraints_from_json(
            self.item(pt={"term": "From pt"})
        )
        self.assertEqual(constraints.pt, "From pt")

    def test_results_are_hashable(self):
        hash(attribute_constraints_from_json(self.item()))


class FakeHermes:
    def __init__(self, routes=None):
        self.routes = routes or {}
        self.requests: list[httpx2.Request] = []

    def __call__(self, request):
        self.requests.append(request)
        path = request.url.path.removeprefix("/v1/snomed/")
        route = self.routes.get(path)
        if route is None:
            return httpx2.Response(404, text="Not Found")
        if callable(route):
            return route(request)
        return httpx2.Response(200, json=route)

    def paths(self):
        return [r.url.path.removeprefix("/v1/snomed/") for r in self.requests]


class HermesCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(
            HermesAPI._get_with_retries.retry,  # type: ignore[attr-defined]
            "wait",
            tenacity.wait_none(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_api(self, server, url="http://hermes.test:8090"):
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
        self.addAsyncCleanup(client.aclose)
        return HermesAPI(url, client, upstream_only=False)


class TestRouting(HermesCase):
    async def test_url_with_or_without_trailing_slash(self):
        for url in ("http://hermes.test:8090", "http://hermes.test:8090/"):
            server = FakeHermes({"status": {"version": "1", "releases": ["r"]}})
            await self.make_api(server, url).ping()
            self.assertEqual(
                str(server.requests[0].url),
                "http://hermes.test:8090/v1/snomed/status",
            )
            self.assertEqual(
                server.requests[0].headers["Accept"], "application/json"
            )

    async def test_connection_errors_are_retried_without_waiting(self):
        attempts = []

        def flaky(request):
            attempts.append(request)
            if len(attempts) < 3:
                raise httpx2.ConnectError("refused", request=request)
            return httpx2.Response(200, json={"version": "1", "releases": []})

        # Not ping, which gives up sooner
        await self.make_api(FakeHermes({"status": flaky})).get_release_date()
        self.assertEqual(len(attempts), 3)

    async def test_error_status_raises_with_response(self):
        with self.assertRaises(SnomedRequestError) as ctx:
            await self.make_api(FakeHermes()).ping()
        self.assertEqual(ctx.exception.response.status_code, 404)


class TestMissingRoutes(HermesCase):
    async def test_missing_domain_attributes_route_raises_request_error(self):
        server = FakeHermes()  # every route is a 404
        with self.assertRaises(SnomedRequestError) as ctx:
            await self.make_api(server).get_attribute_suggestions([SCTID(1)])
        self.assertEqual(ctx.exception.response.status_code, 404)

    async def test_is_a_is_not_suggested_as_attribute(self):
        item = TestAttributeAdapter.item(conceptId=116680003)
        keep = TestAttributeAdapter.item(conceptId=42)
        server = FakeHermes({"mrcm-domain-attributes": [item, keep]})
        got = await self.make_api(server).get_attribute_suggestions([SCTID(1)])
        self.assertEqual(set(got), {42})


class TestConceptBatches(HermesCase):
    def routes(self, known):
        routes = {}
        for sctid in known:
            routes[f"concepts/{sctid}/extended"] = extended(sctid)
            routes[f"concepts/{sctid}/properties"] = {"0": {"116680003": [1]}}
        return routes

    async def test_unknown_concepts_are_left_out_of_a_batch(self):
        server = FakeHermes(self.routes([5, 6]))
        got = await self.make_api(server).get_concepts(
            [SCTID(5), SCTID(6), SCTID(7)]
        )
        self.assertEqual(set(got), {5, 6})

    async def test_other_errors_in_a_batch_are_not_swallowed(self):
        routes = self.routes([5])
        routes["concepts/6/extended"] = lambda r: httpx2.Response(500, text="x")
        routes["concepts/6/properties"] = {"0": {}}
        with self.assertRaises(SnomedRequestError) as ctx:
            await self.make_api(FakeHermes(routes)).get_concepts(
                [SCTID(5), SCTID(6)]
            )
        self.assertEqual(ctx.exception.response.status_code, 500)

    async def test_single_unknown_concept_raises(self):
        with self.assertRaises(SnomedRequestError):
            await self.make_api(FakeHermes()).get_concept(SCTID(5))

    async def test_unknown_batch_member_is_not_cached_as_known(self):
        server = FakeHermes(self.routes([5]))
        api = self.make_api(server)
        await api.get_concepts([SCTID(5), SCTID(7)])
        before = len(server.requests)
        await api.get_concepts([SCTID(5), SCTID(7)])
        # 5 is cached, 7 is asked for again
        self.assertGreater(len(server.requests), before)
        self.assertEqual(
            {p for p in server.paths()[before:]},
            {"concepts/7/extended", "concepts/7/properties"},
        )


class TestChildren(HermesCase):
    async def test_children_deduplicate_by_concept_id(self):
        items = [
            {"conceptId": 11, "term": "synonym a", "preferredTerm": "Eleven"},
            {"conceptId": 11, "term": "synonym b", "preferredTerm": "Eleven"},
            {"conceptId": 12, "term": "Twelve term"},  # no preferredTerm
        ]
        server = FakeHermes({"expand": items})
        got = await self.make_api(server).get_concept_children(SCTID(10))
        self.assertEqual(got, {11: "Eleven", 12: "Twelve term"})
        self.assertEqual(
            parse_qs(server.requests[0].url.query.decode())["ecl"], ["<!10"]
        )

    async def test_require_property_is_not_supported_even_when_empty(self):
        api = self.make_api(FakeHermes())
        for prop in ({"definitionStatus": "PRIMITIVE"}, {}):
            with self.assertRaises(NotImplementedError):
                await api.get_concept_children(SCTID(10), prop)

    async def test_no_children(self):
        server = FakeHermes({"expand": []})
        self.assertEqual(
            await self.make_api(server).get_concept_children(SCTID(10)), {}
        )


class TestIntersectChunking(HermesCase):
    def server(self, descendants):
        def intersect(request):
            query = parse_qs(request.url.query.decode())
            ecl = query["ecl"][0]
            parents = {int(p.lstrip("<")) for p in ecl.split(" OR ")}
            hits = [
                int(c)
                for c in query["conceptId"]
                if descendants.get(int(c), set()) & parents
            ]
            return httpx2.Response(200, json=hits)

        return FakeHermes({"intersect": intersect})

    @staticmethod
    def chunks(server):
        return [
            parse_qs(r.url.query.decode())["conceptId"] for r in server.requests
        ]

    async def test_candidates_are_chunked(self):
        server = self.server({1: {99}, 5: {99}})
        api = self.make_api(server)
        with mock.patch.object(HermesAPI, "MAX_INTERSECT_CONCEPTS", 2):
            bad = await api._filter_descendants(
                {SCTID(c) for c in (1, 2, 3, 4, 5)}, {SCTID(99)}
            )
        self.assertEqual(bad, {1, 5})
        self.assertEqual(self.chunks(server), [["1", "2"], ["3", "4"], ["5"]])

    async def test_bad_parents_are_batched_and_remaining_shrinks(self):
        server = self.server({1: {101}, 2: {103}})
        api = self.make_api(server)
        with mock.patch.object(HermesAPI, "MAX_BAD_PARENT_QUERY", 2):
            bad = await api._filter_descendants(
                {SCTID(1), SCTID(2), SCTID(3)},
                {SCTID(p) for p in (103, 101, 102)},
            )
        self.assertEqual(bad, {1, 2})
        ecls = [
            parse_qs(r.url.query.decode())["ecl"][0] for r in server.requests
        ]
        self.assertEqual(ecls, ["<101 OR <102", "<103"])
        # Matched candidate 1 is not asked about again
        self.assertEqual(self.chunks(server), [["1", "2", "3"], ["2", "3"]])

    async def test_everything_matched_stops_early(self):
        server = self.server({1: {101}})
        with mock.patch.object(HermesAPI, "MAX_BAD_PARENT_QUERY", 1):
            bad = await self.make_api(server)._filter_descendants(
                {SCTID(1)}, {SCTID(101), SCTID(102)}
            )
        self.assertEqual(bad, {1})
        self.assertEqual(len(server.requests), 1)


class TestMRCMDomains(HermesCase):
    @staticmethod
    def domain(sctid, **extra):
        return {
            "referencedComponentId": sctid,
            "domainConstraint": f"<< {sctid}",
            "parentDomain": "",
            "proximalPrimitiveRefinement": "",
            "domainTemplateForPrecoordination": "template",
            "guideURL": "http://example.invalid/g",
            **extra,
        }

    async def test_term_is_fetched_when_response_has_no_pt(self):
        server = FakeHermes(
            {
                "mrcm-domains": [self.domain(404684003)],
                "concepts/404684003/preferred": {"term": "Clinical finding"},
            }
        )
        (entry,) = await self.make_api(server).get_mrcm_entries()
        self.assertEqual(entry.term, "Clinical finding")
        self.assertIn("concepts/404684003/preferred", server.paths())

    async def test_inline_pt_is_used_without_extra_request(self):
        server = FakeHermes(
            {"mrcm-domains": [self.domain(71388002, pt={"term": "Procedure"})]}
        )
        (entry,) = await self.make_api(server).get_mrcm_entries()
        self.assertEqual(entry.term, "Procedure")
        self.assertEqual(server.paths(), ["mrcm-domains"])

    async def test_only_whitelisted_supertypes_are_resolved(self):
        server = FakeHermes(
            {
                "mrcm-domains": [self.domain(736478001), self.domain(71388002)],
                "concepts/71388002/preferred": {"term": "Procedure"},
            }
        )
        entries = await self.make_api(server).get_mrcm_entries()
        self.assertEqual([e.sctid for e in entries], [71388002])
        self.assertNotIn("concepts/736478001/preferred", server.paths())

    async def test_empty_optional_fields_become_none(self):
        server = FakeHermes(
            {"mrcm-domains": [self.domain(71388002, pt={"term": "Procedure"})]}
        )
        (entry,) = await self.make_api(server).get_mrcm_entries()
        self.assertIsNone(entry.parent_domain)
        self.assertIsNone(entry.proximal_primitive_refinement)


if __name__ == "__main__":
    unittest.main()
