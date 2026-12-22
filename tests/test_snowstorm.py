"""SnowstormAPI against hand-built responses in Snowstorm's shapes.

Nothing here asserts what a real Snowstorm answers: responses are fixtures for
Bouzyges' own request building and parsing.
"""

import unittest
from unittest import mock

import httpx2
import tenacity

from models import Concept
from snomed.snowstorm import SnowstormAPI
from utils.exceptions import SnomedAPIError, SnomedRequestError
from utils.types import SCTID, BranchPath

BASE = "http://snow.test/"
BRANCH = "MAIN/2026-07-01"
IS_A = 116680003


def rel(type_id, target, group=0, *, active=True, characteristic=None):
    out = {
        "active": active,
        "type": {"conceptId": str(type_id)},
        "target": {"conceptId": str(target)},
        "groupId": group,
    }
    if characteristic:
        out["characteristicType"] = characteristic
    return out


def browser_concept(sctid, relationships, status="PRIMITIVE"):
    return {
        "conceptId": str(sctid),
        "pt": {"term": f"pt {sctid}"},
        "fsn": {"term": f"fsn {sctid} (x)"},
        "definitionStatus": status,
        "relationships": relationships,
    }


class FakeSnowstorm:
    """Records requests and answers from a route table: path -> body/callable."""

    def __init__(self, routes=None):
        self.routes = routes or {}
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        route = self.routes.get(request.url.path)
        if route is None:
            return httpx2.Response(404, json={"message": "no such route"})
        if callable(route):
            return route(request)
        return httpx2.Response(200, json=route)

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]


class SnowstormCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # The retry decorator waits 15 s between attempts; never in tests
        patcher = mock.patch.object(
            SnowstormAPI._get_with_retries.retry,  # type: ignore[attr-defined]
            "wait",
            tenacity.wait_none(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_api(self, server: FakeSnowstorm, url: str = BASE) -> SnowstormAPI:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(server))
        self.addAsyncCleanup(client.aclose)
        api = SnowstormAPI(url, client)
        api.branch_path = BranchPath(BRANCH)
        return api


class TestRequests(SnowstormCase):
    async def test_requests_ask_for_json_under_the_configured_url(self):
        server = FakeSnowstorm({"/version": {"version": "10.1.0"}})
        api = self.make_api(server)
        self.assertEqual(await api.get_version(), "10.1.0")
        (request,) = server.requests
        self.assertEqual(str(request.url), BASE + "version")
        self.assertEqual(request.headers["Accept"], "application/json")

    # _get glues url + path: without the trailing slash the host and path fuse
    @unittest.expectedFailure
    async def test_url_without_trailing_slash_works(self):
        server = FakeSnowstorm({"/version": {"version": "10.1.0"}})
        api = self.make_api(server, "http://snow.test")
        self.assertEqual(await api.get_version(), "10.1.0")

    async def test_main_branch_path_comes_from_target_codesystem(self):
        server = FakeSnowstorm(
            {
                "/codesystems": {
                    "items": [
                        {
                            "shortName": "SNOMEDCT-US",
                            "branchPath": "MAIN/SNOMEDCT-US",
                        },
                        {"shortName": "SNOMEDCT", "branchPath": "MAIN"},
                    ]
                }
            }
        )
        self.assertEqual(
            await self.make_api(server).get_main_branch_path(), "MAIN"
        )

    async def test_missing_target_codesystem_is_an_error(self):
        server = FakeSnowstorm(
            {
                "/codesystems": {
                    "items": [{"shortName": "OTHER", "branchPath": "X"}]
                }
            }
        )
        with self.assertRaises(SnomedAPIError):
            await self.make_api(server).get_main_branch_path()

    async def test_ping_sets_branch_path(self):
        server = FakeSnowstorm(
            {
                "/version": {"version": "1"},
                "/codesystems": {
                    "items": [{"shortName": "SNOMEDCT", "branchPath": "MAIN/X"}]
                },
            }
        )
        api = self.make_api(server)
        self.assertTrue(await api.ping())
        self.assertEqual(api.branch_path, "MAIN/X")

    async def test_ping_propagates_failure(self):
        api = self.make_api(FakeSnowstorm())  # every route is a 404
        with self.assertRaises(SnomedRequestError):
            await api.ping()

    async def test_branch_info_uses_branch_path(self):
        server = FakeSnowstorm({f"/branches/{BRANCH}": {"path": BRANCH}})
        self.assertEqual(
            await self.make_api(server).get_branch_info(), {"path": BRANCH}
        )


class TestErrors(SnowstormCase):
    async def test_error_status_raises_with_response_attached(self):
        server = FakeSnowstorm(
            {
                "/version": lambda r: httpx2.Response(
                    500, json={"message": "boom"}
                )
            }
        )
        with self.assertRaises(SnomedRequestError) as ctx:
            await self.make_api(server).get_version()
        self.assertEqual(ctx.exception.response.status_code, 500)
        self.assertIn("500", str(ctx.exception))

    async def test_not_found_raises(self):
        with self.assertRaises(SnomedRequestError) as ctx:
            await self.make_api(FakeSnowstorm()).get_version()
        self.assertEqual(ctx.exception.response.status_code, 404)

    # The error path calls response.json(): a plain-text error body (a proxy
    # page, say) raises a JSON error instead of SnomedRequestError
    @unittest.expectedFailure
    async def test_non_json_error_body_still_raises_request_error(self):
        server = FakeSnowstorm(
            {"/version": lambda r: httpx2.Response(502, text="Bad Gateway")}
        )
        with self.assertRaises(SnomedRequestError):
            await self.make_api(server).get_version()

    async def test_connection_errors_are_retried_without_waiting(self):
        attempts = []

        def flaky(request):
            attempts.append(request)
            if len(attempts) < 3:
                raise httpx2.ConnectError("refused", request=request)
            return httpx2.Response(200, json={"version": "ok"})

        server = FakeSnowstorm({"/version": flaky})
        self.assertEqual(await self.make_api(server).get_version(), "ok")
        self.assertEqual(len(attempts), 3)

    async def test_error_status_is_not_retried(self):
        server = FakeSnowstorm(
            {"/version": lambda r: httpx2.Response(400, json={"message": "no"})}
        )
        with self.assertRaises(SnomedRequestError):
            await self.make_api(server).get_version()
        self.assertEqual(len(server.requests), 1)


class TestConcepts(SnowstormCase):
    def concept_routes(self):
        return {
            f"/browser/{BRANCH}/concepts/10": browser_concept(
                10,
                [
                    rel(IS_A, 1, characteristic="INFERRED_RELATIONSHIP"),
                    rel(IS_A, 2, characteristic="STATED_RELATIONSHIP"),
                    rel(IS_A, 3, active=False),
                    rel(363698007, 111, group=1),
                    rel(246075003, 222, group=0),
                ],
                status="FULLY_DEFINED",
            )
        }

    async def test_fetch_concept_request_and_parsing(self):
        server = FakeSnowstorm(self.concept_routes())
        concept = await self.make_api(server).get_concept(SCTID(10))
        (request,) = server.requests
        self.assertEqual(request.url.path, f"/browser/{BRANCH}/concepts/10")
        self.assertEqual(request.url.params["activeFilter"], "true")
        self.assertEqual(concept.sctid, 10)
        self.assertEqual(concept.pt, "pt 10")
        self.assertTrue(concept.defined)

    async def test_parents_are_inferred_and_active_only(self):
        server = FakeSnowstorm(self.concept_routes())
        concept = await self.make_api(server).get_concept(SCTID(10))
        # Stated parent 2 and inactive parent 3 are left out; Is a is no attribute
        self.assertEqual(concept.parents, {1})
        (group,) = concept.groups
        self.assertEqual(
            {(r.attribute, r.value) for r in group.relationships},
            {(363698007, 111)},
        )
        self.assertEqual(
            {(r.attribute, r.value) for r in concept.ungrouped},
            {(246075003, 222)},
        )

    async def test_get_concept_is_cached(self):
        server = FakeSnowstorm(self.concept_routes())
        api = self.make_api(server)
        first = await api.get_concept(SCTID(10))
        self.assertIs(await api.get_concept(SCTID(10)), first)
        self.assertEqual(len(server.requests), 1)

    async def test_get_concepts_queries_ids_and_skips_cached(self):
        def listing(request):
            wanted = request.url.params.get_list("conceptIds")
            items = [browser_concept(int(i), [rel(IS_A, 1)]) for i in wanted]
            return httpx2.Response(
                200, json={"items": items, "total": len(items)}
            )

        server = FakeSnowstorm(
            {**self.concept_routes(), f"/browser/{BRANCH}/concepts": listing}
        )
        api = self.make_api(server)
        await api.get_concept(SCTID(10))
        got = await api.get_concepts([SCTID(10), SCTID(20), SCTID(30)])
        self.assertEqual(set(got), {10, 20, 30})
        listing_request = server.requests[-1]
        self.assertEqual(
            sorted(listing_request.url.params.get_list("conceptIds")),
            ["20", "30"],
        )
        self.assertEqual(listing_request.url.params["activeFilter"], "true")
        self.assertEqual(len(server.requests), 2)
        # Everything is cached now
        await api.get_concepts([SCTID(10), SCTID(20), SCTID(30)])
        self.assertEqual(len(server.requests), 2)

    async def test_children_use_pt_and_filter_on_properties(self):
        children = [
            {
                "conceptId": "11",
                "pt": {"term": "Eleven"},
                "definitionStatus": "PRIMITIVE",
                "active": True,
            },
            {
                "conceptId": "12",
                "pt": {"term": "Twelve"},
                "definitionStatus": "FULLY_DEFINED",
                "active": True,
            },
        ]
        server = FakeSnowstorm(
            {f"/browser/{BRANCH}/concepts/10/children": children}
        )
        api = self.make_api(server)
        self.assertEqual(
            await api.get_concept_children(SCTID(10)),
            {11: "Eleven", 12: "Twelve"},
        )
        self.assertEqual(
            await api.get_concept_children(
                SCTID(10), {"definitionStatus": "PRIMITIVE"}
            ),
            {11: "Eleven"},
        )
        # All required properties must match
        self.assertEqual(
            await api.get_concept_children(
                SCTID(10), {"definitionStatus": "PRIMITIVE", "active": False}
            ),
            {},
        )

    async def test_leaf_has_no_children(self):
        server = FakeSnowstorm({f"/browser/{BRANCH}/concepts/10/children": []})
        self.assertEqual(
            await self.make_api(server).get_concept_children(SCTID(10)), {}
        )


class TestPagination(SnowstormCase):
    def paged_server(self, total):
        def page(request):
            offset = int(request.url.params["offset"])
            limit = int(request.url.params["limit"])
            items = list(range(total))[offset : offset + limit]
            return httpx2.Response(200, json={"items": items, "total": total})

        return FakeSnowstorm({"/items": page})

    async def test_collects_every_page(self):
        server = self.paged_server(5)
        api = self.make_api(server)
        with mock.patch.object(SnowstormAPI, "PAGINATION_STEP", 2):
            got = await api._get_collect("items")
        self.assertEqual(got, [0, 1, 2, 3, 4])
        self.assertEqual(
            [r.url.params["offset"] for r in server.requests], ["0", "2", "4"]
        )
        self.assertEqual(
            {r.url.params["limit"] for r in server.requests}, {"2"}
        )

    async def test_exact_multiple_of_page_size_makes_no_extra_request(self):
        server = self.paged_server(4)
        with mock.patch.object(SnowstormAPI, "PAGINATION_STEP", 2):
            got = await self.make_api(server)._get_collect("items")
        self.assertEqual(got, [0, 1, 2, 3])
        self.assertEqual(len(server.requests), 2)

    async def test_empty_result_is_one_request(self):
        server = self.paged_server(0)
        got = await self.make_api(server)._get_collect("items")
        self.assertEqual(got, [])
        self.assertEqual(len(server.requests), 1)

    async def test_caller_params_are_kept(self):
        server = self.paged_server(1)
        await self.make_api(server)._get_collect(
            "items", params={"active": True}
        )
        self.assertEqual(server.requests[0].url.params["active"], "true")


class TestMRCM(SnowstormCase):
    @staticmethod
    def member(sctid, term):
        return {
            "referencedComponent": {
                "conceptId": str(sctid),
                "pt": {"term": term},
            },
            "additionalFields": {
                "domainConstraint": f"<< {sctid}",
                "domainTemplateForPrecoordination": "template",
                "guideURL": "http://example.invalid/g",
                "parentDomain": "",
            },
        }

    async def test_mrcm_entries_request_and_whitelist(self):
        items = [
            self.member(404684003, "Clinical finding"),
            self.member(71388002, "Procedure"),
            self.member(736478001, "Basic dose form"),
        ]
        server = FakeSnowstorm(
            {f"/{BRANCH}/members": {"items": items, "total": 3}}
        )
        entries = await self.make_api(server).get_mrcm_entries()
        self.assertEqual({e.sctid for e in entries}, {404684003, 71388002})
        params = server.requests[0].url.params
        self.assertEqual(params["referenceSet"], "<<723589008")
        self.assertEqual(params["active"], "true")
        entry = next(e for e in entries if e.sctid == 71388002)
        self.assertEqual(entry.term, "Procedure")
        self.assertIsNone(entry.parent_domain)

    @staticmethod
    def attribute(sctid, name, *, content_type="ALL", range_="<< 5 |X (y)|"):
        return {
            "id": str(sctid),
            "conceptId": str(sctid),
            "pt": {"term": name},
            "attributeDomain": [
                {
                    "domainId": "404684003",
                    "grouped": True,
                    "attributeCardinality": {"min": 0},
                    "attributeInGroupCardinality": {"min": 0, "max": 1},
                }
            ],
            "attributeRange": [
                {
                    "rangeConstraint": range_,
                    "attributeRule": "rule",
                    "contentType": content_type,
                }
            ],
        }

    async def test_attribute_suggestions_request_shape(self):
        server = FakeSnowstorm(
            {f"/mrcm/{BRANCH}/domain-attributes": {"items": []}}
        )
        await self.make_api(server).get_attribute_suggestions(
            [SCTID(1), SCTID(2)]
        )
        (request,) = server.requests
        self.assertEqual(request.url.params.get_list("parentIds"), ["1", "2"])
        self.assertEqual(
            request.url.params["proximalPrimitiveModeling"], "true"
        )
        self.assertEqual(request.url.params["contentType"], "ALL")

    async def test_attribute_suggestions_parse_into_frozen_constraints(self):
        server = FakeSnowstorm(
            {
                f"/mrcm/{BRANCH}/domain-attributes": {
                    "items": [
                        self.attribute(363698007, "Finding site"),
                        self.attribute(IS_A, "Is a"),
                    ]
                }
            }
        )
        got = await self.make_api(server).get_attribute_suggestions([SCTID(1)])
        # Hierarchy is not an attribute
        self.assertEqual(set(got), {363698007})
        constraints = got[SCTID(363698007)]
        self.assertEqual(constraints.pt, "Finding site")
        self.assertIsInstance(constraints.attribute_domain, frozenset)
        self.assertIsInstance(constraints.attribute_range, frozenset)
        (domain,) = constraints.attribute_domain
        self.assertEqual(domain.domain_id, 404684003)
        self.assertTrue(domain.grouped)
        self.assertEqual(
            (domain.cardinality.min, domain.cardinality.max), (0, None)
        )
        self.assertEqual(
            (domain.in_group_cardinality.min, domain.in_group_cardinality.max),
            (0, 1),
        )
        (range_,) = constraints.attribute_range
        self.assertEqual(range_.contentType, "ALL")
        self.assertEqual(range_.range_constraint, "<< 5 |X (y)|")
        hash(constraints)  # usable in sets


class TestSubsumption(SnowstormCase):
    async def test_is_descendant_query_and_verdict(self):
        def concepts(request):
            hit = request.url.params["conceptIds"] == "5"
            return httpx2.Response(200, json={"total": int(hit), "items": []})

        server = FakeSnowstorm({f"/{BRANCH}/concepts/": concepts})
        api = self.make_api(server)
        self.assertTrue(await api.is_concept_descendant_of(SCTID(5), SCTID(1)))
        self.assertFalse(await api.is_concept_descendant_of(SCTID(6), SCTID(1)))
        first = server.requests[0]
        self.assertEqual(first.url.params["ecl"], "<1")
        self.assertEqual(first.url.params.get_list("conceptIds"), ["5"])
        # Verdicts are cached
        await api.is_concept_descendant_of(SCTID(5), SCTID(1))
        self.assertEqual(len(server.requests), 2)

    def tree_server(self, ancestry):
        """Answers ECL of the form '<p OR <q' from child -> ancestors."""

        def concepts(request):
            params = request.url.params
            ecl = params["ecl"]
            parents = {int(p.strip().lstrip("<")) for p in ecl.split(" OR ")}
            candidates = [int(c) for c in params.get_list("conceptIds")]
            hits = [c for c in candidates if ancestry.get(c, set()) & parents]
            return httpx2.Response(
                200, json={"items": hits, "total": len(hits)}
            )

        return FakeSnowstorm({f"/{BRANCH}/concepts/": concepts})

    async def test_filter_descendants_batches_bad_parents(self):
        server = self.tree_server({1: {101}, 2: {105}, 3: {999}})
        api = self.make_api(server)
        with mock.patch.object(SnowstormAPI, "MAX_BAD_PARENT_QUERY", 2):
            bad = await api._filter_descendants(
                {SCTID(1), SCTID(2), SCTID(3)},
                {SCTID(p) for p in (105, 101, 103, 104, 102)},
            )
        self.assertEqual(bad, {1, 2})
        ecls = [r.url.params["ecl"] for r in server.requests]
        # Sorted parents in batches of two; each batch asks only about what
        # is still unmatched; stops when nothing is left to ask about
        self.assertEqual(ecls[0], "<101 OR <102")
        self.assertEqual(ecls[1], "<103 OR <104")
        self.assertEqual(ecls[2], "<105")
        self.assertEqual(len(ecls), 3)
        self.assertEqual(
            server.requests[1].url.params.get_list("conceptIds"), ["2", "3"]
        )
        for request in server.requests:
            self.assertEqual(request.url.params["returnIdOnly"], "true")
            self.assertEqual(request.url.params["activeFilter"], "true")

    async def test_filter_descendants_stops_when_everything_matched(self):
        server = self.tree_server({1: {101}})
        api = self.make_api(server)
        with mock.patch.object(SnowstormAPI, "MAX_BAD_PARENT_QUERY", 1):
            bad = await api._filter_descendants(
                {SCTID(1)}, {SCTID(101), SCTID(102), SCTID(103)}
            )
        self.assertEqual(bad, {1})
        self.assertEqual(len(server.requests), 1)

    async def test_filter_bad_descendants_end_to_end(self):
        server = self.tree_server({1: {101}, 2: {500}})
        kept = await self.make_api(server).filter_bad_descendants(
            [SCTID(1), SCTID(2), SCTID(101)], frozenset({SCTID(101)})
        )
        # 101 is the bad parent itself; 1 descends from it
        self.assertEqual(kept, {2})


class TestPPPOverride(SnowstormCase):
    @staticmethod
    def form(*parents):
        return {
            "concepts": [{"id": str(i), "primitive": p} for i, p in parents]
        }

    def routes(self):
        # 5 -> 4 (defined) -> 2 (defined), 3 (primitive); 2 -> 1 (primitive)
        return {
            f"/{BRANCH}/concepts/5/authoring-form": self.form((4, False)),
            f"/{BRANCH}/concepts/4/authoring-form": self.form(
                (2, False), (3, True)
            ),
            f"/{BRANCH}/concepts/2/authoring-form": self.form((1, True)),
            f"/{BRANCH}/concepts/3/authoring-form": self.form((1, True)),
        }

    async def test_primitive_stated_parents_are_the_ppp(self):
        server = FakeSnowstorm(self.routes())
        got = await self.make_api(server).get_concept_ppp(SCTID(3))
        self.assertEqual(got, {1})
        self.assertEqual(
            server.paths(), [f"/{BRANCH}/concepts/3/authoring-form"]
        )

    async def test_recurses_through_non_primitive_parents(self):
        server = FakeSnowstorm(self.routes())
        got = await self.make_api(server).get_concept_ppp(SCTID(5))
        self.assertEqual(got, {1, 3})

    async def test_walked_concepts_are_cached(self):
        server = FakeSnowstorm(self.routes())
        api = self.make_api(server)
        await api.get_concept_ppp(SCTID(5))
        n = len(server.requests)
        await api.get_concept_ppp(SCTID(4))
        await api.get_concept_ppp(SCTID(5))
        self.assertEqual(n, len(server.requests))

    async def test_does_not_fetch_concepts_through_the_browser(self):
        server = FakeSnowstorm(self.routes())
        await self.make_api(server).get_concept_ppp(SCTID(5))
        self.assertTrue(all("authoring-form" in p for p in server.paths()))

    async def test_unknown_concept_raises(self):
        with self.assertRaises(SnomedRequestError):
            await self.make_api(FakeSnowstorm()).get_concept_ppp(SCTID(5))


class TestConceptParsing(unittest.TestCase):
    def test_unknown_definition_status_is_refused(self):
        with self.assertRaises(ValueError):
            Concept.from_json(browser_concept(1, [], status="WEIRD"))


if __name__ == "__main__":
    unittest.main()
