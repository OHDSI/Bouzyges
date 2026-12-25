import asyncio
import itertools
import re
from collections.abc import Awaitable, Callable, Hashable, Iterable, Mapping

import httpx2

from models import (
    AttributeConstraints,
    AttributeGroup,
    AttributeRelationship,
    Concept,
    MRCMDomainRefsetEntry,
)
from utils.constants.sctid import (
    CONTENT_TYPES,
    FSN_TYPE_ID,
    FULLY_DEFINED_ID,
    IS_A,
    MRCM_ATTRIBUTE_DOMAIN_REFSET,
    MRCM_ATTRIBUTE_RANGE_REFSET,
    SUGGESTED_CONTENT_TYPES,
    WHITELISTED_SUPERTYPES,
)
from utils.decorators import retry_fixed
from parameters import PARAMS
from utils.exceptions import SnomedRequestError
from utils.types import SCTID, JsonPrimitive, SCTDescription, Url

from .base import SnomedAPI


def concept_from_json(extended: dict, properties: dict) -> Concept:
    """\
Build a Concept from Hermes' `/concepts/:id/extended` and
`/concepts/:id/properties` responses.
"""
    descriptions = [d for d in extended["descriptions"] if d["active"]]
    fsns = [d for d in descriptions if d["typeId"] == FSN_TYPE_ID]
    # Prefer an FSN that is preferred in some language reference set
    fsn = next((d for d in fsns if d["preferredIn"]), None) or fsns[0]

    groups: dict[str, set[AttributeRelationship]] = {}
    ungrouped: set[AttributeRelationship] = set()
    for group, relationships in properties.items():
        for attribute, values in relationships.items():
            if (attribute := SCTID(attribute)) == IS_A:
                continue
            for value in values if isinstance(values, list) else [values]:
                if not isinstance(value, int):
                    continue  # Concrete values are not modelled
                rel = AttributeRelationship(attribute, SCTID(value))
                if group == "0":
                    ungrouped.add(rel)
                else:
                    groups.setdefault(group, set()).add(rel)

    return Concept(
        sctid=SCTID(extended["concept"]["id"]),
        pt=SCTDescription(extended["preferredDescription"]["term"]),
        fsn=SCTDescription(fsn["term"]),
        groups=frozenset(AttributeGroup(frozenset(g)) for g in groups.values()),
        ungrouped=frozenset(ungrouped),
        defined=extended["concept"]["definitionStatusId"] == FULLY_DEFINED_ID,
        parents=frozenset(
            SCTID(p)
            for p in extended.get("directParentRelationships", {}).get(
                str(IS_A), ()
            )
        ),
    )


def mrcm_entry_from_json(item: dict, pt: str) -> MRCMDomainRefsetEntry:
    """\
Build an MRCMDomainRefsetEntry from an item of Hermes' `/mrcm-domains`; the
referenced concept's preferred term is `pt`.
"""
    return MRCMDomainRefsetEntry.from_json(
        {
            "referencedComponent": {
                "conceptId": item["referencedComponentId"],
                "pt": {"term": pt},
            },
            "additionalFields": item,
        }
    )


def content_type(entry: dict) -> str:
    """Content type name of an MRCM item, given by name or by id."""
    return entry.get("contentType") or CONTENT_TYPES[entry["contentTypeId"]]


def suggested_items_only(item: dict) -> dict:
    """\
Drop the domains and ranges of an item of `/mrcm-domain-attributes` that are
not of a suggested content type: the route returns all of them.
"""
    suggested = {CONTENT_TYPES[i] for i in SUGGESTED_CONTENT_TYPES}
    return {
        **item,
        **{
            key: [e for e in item[key] if content_type(e) in suggested]
            for key in ("attributeDomain", "attributeRange")
        },
    }


def attribute_constraints_from_json(item: dict) -> AttributeConstraints:
    """\
Build AttributeConstraints from an item of Hermes' `/mrcm-domain-attributes`.

This is the only place that knows the shape of that route's response. Accepts
both content types named ("contentType") or given as ids ("contentTypeId"),
cardinalities as "0..*" strings or {"min", "max"} objects, and the concept term
as "pt": {"term"} or "term".
"""

    def cardinality(value: str | dict) -> dict:
        if isinstance(value, dict):
            return value
        lo, hi = re.fullmatch(r"(\d+)\.\.(\d+|\*)", value).groups()  # type: ignore[union-attr]
        return (
            {"min": int(lo)} if hi == "*" else {"min": int(lo), "max": int(hi)}
        )

    return AttributeConstraints.from_json(
        {
            "conceptId": item["conceptId"],
            "pt": item.get("pt") or {"term": item["term"]},
            "attributeDomain": [
                {
                    **ad,
                    "attributeCardinality": cardinality(
                        ad["attributeCardinality"]
                    ),
                    "attributeInGroupCardinality": cardinality(
                        ad["attributeInGroupCardinality"]
                    ),
                }
                for ad in item["attributeDomain"]
            ],
            "attributeRange": [
                {**ar, "contentType": content_type(ar)}
                for ar in item["attributeRange"]
            ],
        }
    )


class HermesAPI(SnomedAPI):
    """\
Backend for Hermes' `/v1/snomed` HTTP API. Hermes serves one release and has
no branches. PPP is resolved by the base class walking parents client-side.
"""

    ROUTE_PREFIX = "v1/snomed/"
    MAX_CONCURRENT_REQUESTS = 16
    MAX_BAD_PARENT_QUERY = 32
    MAX_INTERSECT_CONCEPTS = 100

    def __init__(
        self,
        url: Url,
        http_client: httpx2.AsyncClient | None = None,
        upstream_only: bool | None = None,
    ):
        super().__init__(url, http_client)
        self.__limit = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)
        # Use only routes of upstream Hermes, not of the fork
        self.upstream_only = (
            PARAMS.api.hermes_upstream_only
            if upstream_only is None
            else upstream_only
        )
        # Results of the upstream-only workaround, shared between callers
        self._once_cache: dict[Hashable, asyncio.Task] = {}

    async def _get(self, path: str, **kwargs) -> httpx2.Response:
        """\
Wrapper for requests.get that prepends the known url and the API route prefix
and raises an exception on non-200 responses.
"""
        kwargs["headers"] = {**kwargs.get("headers", {})}
        kwargs["headers"]["Accept"] = "application/json"
        url = self.url.rstrip("/") + "/" + self.ROUTE_PREFIX + path

        async with self.__limit:
            try:
                response = await self._get_with_retries(url, **kwargs)
            except Exception as e:
                self.logger.error(
                    f"Could not connect to Hermes API: {e}", exc_info=e
                )
                raise

        if not response.status_code < 400:
            self.logger.error(
                f"Request failed: {response.status_code} for {response.url}"
            )
            raise SnomedRequestError(
                f"Hermes API returned {response.status_code} status code",
                response,
            )

        return response

    @retry_fixed
    async def _get_with_retries(self, *args, **kwargs) -> httpx2.Response:
        response = await self.async_client.get(*args, **kwargs, timeout=120)
        self.logger.debug("Success for %s", response.url)
        return response

    async def ping(self) -> bool:
        self.logger.debug("Getting Hermes status")
        status = (await self._get("status")).json()
        self.logger.info(
            f"Hermes {status['version']}: " + "; ".join(status["releases"])
        )
        return True

    async def get_mrcm_entries(self) -> list[MRCMDomainRefsetEntry]:
        response = await self._get("mrcm-domains")

        entries = [
            item
            for item in response.json()
            if SCTID(item["referencedComponentId"]) in WHITELISTED_SUPERTYPES
        ]

        async def term(item: dict) -> str:
            if pt := item.get("pt"):
                return pt["term"]
            preferred = await self._get(
                f"concepts/{item['referencedComponentId']}/preferred"
            )
            return preferred.json()["term"]

        terms = await asyncio.gather(*map(term, entries))
        return [mrcm_entry_from_json(i, t) for i, t in zip(entries, terms)]

    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        extended, properties = await asyncio.gather(
            self._get(f"concepts/{sctid}/extended"),
            self._get(f"concepts/{sctid}/properties"),
        )
        return concept_from_json(extended.json(), properties.json())

    async def _fetch_concepts(self, sctids: set[SCTID]) -> dict[SCTID, Concept]:
        async def fetch(sctid: SCTID) -> Concept | None:
            try:
                return await self._fetch_concept(sctid)
            except SnomedRequestError as e:
                if e.response.status_code == 404:
                    return None  # Unknown concepts are left out
                raise

        concepts = await asyncio.gather(*map(fetch, sctids))
        return {c.sctid: c for c in concepts if c is not None}

    async def get_attribute_suggestions(
        self, parent_ids: Iterable[SCTID]
    ) -> dict[SCTID, AttributeConstraints]:
        if self.upstream_only:
            return await self._upstream_attribute_suggestions(parent_ids)

        response = await self._get(
            "mrcm-domain-attributes",
            params={
                "parentId": [*parent_ids],
                "proximalPrimitiveModeling": "true",
            },
        )

        items = map(suggested_items_only, response.json())
        return {
            SCTID(item["conceptId"]): attribute_constraints_from_json(item)
            for item in items
            if SCTID(item["conceptId"]) != IS_A  # Exclude hierarchy
            and item["attributeDomain"]  # Applies to suggested content
        }

    async def _once(self, key: Hashable, make: Callable[[], Awaitable]):
        """\
Await `make()` once per key: later and concurrent callers share the result.
"""
        if key not in self._once_cache:
            self._once_cache[key] = asyncio.ensure_future(make())
        try:
            return await self._once_cache[key]
        except BaseException:
            self._once_cache.pop(key, None)  # Failures are not remembered
            raise

    async def _refset_ids(self, root: int) -> set[int]:
        response = await self._get("expand", params={"ecl": f"<<{root}"})
        return {int(item["conceptId"]) for item in response.json()}

    async def _attribute_rows(self) -> list[dict]:
        # `^X` matches direct members only, hence `^(<<X)`
        response = await self._get(
            "expand",
            params={
                "ecl": f"^(<<{MRCM_ATTRIBUTE_DOMAIN_REFSET}) "
                "{{ d active = true }}",
                "preferred": "true",
            },
            headers={"Accept-Language": "en-US"},
        )
        return response.json()

    async def _attribute_refset_items(
        self, attribute: int
    ) -> tuple[list[dict], list[dict]]:
        """\
Active attribute domain and range items of an attribute, the latest per
(domain,) content type. The refsets of a concept are a mixed list: items are
told apart by their refset only.
"""
        domain_refsets, range_refsets = await asyncio.gather(
            self._once(
                "domain refsets",
                lambda: self._refset_ids(MRCM_ATTRIBUTE_DOMAIN_REFSET),
            ),
            self._once(
                "range refsets",
                lambda: self._refset_ids(MRCM_ATTRIBUTE_RANGE_REFSET),
            ),
        )
        response = await self._get(f"concepts/{attribute}/refsets")

        domain: dict[tuple, dict] = {}
        range_: dict[tuple, dict] = {}
        for item in response.json():
            if not item.get("active"):
                continue
            if item.get("refsetId") in domain_refsets:
                store, key = domain, (item["domainId"], item["contentTypeId"])
            elif item.get("refsetId") in range_refsets:
                store, key = range_, (item["contentTypeId"],)
            else:
                continue
            kept = store.get(key)
            if kept is None or item["effectiveTime"] > kept["effectiveTime"]:
                store[key] = item
        return [*domain.values()], [*range_.values()]

    async def _applicable_domains(
        self, parent_ids: frozenset[SCTID]
    ) -> set[int]:
        """\
Domains whose proximal primitive constraint matches any of the parents.
"""
        domains = await self._once(
            "domains",
            lambda: self._get("mrcm-domains"),
        )

        async def applies(domain: dict) -> int | None:
            for chunk in itertools.batched(
                sorted(parent_ids), self.MAX_INTERSECT_CONCEPTS
            ):
                if await self._intersect(
                    domain["proximalPrimitiveConstraint"], chunk
                ):
                    return int(domain["referencedComponentId"])
            return None

        active = [d for d in domains.json() if d.get("active")]
        return {d for d in await asyncio.gather(*map(applies, active)) if d}

    async def _upstream_attribute_suggestions(
        self, parent_ids: Iterable[SCTID]
    ) -> dict[SCTID, AttributeConstraints]:
        """\
Equivalent of `/mrcm-domain-attributes` with proximal primitive modeling, built
from routes of upstream Hermes only.
"""
        parents = frozenset(parent_ids)
        rows, domains = await asyncio.gather(
            self._once("attributes", self._attribute_rows),
            self._once(
                ("domains", parents), lambda: self._applicable_domains(parents)
            ),
        )
        # Rows are used as returned: the server is not made out cleaner
        rows = [r for r in rows if SCTID(r["conceptId"]) != IS_A]
        items = await asyncio.gather(
            *(
                self._once(
                    ("refsets", r["conceptId"]),
                    lambda r=r: self._attribute_refset_items(r["conceptId"]),
                )
                for r in rows
            )
        )

        suggestions: dict[SCTID, AttributeConstraints] = {}
        for row, (domain_items, range_items) in zip(rows, items):
            domain_items = [
                d
                for d in domain_items
                if d["domainId"] in domains
                and d["contentTypeId"] in SUGGESTED_CONTENT_TYPES
            ]
            if not domain_items:
                continue
            suggestions[SCTID(row["conceptId"])] = (
                attribute_constraints_from_json(
                    {
                        "conceptId": row["conceptId"],
                        "pt": {"term": row["preferredTerm"]},
                        "attributeDomain": domain_items,
                        "attributeRange": [
                            r
                            for r in range_items
                            if r["contentTypeId"] in SUGGESTED_CONTENT_TYPES
                        ],
                    }
                )
            )
        return suggestions

    async def get_concept_children(
        self,
        parent: SCTID,
        require_property: Mapping[str, JsonPrimitive] | None = None,
    ) -> dict[SCTID, SCTDescription]:
        if require_property is not None:
            raise NotImplementedError(
                "Hermes cannot filter children by property"
            )

        response = await self._get("expand", params={"ecl": f"<!{parent}"})

        # One item per matching description; the preferred term repeats
        return {
            SCTID(item["conceptId"]): SCTDescription(
                item.get("preferredTerm") or item["term"]
            )
            for item in response.json()
        }

    async def _intersect(self, ecl: str, sctids: Iterable[SCTID]) -> set[SCTID]:
        response = await self._get(
            "intersect", params={"ecl": ecl, "conceptId": [*sctids]}
        )
        return {SCTID(c) for c in response.json()}

    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        return bool(await self._intersect(f"<{parent}", [child]))

    async def _filter_descendants(
        self, candidates: set[SCTID], parents: set[SCTID]
    ) -> set[SCTID]:
        remaining = set(candidates)
        for bad_batch in itertools.batched(
            sorted(parents), self.MAX_BAD_PARENT_QUERY
        ):
            expression = " OR ".join(f"<{b_p}" for b_p in bad_batch)
            for chunk in itertools.batched(
                sorted(remaining), self.MAX_INTERSECT_CONCEPTS
            ):
                remaining -= await self._intersect(expression, chunk)
            if not remaining:
                break

        return set(candidates) - remaining
