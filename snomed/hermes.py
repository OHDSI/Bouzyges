import asyncio
import itertools
import re
from collections.abc import Iterable, Mapping

import httpx2

from models import (
    AttributeConstraints,
    AttributeGroup,
    AttributeRelationship,
    Concept,
    MRCMDomainRefsetEntry,
)
from utils.constants import IS_A, WHITELISTED_SUPERTYPES
from utils.decorators import retry_fixed
from utils.exceptions import SnomedRequestError
from utils.types import SCTID, JsonPrimitive, SCTDescription, Url

from .base import SnomedAPI

FSN_TYPE_ID = 900000000000003001
FULLY_DEFINED_ID = 900000000000073002

# MRCM content type reference sets, named as Snowstorm names them
CONTENT_TYPES = {
    723596005: "ALL",
    723594008: "PRECOORDINATED",
    723593002: "NEW_PRECOORDINATED",
    723595009: "POSTCOORDINATED",
}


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

    def content_type(entry: dict) -> str:
        return entry.get("contentType") or CONTENT_TYPES[entry["contentTypeId"]]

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
    ):
        super().__init__(url, http_client)
        self.__limit = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)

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
        response = await self._get(
            "mrcm-domain-attributes",
            params={
                "parentId": [*parent_ids],
                "proximalPrimitiveModeling": "true",
            },
        )

        return {
            SCTID(item["conceptId"]): attribute_constraints_from_json(item)
            for item in response.json()
            if SCTID(item["conceptId"]) != IS_A  # Exclude hierarchy
        }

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
