import datetime
import itertools
import json
from collections.abc import Iterable, Mapping

import httpx2

from bouzyges.models import (
    AttributeConstraints,
    Concept,
    MRCMDomainRefsetEntry,
)
from bouzyges.utils.constants.sctid import (
    IS_A,
    MRCM_DOMAIN_REFERENCE_SET_ECL,
    WHITELISTED_SUPERTYPES,
)
from bouzyges.utils.decorators import (
    SNOMED_RETRIES,
    TRANSIENT_STATUSES,
    bounded_retry,
    fail_fast,
    request_timeout,
)
from bouzyges.utils.exceptions import (
    SnomedAPIError,
    SnomedRequestError,
)
from bouzyges.utils.types import (
    SCTID,
    BranchPath,
    JsonPrimitive,
    SCTDescription,
    Url,
)

from .base import SnomedAPI


class SnowstormAPI(SnomedAPI):
    TARGET_CODESYSTEM = "SNOMEDCT"
    PAGINATION_STEP = 100
    MAX_BAD_PARENT_QUERY = 32

    def __init__(
        self,
        url: Url,
        http_client: httpx2.AsyncClient | None = None,
    ):
        super().__init__(url, http_client)

    async def ping(self) -> bool:
        self.logger.debug("Getting Snowstorm version and branch path")
        # Get the main branch path (and try connecting)
        try:
            with fail_fast():
                version = await self.get_version()
                self.logger.info("Snowstorm Version: " + version)
                self.branch_path: BranchPath = await self.get_main_branch_path()
        except Exception as e:
            self.logger.error(
                f"Could not get branch from Snowstorm API: {e}", exc_info=e
            )
            raise
        # Log the version
        self.logger.info("Using branch path: " + self.branch_path)
        return True

    def _join_url(self, path: str) -> str:
        return self.url.rstrip("/") + "/" + path.lstrip("/")

    async def _get(self, *args, **kwargs) -> httpx2.Response:
        """\
Wrapper for requests.get that prepends known url and
raises an exception on non-200 responses.
"""
        # Include the known url
        if "url" not in kwargs:
            args = (self._join_url(args[0]), *args[1:])
        else:
            kwargs["url"] = self._join_url(kwargs["url"])

        kwargs["headers"] = kwargs.get("headers", {})
        kwargs["headers"]["Accept"] = "application/json"

        try:
            response = await self._get_with_retries(*args, **kwargs)
        except Exception as e:
            self.logger.error(
                f"Request to Snowstorm API failed: {e}", exc_info=e
            )
            raise

        if not response.status_code < 400:
            self.logger.error(
                f"Request failed: {response.status_code} for {response.url}"
            )
            try:
                body = json.dumps(response.json(), indent=2)
            except ValueError:
                body = response.text
            self.logger.error(f"Response: {body}")
            raise SnomedRequestError.from_response(response)

        return response

    @bounded_retry(SNOMED_RETRIES)
    async def _get_with_retries(self, *args, **kwargs) -> httpx2.Response:
        response = await self.async_client.get(
            *args, **kwargs, timeout=request_timeout(120)
        )
        if response.status_code in TRANSIENT_STATUSES:
            raise SnomedRequestError(
                f"SNOMED CT server returned {response.status_code} status code",
                response,
            )
        self.logger.debug("Success for %s", response.url)
        return response

    async def _get_collect(self, *args, **kwargs) -> list:
        """\
Wrapper for requests.get that collects all items from a paginated response.
"""
        # TODO: request multiple pages in parallel if possible
        total = None
        offset = 0
        step = self.PAGINATION_STEP
        collected_items = []

        while total is None or offset < total:
            kwargs["params"] = kwargs.get("params", {})
            kwargs["params"]["offset"] = offset
            kwargs["params"]["limit"] = step

            response = await self._get(*args, **kwargs)

            collected_items.extend(response.json()["items"])
            total = response.json()["total"]
            offset += step

        return collected_items

    async def get_version(self) -> str:
        response = await self._get("version")
        return response.json()["version"]

    async def get_release_date(self) -> datetime.date | None:
        response = await self._get("codesystems")
        for codesystem in response.json()["items"]:
            if codesystem["shortName"] == self.TARGET_CODESYSTEM:
                version = codesystem.get("latestVersion") or {}
                if date := version.get("effectiveDate"):
                    return datetime.date.fromisoformat(str(date))
        return None

    async def get_main_branch_path(self) -> BranchPath:
        # Get codesystems and look for a target
        response = await self._get("codesystems")

        for codesystem in response.json()["items"]:
            if codesystem["shortName"] == self.TARGET_CODESYSTEM:
                # TODO: double-check by module contents
                return BranchPath(codesystem["branchPath"])

        raise SnomedAPIError(
            f"Target codesystem {self.TARGET_CODESYSTEM} is not present"
        )

    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        response = await self._get(
            url=f"browser/{self.branch_path}/concepts/{sctid}",
            params={"activeFilter": True},
        )
        return Concept.from_json(response.json())

    async def _fetch_concepts(self, sctids: set[SCTID]) -> dict[SCTID, Concept]:
        response = await self._get_collect(
            url=f"browser/{self.branch_path}/concepts",
            params={"activeFilter": True, "conceptIds": list(sctids)},
        )

        out: dict[SCTID, Concept] = {}
        for concept in (Concept.from_json(json_) for json_ in response):
            out[concept.sctid] = concept

        return out

    async def get_branch_info(self) -> dict:
        response = await self._get(f"branches/{self.branch_path}")
        return response.json()

    async def get_attribute_suggestions(
        self, parent_ids: Iterable[SCTID]
    ) -> dict[SCTID, AttributeConstraints]:
        response = await self._get(
            url="mrcm/" + self.branch_path + "/domain-attributes",
            params={
                "parentIds": [*parent_ids],
                "proximalPrimitiveModeling": True,  # Maybe?
                # Filter post-coordination for now
                "contentType": "ALL",
            },
        )

        return {
            SCTID(attr["id"]): AttributeConstraints.from_json(attr)
            for attr in response.json()["items"]
            if SCTID(attr["id"]) != IS_A  # Exclude hierarchy
        }

    async def get_mrcm_entries(self) -> list[MRCMDomainRefsetEntry]:
        domain_entries = await self._get_collect(
            url=f"{self.branch_path}/members",
            params={
                "referenceSet": MRCM_DOMAIN_REFERENCE_SET_ECL,
                "active": True,
            },
        )
        return [
            MRCMDomainRefsetEntry.from_json(entry)
            for entry in domain_entries
            if SCTID(entry["referencedComponent"]["conceptId"])
            in WHITELISTED_SUPERTYPES
        ]

    async def get_concept_children(
        self,
        parent: SCTID,
        require_property: Mapping[str, JsonPrimitive] | None = None,
    ) -> dict[SCTID, SCTDescription]:
        response = await self._get(
            url=f"browser/{self.branch_path}" + f"/concepts/{parent}/children",
        )

        children: dict[SCTID, SCTDescription] = {}
        for child in response.json():
            skip: bool = (require_property is not None) and not all(
                child.get(k) == v for k, v in require_property.items()
            )
            if not skip:
                id = SCTID(child["conceptId"])
                term = SCTDescription(child["pt"]["term"])
                children[id] = term

        return children

    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        response = await self._get(
            url=f"{self.branch_path}/concepts/",
            params={
                "ecl": f"<{parent}",  # Is a subtype of
                "conceptIds": [child],  # limit to known child
            },
        )

        return bool(response.json()["total"])  # Should be 1 or 0

    async def _filter_descendants(
        self, candidates: set[SCTID], parents: set[SCTID]
    ) -> set[SCTID]:
        remaining = set(candidates)
        # Batch request, because Snowstorm hates long urls
        for bad_batch in itertools.batched(parents, self.MAX_BAD_PARENT_QUERY):
            expression = " OR ".join(f"<{b_p}" for b_p in sorted(bad_batch))
            actual_children = await self._get_collect(
                url=f"{self.branch_path}/concepts/",
                params={
                    "activeFilter": True,
                    "ecl": expression,
                    "returnIdOnly": True,
                    "conceptIds": sorted(remaining),  # limit to known children
                },
            )
            remaining -= set(SCTID(c) for c in actual_children)
            if not remaining:
                break

        return set(candidates) - remaining

    async def _ppp_direct(self, concept: SCTID) -> set[SCTID]:
        """Ask the server for stated parents."""
        response = await self._get(
            f"{self.branch_path}/concepts/{concept}/authoring-form",
        )

        out: set[SCTID] = set()
        for parent in response.json()["concepts"]:
            sctid = SCTID(parent["id"])
            if parent["primitive"]:
                out.add(sctid)
            else:
                out |= await self.get_concept_ppp(sctid)

        return out
