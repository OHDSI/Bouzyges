"""\
Backend that reads an RF2 Snapshot release itself, with no terminology server.
"""

import asyncio
import datetime
from collections.abc import Iterable, Mapping
from pathlib import Path

import httpx2

from bouzyges.models import (
    AttributeConstraints,
    AttributeGroup,
    AttributeRelationship,
    Concept,
    MRCMDomainRefsetEntry,
)
from bouzyges.utils.constants.sctid import WHITELISTED_SUPERTYPES
from bouzyges.utils.types import SCTID, JsonPrimitive, SCTDescription, Url

from .base import SnomedAPI
from .mrcm import latest_items, mrcm_entry_from_json, suggestions_from_items
from .rf2_release import RF2Error, RF2Release


class RF2API(SnomedAPI):
    """\
Serves active concepts of one RF2 release. `url` is the path to the `Snapshot`
directory, which `SnomedParameters.server_url` gives. Attribute suggestions follow `HermesAPI`'s upstream-only logic.
"""

    def __init__(
        self,
        url: Url,
        http_client: httpx2.AsyncClient | None = None,
    ):
        super().__init__(url, http_client)
        self._release: RF2Release | None = None

    @property
    def release(self) -> RF2Release:
        if self._release is None:
            raise RF2Error("The RF2 release is not loaded")
        return self._release

    async def check_server(self) -> None:
        """There is no server, and the release is loaded already."""

    async def ping(self) -> bool:
        """Load the release."""
        if not self.url.strip():
            raise RF2Error(
                "Set `snomed.rf2.filepath` to the path of an RF2 Snapshot "
                "directory"
            )
        path = Path(self.url.strip()).expanduser()
        self.logger.info(f"Loading RF2 release from {path}")
        # Off the event loop: parsing takes a while
        self._release = await asyncio.to_thread(RF2Release, path)
        self.logger.info(
            f"Loaded {len(self.release.sctids)} active concepts and "
            f"{self.release.relationship_count} active relationships"
        )
        return True

    async def get_release_date(self) -> datetime.date | None:
        return self.release.release_date

    def _index(self, sctid: int) -> int:
        if (index := self.release.index.get(sctid)) is None:
            raise RF2Error(f"{sctid} is not an active concept of the release")
        return index

    def _term(self, index: int) -> SCTDescription:
        """\
The fully specified name: unlike a preferred term, it says what is meant, such
as "and/or" for "and". Attributes lose their tag, as the Editorial Guide heads
their definitions without it.
"""
        return SCTDescription(
            self.release.fsn(index).removesuffix(" (attribute)")
        )

    def _pt(self, sctid: int) -> SCTDescription:
        return self._term(self._index(sctid))

    async def get_mrcm_entries(self) -> list[MRCMDomainRefsetEntry]:
        domains = sorted(
            (int(d["referencedComponentId"]), d) for d in self.release.domains
        )
        return [
            mrcm_entry_from_json(domain, self._pt(sctid))
            for sctid, domain in domains
            if sctid in WHITELISTED_SUPERTYPES
        ]

    def _concept(self, index: int) -> Concept:
        release = self.release
        groups: dict[int, set[AttributeRelationship]] = {}
        ungrouped: set[AttributeRelationship] = set()
        for attribute, value, group in release.attributes(index):
            rel = AttributeRelationship(SCTID(attribute), SCTID(value))
            if group == 0:
                ungrouped.add(rel)
            else:
                groups.setdefault(group, set()).add(rel)

        return Concept(
            sctid=SCTID(release.sctids[index]),
            pt=self._term(index),
            fsn=SCTDescription(release.fsn(index)),
            groups=frozenset(
                AttributeGroup(frozenset(g)) for g in groups.values()
            ),
            ungrouped=frozenset(ungrouped),
            defined=bool(release.defined[index]),
            parents=frozenset(map(SCTID, release.parents(index))),
        )

    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        return self._concept(self._index(sctid))

    async def _fetch_concepts(self, sctids: set[SCTID]) -> dict[SCTID, Concept]:
        # Unknown and inactive concepts are left out
        index = self.release.index
        return {
            s: self._concept(index[s]) for s in sorted(sctids) if s in index
        }

    async def get_concept_children(
        self,
        parent: SCTID,
        require_property: Mapping[str, JsonPrimitive] | None = None,
    ) -> dict[SCTID, SCTDescription]:
        if require_property is not None:
            raise NotImplementedError("RF2 cannot filter children by property")
        if (index := self.release.index.get(parent)) is None:
            return {}
        return {
            SCTID(child): self._pt(child)
            for child in sorted(self.release.children(index))
        }

    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        index = self.release.index
        if child not in index or parent not in index:
            return False
        return index[parent] in self.release.ancestors(index[child])

    async def _filter_descendants(
        self, candidates: set[SCTID], parents: set[SCTID]
    ) -> set[SCTID]:
        index = self.release.index
        targets = {index[p] for p in parents if p in index}
        return {
            c
            for c in candidates
            if c in index
            and not targets.isdisjoint(self.release.ancestors(index[c]))
        }

    async def get_attribute_suggestions(
        self, parent_ids: Iterable[SCTID]
    ) -> dict[SCTID, AttributeConstraints]:
        release = self.release
        parents = set(parent_ids)
        domains = {
            domain
            for domain, constraint in release.domain_constraints.items()
            if any(release.matches(constraint, p) for p in parents)
        }
        return suggestions_from_items(
            (
                (
                    attribute,
                    self._pt(attribute),
                    latest_items(items, "domainId", "contentTypeId"),
                    latest_items(
                        release.attribute_ranges.get(attribute, ()),
                        "contentTypeId",
                    ),
                )
                for attribute, items in sorted(
                    release.attribute_domains.items()
                )
                if attribute in release.index  # Active concepts only
            ),
            domains,
        )
