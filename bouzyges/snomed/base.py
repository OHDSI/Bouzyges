from __future__ import annotations

import abc
import asyncio
import datetime
import itertools
import re
from collections.abc import Collection, Iterable, Mapping

import httpx2

from bouzyges.models import (
    AttributeConstraints,
    AttributeRelationship,
    Concept,
    MRCMDomainRefsetEntry,
    SemanticPortrait,
)
from bouzyges.utils.constants.sctid import DRUG_DOMAINS, ROOT_CONCEPT
from bouzyges.utils.exceptions import (
    BouzygesError,
    SnomedAPIError,
    SnomedRequestError,
)
from bouzyges.utils.logger import LOGGER
from bouzyges.utils.types import (
    SCTID,
    ECLExpression,
    JsonPrimitive,
    SCTDescription,
    Url,
)


def overlap_warning(child: Concept, parent: Concept) -> str:
    return (
        f"Entry domain '{child.pt}' ({child.sctid}) is a subtype of "
        f"'{parent.pt}' ({parent.sctid}): the model picks between them"
    )


class SnomedAPI(abc.ABC):
    """\
Interface to a SNOMED CT terminology server.

Holds the logic that does not depend on the server (caches, PPP walk,
subsumption checks of portraits) and declares the primitives every backend
implements.
"""

    CONTENT_TYPE_PREFERENCE = "NEW_PRECOORDINATED", "PRECOORDINATED", "ALL"

    def __init__(
        self,
        url: Url,
        http_client: httpx2.AsyncClient | None = None,
    ):
        # Debug
        self.__start_time = datetime.datetime.now()
        self.logger = LOGGER.getChild(self.__class__.__name__)
        self.url: Url = url
        self.mrcm_entries: list[MRCMDomainRefsetEntry] = []
        # Where terms start from, see load_entry_domains
        self.entry_domains: list[Concept] = []

        self.logger.debug(
            f"{self.__class__.__name__} URL: {self.url}; "
            "initializing async client"
        )
        self.async_client = http_client or httpx2.AsyncClient()
        self.logger.info(f"{self.__class__.__name__} client initialized")

        # Cache repetitive queries
        self._concepts_cache: dict[SCTID, Concept] = {}
        self._subsumptions_cache: dict[tuple[SCTID, SCTID], bool] = {}
        # PPP of every concept visited, plus lookups still running
        self.__ppp_cache: dict[SCTID, frozenset[SCTID]] = {}
        self.__ppp_pending: dict[SCTID, asyncio.Task] = {}

    @classmethod
    async def init(
        cls,
        url: Url,
        http_client: httpx2.AsyncClient,
    ) -> SnomedAPI:
        api = cls(url, http_client)

        api.logger.info("Testing connection...")
        await api.ping()
        api.logger.info("Connection successful")

        # Load MRCM entries
        api.logger.info("Loading MRCM Domain Reference Set entries")
        api.mrcm_entries = await api.get_mrcm_entries()
        api.logger.info(f"Total entries: {len(api.mrcm_entries)}")

        entries_msg = ["MRCM entries:"]
        for entry in api.mrcm_entries:
            entries_msg.append(" - " + entry.term + ":")
            entries_msg.append("    - " + entry.domain_constraint)
            entries_msg.append("    - " + entry.guide_link)
        api.logger.debug("\n".join(entries_msg))

        return api

    ## Backend primitives
    @abc.abstractmethod
    async def ping(self) -> bool:
        """Check the connection; raise if the server is unusable."""

    async def check_server(self) -> None:
        """Raise if the server does not answer, in the middle of a run."""
        await self.ping()

    async def get_release_date(self) -> datetime.date | None:
        """\
Effective date of the SNOMED CT release served, None if unknown.
"""
        return None

    @abc.abstractmethod
    async def get_mrcm_entries(self) -> list[MRCMDomainRefsetEntry]:
        """\
MRCM domain entries of the supertypes in WHITELISTED_SUPERTYPES, under which the
Editorial Guide files its definitions.
"""

    @abc.abstractmethod
    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        """Get one concept; no caching."""

    @abc.abstractmethod
    async def _fetch_concepts(self, sctids: set[SCTID]) -> dict[SCTID, Concept]:
        """Get many concepts; no caching."""

    @abc.abstractmethod
    async def get_concept_children(
        self,
        parent: SCTID,
        require_property: Mapping[str, JsonPrimitive] | None = None,
    ) -> dict[SCTID, SCTDescription]:
        """Get direct children of a concept with their preferred terms."""

    @abc.abstractmethod
    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        """Is the child a proper descendant of the parent? Not cached."""

    @abc.abstractmethod
    async def _filter_descendants(
        self, candidates: set[SCTID], parents: set[SCTID]
    ) -> set[SCTID]:
        """The candidates that descend from any of the parents."""

    @abc.abstractmethod
    async def get_attribute_suggestions(
        self, parent_ids: Iterable[SCTID]
    ) -> dict[SCTID, AttributeConstraints]:
        """MRCM attributes applicable under the parents, with their ranges."""

    ## Shared logic
    async def find_entry_domains(
        self, sctids: Iterable[int]
    ) -> tuple[dict[int, Concept], dict[int, str]]:
        """\
The concepts that can start a term, and what is wrong with the other SCTIDs.
"""
        found: dict[int, Concept] = {}
        problems: dict[int, str] = {}
        for sctid in sctids:
            try:
                concept = await self.get_concept(SCTID(sctid))
            except SnomedRequestError as e:
                # Anything else is trouble with the server, not the SCTID
                if e.response.status_code not in (400, 404):
                    raise
                problems[sctid] = "Not found"
            except SnomedAPIError:
                problems[sctid] = "Not an active concept"
            else:
                if concept.active:
                    found[sctid] = concept
                else:
                    problems[sctid] = "Inactive concept"
        return found, problems

    async def find_overlaps(
        self, concepts: Iterable[Concept]
    ) -> list[tuple[Concept, Concept]]:
        """Pairs of which the first is a subtype of the second."""
        return [
            (child, parent)
            for child, parent in itertools.permutations(concepts, 2)
            if await self.is_concept_descendant_of(
                child.sctid, parent.sctid, self_is_parent=False
            )
        ]

    async def entry_domain_warnings(
        self, concepts: Collection[Concept]
    ) -> list[str]:
        """What may go wrong with terms that start from these concepts."""
        warnings = [
            overlap_warning(*pair)
            for pair in await self.find_overlaps(concepts)
        ]
        for concept in concepts:
            # Terms reach the drug domain from below it and from above
            reached = [
                f"{name} ({domain})"
                for domain, name in DRUG_DOMAINS.items()
                if await self.is_concept_descendant_of(concept.sctid, domain)
                or await self.is_concept_descendant_of(domain, concept.sctid)
            ]
            if reached:
                warnings.append(
                    f"Entry domain '{concept.pt}' ({concept.sctid}) takes in "
                    f"{' and '.join(reached)}, which have numeric attributes: "
                    "such terms can fail"
                )
        return warnings

    async def load_entry_domains(self, sctids: Iterable[int]) -> None:
        """Set where terms start from; raise if an SCTID can not be used."""
        found, problems = await self.find_entry_domains(sctids)
        if problems:
            raise BouzygesError(
                "Can not start terms from these SCTIDs: "
                + "; ".join(f"{k}: {v}" for k, v in problems.items())
            )
        # A stable order, whatever the order they were written in
        self.entry_domains = [found[k] for k in sorted(found)]
        for concept in self.entry_domains:
            self.logger.info(f"Entry domain: {concept.sctid} {concept.pt}")
        for warning in await self.entry_domain_warnings(self.entry_domains):
            self.logger.warning(warning)

    async def get_concept(self, sctid: SCTID) -> Concept:
        """\
Get full concept information.
"""
        if sctid not in self._concepts_cache:
            self._concepts_cache[sctid] = await self._fetch_concept(sctid)
        return self._concepts_cache[sctid]

    async def get_concepts(
        self, sctids: Iterable[SCTID]
    ) -> dict[SCTID, Concept]:
        sctids = set(sctids)
        missing = sctids - self._concepts_cache.keys()
        if missing:
            self._concepts_cache.update(await self._fetch_concepts(missing))

        return {
            sctid: self._concepts_cache[sctid]
            for sctid in sctids
            if sctid in self._concepts_cache
        }

    async def _range_constraint_to_parents(
        self,
        rc: ECLExpression,
    ) -> dict[SCTID, SCTDescription]:
        """\
The concepts whose descendants-or-self make up the range.

This is an extremely naive implementation that assumes that the range constraint
is always a disjunction of concepts, each as `<< X`, `< X` or a bare `X`. A
`< X` leaves X itself out, so its children stand for it.

As I am not expecting to have to parse ECL anywhere else now, this will have to
do
"""
        # TODO: Hook up to the ECL parser

        # Check the assumption; if it fails, raise an error
        OPERATOR = r"(?P<operator><<? )?"
        SCTID_ = r"(?P<sctid>\d{6,}) "  # Intentional capture group
        TERM_ = r"\|(?P<term>[^|]+?) \([A-Za-z][A-Za-z0-9+\/ ]*\)\|"
        concept_constraint = re.compile(OPERATOR + SCTID_ + TERM_)

        parents: dict[SCTID, SCTDescription] = {}
        below: set[SCTID] = set()
        included: set[SCTID] = set()
        for part in rc.split(" OR "):
            matched = concept_constraint.fullmatch(part)
            if not matched:
                self.logger.error(
                    f"{rc} is not a simple disjunction of SCTIDs!"
                )
                raise NotImplementedError

            sctid = SCTID(matched.group("sctid"))
            if matched.group("operator") == "< ":
                below.add(sctid)
            else:
                included.add(sctid)
                parents[sctid] = SCTDescription(matched.group("term"))

        # Unless `<< X` or `X` takes X in after all
        for sctid in sorted(below - included):
            parents.update(await self.get_concept_children(sctid))

        # If there is more than one available parent, remove the root
        # Only seen in post-coordination ranges so far, but just in case
        if len(parents) > 1:
            parents.pop(ROOT_CONCEPT, None)

        return parents

    async def get_attribute_values(
        self, portrait: SemanticPortrait, attribute: SCTID
    ) -> dict[SCTID, SCTDescription]:
        # First, obtain the range constraints
        ranges = portrait.relevant_constraints[attribute].attribute_range

        # Choose preferred content type; ranges are unordered, so pick the
        # smallest range constraint to stay deterministic
        for ctype in self.CONTENT_TYPE_PREFERENCE:
            matching = [r for r in ranges if r.contentType == ctype]
            if not matching:
                continue
            if len(matching) > 1:
                self.logger.warning(
                    f"{len(matching)} {ctype} ranges for {attribute}; "
                    "choosing the smallest range constraint"
                )
            chosen = min(matching, key=lambda r: r.range_constraint)
            return await self._range_constraint_to_parents(
                chosen.range_constraint
            )

        # No range of allowed content types found!
        self.logger.warning(f"No range constraint found for {attribute}")
        return {}

    async def is_concept_descendant_of(
        self,
        child: SCTID,
        parent: SCTID,
        self_is_parent: bool = True,
    ) -> bool:
        """\
Implements a subsumption check for concepts in the SNOMED CT hierarchy.
Returns True if the child is a descendant of the parent, and False otherwise.

See: https://confluence.ihtsdotools.org/display/DOCTSG/4.5+Get+and+Test+\
Concept+Subtypes+and+Supertypes
"""
        if child == parent:
            return self_is_parent

        if (child, parent) not in self._subsumptions_cache:
            self._subsumptions_cache[
                (child, parent)
            ] = await self._is_descendant_of(child, parent)
        return self._subsumptions_cache[(child, parent)]

    async def filter_bad_descendants(
        self, children: Iterable[SCTID], bad_parents: Collection[SCTID]
    ) -> set[SCTID]:
        """\
Filter out children that are descendants of bad parents and return the rest.
"""
        if not bad_parents:
            return set(children)

        # First, remove the direct matches and cached hits
        out = set(children) - set(bad_parents)
        known_bad = set()
        for child, bad_parent in itertools.product(out, bad_parents):
            if self._subsumptions_cache.get((child, bad_parent)):
                known_bad.add(child)
        out -= known_bad

        if not out:
            return out

        # This function results in modification of the bad_parents set;
        # It also runs asynchronoously and will also read the bad_parents set;
        # So we need to make a copy of the set now.
        # TODO: Reconsider running this function in parallel. It may be faster
        # because the target set will shrink each iteration.
        return out - await self._filter_descendants(out, set(bad_parents))

    async def is_attr_val_descendant_of(
        self, child: AttributeRelationship, parent: AttributeRelationship
    ) -> bool:
        """\
Check if the child attribute-value pair is a subtype of the parent.
"""
        # This is actually faster synchronously
        if not await self.is_concept_descendant_of(
            child.attribute, parent.attribute
        ):
            return False

        return await self.is_concept_descendant_of(child.value, parent.value)

    async def remove_redundant_ancestors(
        self, portrait: SemanticPortrait
    ) -> None:
        """\
Remove ancestors that are descendants of other ancestors.
"""
        redundant_ancestors = set()
        ancestor_matrix = itertools.permutations(portrait.ancestor_anchors, 2)

        async def check_pair(pair):
            ancestor, other = pair
            if await self.is_concept_descendant_of(other, ancestor):
                redundant_ancestors.add(ancestor)

        await asyncio.gather(*map(check_pair, ancestor_matrix))

        portrait.ancestor_anchors -= redundant_ancestors

    async def get_concept_ppp(self, concept: SCTID) -> set[SCTID]:
        """\
Get a concept's Proximal Primitive Parents: for each parent, the parent itself
if primitive, otherwise the PPP of that parent. Results are cached for every
concept visited, so descendants sharing an ancestor reuse its result.
"""
        if concept not in self.__ppp_cache:
            if concept not in self.__ppp_pending:
                self.__ppp_pending[concept] = asyncio.ensure_future(
                    self.__discover_ppp(concept)
                )
            await self.__ppp_pending[concept]
        return set(self.__ppp_cache[concept])

    async def __discover_ppp(self, concept: SCTID) -> None:
        try:
            self.__ppp_cache[concept] = frozenset(
                await self._ppp_direct(concept)
            )
        finally:
            del self.__ppp_pending[concept]

    async def _ppp_direct(self, concept: SCTID) -> set[SCTID]:
        """Walk inferred 'Is a' parents client-side. Backends may override."""
        parents = (await self.get_concept(concept)).parents
        out: set[SCTID] = set()
        defined_parents: list[SCTID] = []
        for parent in (await self.get_concepts(parents)).values():
            if parent.defined:
                defined_parents.append(parent.sctid)
            else:
                out.add(parent.sctid)

        for ppp in await asyncio.gather(
            *(self.get_concept_ppp(parent) for parent in defined_parents)
        ):
            out |= ppp

        return out

    async def check_inferred_subsumption(
        self, parent_predicate: Concept, portrait: SemanticPortrait
    ) -> bool:
        """\
Check if the particular portrait can be a subtype of a parent concept.

Note that subsumption is checked for concepts regardless of definition status;
Primitive concepts will report subsumption as True, but it needs to be confirmed
manually/with LLM.
"""
        self.logger.debug(
            "Checking subsumption for "
            + portrait.source_term
            + " under "
            + parent_predicate.pt
        )

        # To be considered eligible as a descendant, all the predicate's PPP
        # must be ancestors of at least one anchor
        unmatched_predicate_ppp: set[SCTID] = await self.get_concept_ppp(
            parent_predicate.sctid
        )

        for anchor in portrait.ancestor_anchors:
            if not unmatched_predicate_ppp:
                # All matched, escape early
                continue
            anchor_matched_ppp = set()

            for ppp in unmatched_predicate_ppp:
                if await self.is_concept_descendant_of(anchor, ppp):
                    anchor_matched_ppp.add(ppp)

            unmatched_predicate_ppp -= anchor_matched_ppp

        if unmatched_predicate_ppp:
            self.logger.debug(
                f"Does not satisfy {len(unmatched_predicate_ppp)} "
                f"PPP constraints"
            )
            return False

        # For now, we do not worry about the groups; we may have to once
        # we allow multiple of a same attribute
        unmatched_concept_relationships: set[AttributeRelationship] = set()
        for group in parent_predicate.groups:
            unmatched_concept_relationships |= group.relationships
        unmatched_concept_relationships |= parent_predicate.ungrouped

        # TODO: asyncify
        for av in portrait.attributes.items():
            p_rel = AttributeRelationship(*av)
            matched_attr: set[AttributeRelationship] = set()
            for c_rel in unmatched_concept_relationships:
                if await self.is_attr_val_descendant_of(p_rel, c_rel):
                    matched_attr.add(c_rel)
            unmatched_concept_relationships -= matched_attr
            if not unmatched_concept_relationships:
                # Escape early if all relationships are matched
                break

        if unmatched := len(unmatched_concept_relationships):
            msg = [f"Does not satisfy {unmatched} attribute constraints:"]
            for rel in unmatched_concept_relationships:
                msg.append(f" - {rel.attribute} = {rel.value}")
            self.logger.debug("\n".join(msg))
            return False

        self.logger.debug("All constraints are satisfied")
        if not parent_predicate.defined:
            self.logger.debug(
                "Concept is primitive: subsumption must be confirmed manually"
            )
        return True
