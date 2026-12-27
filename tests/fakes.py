"""Shared in-process fakes and builders for the unit tests."""

from collections.abc import Iterable

from bouzyges.models import (
    AttributeConstraints,
    AttributeGroup,
    AttributeRange,
    AttributeRelationship,
    Concept,
)
from bouzyges.snomed import SnomedAPI
from bouzyges.utils.types import SCTID, SCTDescription


def make_concept(
    sctid: int,
    *,
    defined: bool = False,
    parents: Iterable[int] = (),
    ungrouped: Iterable[tuple[int, int]] = (),
    groups: Iterable[Iterable[tuple[int, int]]] = (),
) -> Concept:
    def rels(pairs):
        return frozenset(
            AttributeRelationship(SCTID(a), SCTID(v)) for a, v in pairs
        )

    return Concept(
        sctid=SCTID(sctid),
        pt=SCTDescription(f"pt{sctid}"),
        fsn=SCTDescription(f"fsn{sctid}"),
        groups=frozenset(AttributeGroup(rels(g)) for g in groups),
        ungrouped=rels(ungrouped),
        defined=defined,
        parents=frozenset(SCTID(p) for p in parents),
    )


def make_range(attr: int, rc: str, content_type: str = "ALL") -> AttributeRange:
    return AttributeRange(
        sctid=SCTID(attr),
        pt=SCTDescription(f"pt{attr}"),
        range_constraint=rc,  # type: ignore[arg-type]
        attribute_rule="",  # type: ignore[arg-type]
        contentType=content_type,
    )


def make_constraints(
    attr: int, *ranges: AttributeRange
) -> AttributeConstraints:
    return AttributeConstraints(
        sctid=SCTID(attr),
        pt=SCTDescription(f"pt{attr}"),
        attribute_domain=frozenset(),
        attribute_range=frozenset(ranges),
    )


class HierarchyBackend(SnomedAPI):
    """\
In-memory backend over a {sctid: Concept} map. Subsumption walks the inferred
parents. Counts what the shared logic asks the backend for.
"""

    def __init__(self, concepts: Iterable[Concept]) -> None:
        super().__init__("http://unused.test/")
        self.hierarchy = {c.sctid: c for c in concepts}
        self.fetched: list[SCTID] = []
        self.descendant_checks: list[tuple[SCTID, SCTID]] = []
        self.filter_calls: list[tuple[set[SCTID], set[SCTID]]] = []

    async def ping(self) -> bool:
        return True

    async def get_mrcm_entries(self):
        return []

    async def _fetch_concept(self, sctid: SCTID) -> Concept:
        self.fetched.append(sctid)
        return self.hierarchy[sctid]

    async def _fetch_concepts(self, sctids) -> dict[SCTID, Concept]:
        self.fetched.extend(sctids)
        return {s: self.hierarchy[s] for s in sctids if s in self.hierarchy}

    async def get_concept_children(self, parent, require_property=None):
        return {
            c.sctid: c.pt
            for c in self.hierarchy.values()
            if parent in c.parents
        }

    def _ancestors(self, sctid: SCTID) -> set[SCTID]:
        seen: set[SCTID] = set()
        todo = [sctid]
        while todo:
            node = self.hierarchy.get(todo.pop())
            for parent in node.parents if node else ():
                if parent not in seen:
                    seen.add(parent)
                    todo.append(parent)
        return seen

    async def _is_descendant_of(self, child: SCTID, parent: SCTID) -> bool:
        self.descendant_checks.append((child, parent))
        return parent in self._ancestors(child)

    async def _filter_descendants(self, candidates, parents):
        self.filter_calls.append((set(candidates), set(parents)))
        return {c for c in candidates if self._ancestors(c) & set(parents)}

    async def get_attribute_suggestions(self, parent_ids):
        return {}
