"""\
In-memory copy of the parts of an RF2 Snapshot release that Bouzyges needs:
active concepts, their en-US terms, inferred relationships and the MRCM.

The release is assumed to follow the International release specification.
Concepts are addressed by their row number (`index`) in ascending SCTID order.
Terms and attributes live in flat arrays; the graph holds 'Is a' edges only.
"""

import contextlib
import dataclasses
import datetime
import functools
import operator
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from utils.constants.sctid import FSN_TYPE_ID, FULLY_DEFINED_ID, IS_A
from utils.exceptions import SnomedAPIError

US_ENGLISH_REFSET = "900000000000509007"
PREFERRED = "900000000000548007"
# Module of the International Edition, its version dates the release
CORE_MODULE_ID = "900000000000207008"


class RF2Error(SnomedAPIError):
    """Raised when an RF2 release can not be used."""


def _find(snapshot: Path, pattern: str) -> Path:
    matches = sorted(snapshot.glob(pattern))
    if len(matches) != 1:
        found = ", ".join(m.name for m in matches) or "none"
        raise RF2Error(
            f"Expected exactly one file '{pattern}' in {snapshot}, "
            f"found: {found}"
        )
    return matches[0]


@contextlib.contextmanager
def _table(
    snapshot: Path, pattern: str, *columns: str
) -> Iterator[Iterator[tuple[str, ...]]]:
    """\
Rows of the only file matching `pattern`, as tuples of the requested columns
(at least two). Errors in reading a file, or in interpreting a row inside the
`with` block, are raised as RF2Error with the file and line number.
"""
    path = _find(snapshot, pattern)
    line = 1

    def rows(lines: Iterator[str], width: int, pick) -> Iterator:
        nonlocal line
        for line, text in enumerate(lines, start=2):
            fields = text.rstrip("\r\n").split("\t")
            if len(fields) != width:
                raise ValueError(f"expected {width} columns, got {len(fields)}")
            yield pick(fields)

    try:
        with open(path, encoding="utf-8", newline="\n") as file:
            header = next(file, "").rstrip("\r\n").split("\t")
            if missing := [c for c in columns if c not in header]:
                raise ValueError(f"missing column(s): {', '.join(missing)}")
            pick = operator.itemgetter(*map(header.index, columns))
            yield rows(file, len(header), pick)
    except OSError as e:
        raise RF2Error(f"Could not read {path}: {e}") from e
    except (ValueError, KeyError, OverflowError) as e:
        raise RF2Error(f"Could not parse {path}, line {line}: {e}") from e


def _records(
    snapshot: Path, pattern: str, *columns: str
) -> list[dict[str, str]]:
    """Active rows of a small file, as dictionaries, in member id order."""
    with _table(snapshot, pattern, "id", "active", *columns) as rows:
        return [
            dict(zip(columns, fields))
            for _id, active, *fields in sorted(rows)
            if active == "1"
        ]


@dataclasses.dataclass(frozen=True, slots=True)
class Constraint:
    """\
A MRCM domain constraint: `<< concept` or `^ refset`, the only shapes used.
"""

    operator: str
    concept: int

    @classmethod
    def parse(cls, ecl: str) -> Constraint:
        operator_, _, rest = ecl.strip().partition(" ")
        sctid, _, term = rest.strip().partition(" ")
        term = term.strip()
        if (
            operator_ not in ("<<", "^")
            or not sctid.isdecimal()
            or (
                term
                and not (term[0] == "|" and term.find("|", 1) == len(term) - 1)
            )
        ):
            raise RF2Error(f"Unsupported MRCM domain constraint: '{ecl}'")
        return cls(operator_, int(sctid))


class _Terms:
    """Strings of all concepts, packed into one buffer."""

    def __init__(self, terms: list[bytes]) -> None:
        self._offsets = array("q", [0])
        for term in terms:
            self._offsets.append(self._offsets[-1] + len(term))
        self._buffer = b"".join(terms)

    def __getitem__(self, index: int) -> str:
        start, end = self._offsets[index], self._offsets[index + 1]
        return self._buffer[start:end].decode("utf-8")


class RF2Release:
    """A loaded release. Everything is addressed by concept index."""

    ANCESTOR_CACHE_SIZE = 4096

    def __init__(self, snapshot: Path) -> None:
        try:
            import rustworkx
        except ImportError as e:
            raise RF2Error(
                "The 'rf2' backend needs the optional 'rf2' dependencies: "
                "install them with `uv sync --extra rf2` "
                "or `pip install rustworkx`"
            ) from e

        if not snapshot.is_dir():
            raise RF2Error(f"Not a directory: {snapshot}")

        self._rustworkx = rustworkx
        self.ancestors = functools.lru_cache(self.ANCESTOR_CACHE_SIZE)(
            self._ancestors
        )

        self._load_concepts(snapshot)
        self._load_terms(snapshot)
        self._load_relationships(snapshot)
        self._load_mrcm(snapshot)

    ## Loading
    def _load_concepts(self, snapshot: Path) -> None:
        concepts: list[tuple[int, bool]] = []
        with _table(
            snapshot,
            "Terminology/sct2_Concept_Snapshot_*.txt",
            "id",
            "active",
            "definitionStatusId",
            "effectiveTime",
            "moduleId",
        ) as rows:
            core_version = ""
            for sctid, active, status, time, module in rows:
                # Retiring a concept dates the release as much as adding one
                if module == CORE_MODULE_ID:
                    core_version = max(core_version, time)
                if active == "1":
                    defined = int(status) == FULLY_DEFINED_ID
                    concepts.append((int(sctid), defined))
            #: Latest International core module date, None without that module
            self.release_date = (
                datetime.date.fromisoformat(core_version)
                if core_version
                else None
            )
        concepts.sort()

        self.sctids = array("q", (sctid for sctid, _ in concepts))
        self.defined = bytes(defined for _, defined in concepts)
        self.index = {sctid: i for i, sctid in enumerate(self.sctids)}

    def _load_terms(self, snapshot: Path) -> None:
        with _table(
            snapshot,
            "Refset/Language/der2_cRefset_LanguageSnapshot-en*.txt",
            "active",
            "refsetId",
            "referencedComponentId",
            "acceptabilityId",
        ) as rows:
            preferred = {
                description
                for active, refset, description, acceptability in rows
                if active == "1"
                and refset == US_ENGLISH_REFSET
                and acceptability == PREFERRED
            }

        pts: list[bytes] = [b""] * len(self.sctids)
        fsns: list[bytes] = [b""] * len(self.sctids)
        fsn_type = str(FSN_TYPE_ID)
        with _table(
            snapshot,
            "Terminology/sct2_Description_Snapshot-en*.txt",
            "id",
            "active",
            "conceptId",
            "typeId",
            "term",
        ) as rows:
            for id_, active, concept, type_, term in rows:
                if active != "1" or id_ not in preferred:
                    continue
                i = self.index.get(int(concept))
                if i is None:
                    continue
                # Text definitions are in a file of their own
                (fsns if type_ == fsn_type else pts)[i] = term.encode("utf-8")

        for kind, terms in ("preferred term", pts), ("FSN", fsns):
            if b"" in terms:
                raise RF2Error(
                    f"No en-US {kind} for active concept "
                    f"{self.sctids[terms.index(b'')]} in {snapshot}"
                )
        self._pts, self._fsns = _Terms(pts), _Terms(fsns)

    def _load_relationships(self, snapshot: Path) -> None:
        edges: list[tuple[int, int]] = []
        sources, types = array("q"), array("q")
        values, groups = array("q"), array("q")
        with _table(
            snapshot,
            "Terminology/sct2_Relationship_Snapshot_*.txt",
            "active",
            "sourceId",
            "destinationId",
            "relationshipGroup",
            "typeId",
        ) as rows:
            for active, source, destination, group, type_ in rows:
                if active != "1":
                    continue
                child = self.index.get(int(source))
                target = self.index.get(int(destination))
                if child is None or target is None:
                    continue
                if (attribute := int(type_)) == IS_A:
                    edges.append((child, target))
                    continue
                sources.append(child)
                types.append(attribute)
                values.append(self.sctids[target])
                groups.append(int(group))

        # Edges point from child to parent
        self._graph = self._rustworkx.PyDiGraph()
        self._graph.add_nodes_from([None] * len(self.sctids))
        self._graph.add_edges_from_no_data(edges)

        # Attribute relationships, sorted by source concept
        source_array = np.frombuffer(sources, np.int64)
        order = np.argsort(source_array, kind="stable")
        self._attribute_offsets = np.searchsorted(
            source_array[order], np.arange(len(self.sctids) + 1)
        )
        self._attributes = np.column_stack(
            [np.frombuffer(a, np.int64) for a in (types, values, groups)]
        )[order]

    def _load_mrcm(self, snapshot: Path) -> None:
        metadata = "Refset/Metadata/"

        self.domains = _records(
            snapshot,
            metadata + "der2_sssssssRefset_MRCMDomainSnapshot_*.txt",
            "referencedComponentId",
            "domainConstraint",
            "parentDomain",
            "proximalPrimitiveConstraint",
            "proximalPrimitiveRefinement",
            "domainTemplateForPrecoordination",
            "guideURL",
        )
        self.domain_constraints = {
            int(d["referencedComponentId"]): Constraint.parse(
                d["proximalPrimitiveConstraint"]
            )
            for d in self.domains
        }

        # Active items of each attribute
        self.attribute_domains: dict[int, list[dict]] = {}
        for item in _records(
            snapshot,
            metadata + "der2_cissccRefset_MRCMAttributeDomainSnapshot_*.txt",
            "effectiveTime",
            "referencedComponentId",
            "domainId",
            "grouped",
            "attributeCardinality",
            "attributeInGroupCardinality",
            "contentTypeId",
        ):
            item["domainId"] = int(item["domainId"])
            item["grouped"] = item["grouped"] == "1"
            item["contentTypeId"] = int(item["contentTypeId"])
            self.attribute_domains.setdefault(
                int(item["referencedComponentId"]), []
            ).append(item)

        self.attribute_ranges: dict[int, list[dict]] = {}
        for item in _records(
            snapshot,
            metadata + "der2_ssccRefset_MRCMAttributeRangeSnapshot_*.txt",
            "effectiveTime",
            "referencedComponentId",
            "rangeConstraint",
            "attributeRule",
            "contentTypeId",
        ):
            item["contentTypeId"] = int(item["contentTypeId"])
            self.attribute_ranges.setdefault(
                int(item["referencedComponentId"]), []
            ).append(item)

        # Members of the reference sets used by domain constraints
        members: dict[int, set[int]] = {
            c.concept: set()
            for c in self.domain_constraints.values()
            if c.operator == "^"
        }
        with _table(
            snapshot,
            "Refset/Content/der2_Refset_SimpleSnapshot_*.txt",
            "active",
            "refsetId",
            "referencedComponentId",
        ) as rows:
            for active, refset, component in rows:
                if (
                    active == "1"
                    and (found := members.get(int(refset))) is not None
                ):
                    found.add(int(component))
        self.refset_members = {k: frozenset(v) for k, v in members.items()}

    ## Access
    @property
    def relationship_count(self) -> int:
        return self._graph.num_edges() + len(self._attributes)

    def pt(self, index: int) -> str:
        return self._pts[index]

    def fsn(self, index: int) -> str:
        return self._fsns[index]

    def parents(self, index: int) -> frozenset[int]:
        """SCTIDs of the direct parents."""
        return self._to_sctids(self._graph.successor_indices(index))

    def children(self, index: int) -> frozenset[int]:
        """SCTIDs of the direct children."""
        return self._to_sctids(self._graph.predecessor_indices(index))

    def _to_sctids(self, indices: Iterable[int]) -> frozenset[int]:
        return frozenset(self.sctids[i] for i in indices)

    def _ancestors(self, index: int) -> frozenset[int]:
        """Indices of all proper ancestors. Cached as `ancestors`."""
        # Edges point to parents: graph "descendants" are SNOMED ancestors
        return frozenset(self._rustworkx.descendants(self._graph, index))

    def attributes(self, index: int) -> list[list[int]]:
        """`[type, value, group]` of every non-'Is a' relationship."""
        start, end = self._attribute_offsets[index : index + 2]
        return self._attributes[start:end].tolist()

    def matches(self, constraint: Constraint, sctid: int) -> bool:
        if (index := self.index.get(sctid)) is None:
            return False
        if constraint.operator == "^":
            return sctid in self.refset_members[constraint.concept]
        if sctid == constraint.concept:
            return True
        return self.index.get(constraint.concept) in self.ancestors(index)
