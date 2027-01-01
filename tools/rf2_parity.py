# Closures over loop variables are awaited within the same iteration
# ruff: noqa: B023, BLE001, E402, S102
"""\
Opt-in black-box parity check of the `rf2` backend against Hermes.

Not part of the test suite: it needs an RF2 Snapshot and a running Hermes server
serving the same release. Nothing from SNOMED CT is recorded in this file; inputs
are sampled at run time from the given seed.

    uv run --extra rf2 python tools/rf2_parity.py \\
        --snapshot /path/to/Snapshot --hermes http://127.0.0.1:8090/ \\
        --mode upstream --out /tmp/parity.json

The reference HermesAPI is loaded from the commit that preceded the new backend
(--reference), so that code shared with the new backend since then cannot hide a
difference.

`--determinism` compares the rf2 backend with itself across processes with
different hash seeds, and needs no server.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import httpx2

from bouzyges.models import SemanticPortrait
from bouzyges.snomed import RF2API
from bouzyges.utils.logger import LOGGER

ROOT = 138875005
IS_A = 116680003
SUPERTYPES = (404684003, 71388002)  # Clinical finding, Procedure
LATERALIZABLE = 723264001


def load_reference(rev: str):
    """HermesAPI as of `rev`, imported next to the current `snomed.base`."""
    # Revisions from before the `bouzyges` package keep the file at the root
    path = "bouzyges/snomed/hermes.py"
    if subprocess.run(
        ["git", "cat-file", "-e", f"{rev}:{path}"],
        cwd=ROOT_DIR,
        check=False,
        capture_output=True,
    ).returncode:
        path = "snomed/hermes.py"
    source = subprocess.check_output(
        ["git", "show", f"{rev}:{path}"], cwd=ROOT_DIR, text=True
    )
    source = re.sub(
        r"^(\s*from )(models|parameters|snomed|utils)\b",
        r"\1bouzyges.\2",
        source,
        flags=re.MULTILINE,
    )
    name = "bouzyges.snomed._reference_hermes"
    module = types.ModuleType(name)
    module.__package__ = "bouzyges.snomed"
    sys.modules[name] = module
    exec(compile(source, f"{rev}:{path}", "exec"), module.__dict__)
    return module.HermesAPI


## Sampling


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            yield dict(zip(header, line.rstrip("\r\n").split("\t")))


def one(directory: Path, pattern: str) -> Path:
    found = list(directory.rglob(pattern))
    if len(found) != 1:
        raise SystemExit(f"Expected one {pattern} in {directory}: {found}")
    return found[0]


class Release:
    """Just enough of the release to pick interesting inputs."""

    def __init__(self, snapshot: Path):
        self.active = {
            int(r["id"])
            for r in rows(one(snapshot, "sct2_Concept_Snapshot_*.txt"))
            if r["active"] == "1"
        }
        self.parents = collections.defaultdict(set)
        self.children = collections.defaultdict(set)
        self.rels = collections.defaultdict(list)  # (type, value, group)
        for r in rows(one(snapshot, "sct2_Relationship_Snapshot_*.txt")):
            if r["active"] != "1":
                continue
            source, kind = int(r["sourceId"]), int(r["typeId"])
            target = int(r["destinationId"])
            if kind == IS_A:
                self.parents[source].add(target)
                self.children[target].add(source)
            else:
                self.rels[source].append((kind, target, r["relationshipGroup"]))
        self.concrete = {
            int(r["sourceId"])
            for r in rows(
                one(snapshot, "sct2_RelationshipConcreteValues_Snapshot_*.txt")
            )
            if r["active"] == "1"
        }
        self.domain_rules = collections.Counter(
            int(r["domainId"])
            for r in rows(
                one(snapshot, "der2_*MRCMAttributeDomainSnapshot_*.txt")
            )
            if r["active"] == "1"
        )
        self.domains = sorted(
            int(r["referencedComponentId"])
            for r in rows(one(snapshot, "der2_*MRCMDomainSnapshot_*.txt"))
            if r["active"] == "1"
        )
        self.lateralizable = sorted(
            int(r["referencedComponentId"])
            for r in rows(one(snapshot, "der2_Refset_SimpleSnapshot_*.txt"))
            if r["active"] == "1" and int(r["refsetId"]) == LATERALIZABLE
        )
        self._below: dict[int, list[int]] = {}

    def below(self, concept: int) -> list[int]:
        """Descendants and self, sorted."""
        if concept not in self._below:
            seen, queue = {concept}, [concept]
            while queue:
                for child in self.children.get(queue.pop(), ()):
                    if child not in seen:
                        seen.add(child)
                        queue.append(child)
            self._below[concept] = sorted(seen)
        return self._below[concept]

    def above(self, concept: int) -> list[int]:
        """Ancestors, sorted."""
        seen: set[int] = set()
        queue = [concept]
        while queue:
            for parent in self.parents.get(queue.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    queue.append(parent)
        return sorted(seen)


def pick(rng: random.Random, population, n: int) -> list:
    population = list(population)
    return rng.sample(population, min(n, len(population)))


class Sampler:
    def __init__(self, release: Release, seed: int, scale: float):
        self.r = release
        self.rng = random.Random(seed)
        self.scale = scale
        self.all = sorted(release.active)

    def n(self, base: int) -> int:
        return max(1, int(base * self.scale))

    def random(self, n: int) -> list[int]:
        return pick(self.rng, self.all, n)

    def domain_members(self, per_rule: int) -> list[int]:
        """More samples from domains with more attribute rules."""
        out = []
        for domain in self.r.domains:
            weight = 1 + self.r.domain_rules.get(domain, 0)
            out.append(domain)
            out += pick(
                self.rng, self.r.below(domain), self.n(per_rule * weight)
            )
        return [c for c in out if c in self.r.active]

    def edge_cases(self, n: int) -> dict[str, list[int]]:
        r = self.r
        active = r.active

        def groups(c):
            return len({g for _, _, g in r.rels.get(c, ()) if g != "0"})

        membership = collections.Counter()
        for domain in r.domains:
            membership.update(r.below(domain))
        many_groups = sorted(c for c in r.rels if groups(c) >= 4)
        cases = {
            "multiple parents": sorted(
                c for c, p in r.parents.items() if len(p) >= 4
            ),
            "many role groups": many_groups,
            "concrete values": sorted(r.concrete),
            "several domains": sorted(
                c for c, k in membership.items() if k >= 3
            ),
            "lateralizable": r.lateralizable,
            "high fan-out": sorted(
                r.children, key=lambda c: (-len(r.children[c]), c)
            )[: 4 * n],
            "top levels": [ROOT, *sorted(r.children[ROOT])],
        }
        return {
            k: pick(self.rng, [c for c in v if c in active], n)
            for k, v in cases.items()
        }


## Comparison


def canonical(value):
    """A comparable, order-free form of a parsed result."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(
                (f.name, canonical(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            ),
        )
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                sorted(
                    ((canonical(k), canonical(v)) for k, v in value.items()),
                    key=repr,
                )
            ),
        )
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(map(canonical, value), key=repr)))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(map(canonical, value)))
    if isinstance(value, bool):
        return ("bool", value)
    if value is None or type(value) in (int, str):
        return value
    return (type(value).__name__, repr(value))


def differences(expected, actual, path=""):
    """Yield (path, expected, actual) of canonical forms."""
    if expected == actual:
        return
    if (
        isinstance(expected, tuple)
        and isinstance(actual, tuple)
        and len(expected) == 2
        and len(actual) == 2
        and expected[0] == actual[0]
        and isinstance(expected[1], tuple)
    ):
        kind, left, right = expected[0], expected[1], actual[1]
        if kind == "set" or kind == "list":
            a = collections.Counter(left)
            b = collections.Counter(right)
            missing, extra = list((a - b).elements()), list((b - a).elements())
            if not missing and not extra:
                return  # Order only
            yield path, {"missing_from_rf2": missing}, {"extra_in_rf2": extra}
            return
        a, b = dict(left), dict(right)
        for key in sorted(a.keys() | b.keys(), key=repr):
            label = key if kind != "dict" else "[*]"
            where = f"{path}.{label}"
            if key not in b:
                yield where + " missing", (key, a[key]), None
            elif key not in a:
                yield where + " extra", None, (key, b[key])
            else:
                for p, x, y in differences(a[key], b[key], where):
                    yield p, (key, x) if kind == "dict" else x, y
        return
    yield path, expected, actual


async def outcome(call):
    try:
        result = call()
        if asyncio.iscoroutine(result):
            result = await result
        return canonical(result)
    except Exception as e:  # Both raising the same kind of error is parity
        return ("raises", (type(e).__name__,)), str(e)[:200]


def error_kind(result):
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], tuple)
        and result[0][:1] == ("raises",)
    ):
        return result[0]
    return None


class Report:
    def __init__(self, mode: str):
        self.mode = mode
        self.cases = collections.Counter()
        self.failed = collections.Counter()
        self.symptoms: dict = {}
        self.shared_errors = collections.Counter()

    async def compare(self, method: str, inputs, reference, subject):
        expected, actual = await asyncio.gather(
            outcome(reference), outcome(subject)
        )
        self.cases[method] += 1
        e, a = error_kind(expected), error_kind(actual)
        if e and a and e == a:
            self.shared_errors[(method, e[1][0], expected[1])] += 1
            return
        if e or a:
            found = [(" error", expected, actual)]
        else:
            found = list(differences(expected, actual))
        if not found:
            return
        self.failed[method] += 1
        for path, x, y in found:
            symptom = self.symptoms.setdefault(
                (method, path), {"count": 0, "examples": []}
            )
            symptom["count"] += 1
            example = {
                "inputs": repr(inputs)[:600],
                "size": len(repr(inputs)),
                "expected": repr(x)[:900],
                "actual": repr(y)[:900],
            }
            examples = symptom["examples"]
            examples.append(example)
            examples.sort(key=lambda i: i["size"])
            del examples[4:]

    def as_json(self):
        return {
            "mode": self.mode,
            "cases": self.cases,
            "failed_cases": self.failed,
            "shared_errors": [
                [*k, v] for k, v in self.shared_errors.most_common(20)
            ],
            "symptoms": [
                {"method": m, "path": p, **s}
                for (m, p), s in sorted(self.symptoms.items())
            ],
        }

    def print(self):
        print(f"\n=== reference mode: {self.mode} ===")
        for method, n in self.cases.items():
            print(f"{method:45s} {n:7d} cases {self.failed[method]:6d} differ")
        for k, v in self.shared_errors.most_common(20):
            print("  both raise:", *k, "x", v)
        for (method, path), s in sorted(self.symptoms.items()):
            print(f"\n--- {method} {path}: {s['count']}")
            for example in s["examples"][:2]:
                print("  inputs  ", example["inputs"][:300])
                print("  expected", example["expected"][:400])
                print("  actual  ", example["actual"][:400])


async def bounded(tasks, size=32):
    """Run coroutine factories with limited concurrency."""
    queue = iter(tasks)

    async def work():
        for task in queue:
            await task()

    await asyncio.gather(*(work() for _ in range(size)))


def portrait(anchors=(), attributes=None, constraints=None) -> SemanticPortrait:
    p = SemanticPortrait("parity probe")
    p.ancestor_anchors = set(anchors)
    p.attributes = dict(attributes or {})
    p.relevant_constraints = dict(constraints or {})
    return p


class Suite:
    def __init__(self, ref, sub, sampler: Sampler, report: Report):
        self.ref, self.sub, self.s, self.report = ref, sub, sampler, report
        self.r = sampler.r

    async def method(self, name, inputs, call):
        """`call(api)` performs the method on one backend."""
        await self.report.compare(
            name, inputs, lambda: call(self.ref), lambda: call(self.sub)
        )

    async def run_each(self, name, inputs, call):
        started = time.monotonic()
        await bounded(
            (lambda i=i: self.method(name, i, lambda api: call(api, i)))
            for i in inputs
        )
        print(
            f"  {name}: {len(inputs)} in {time.monotonic() - started:.0f}s",
            flush=True,
        )

    async def mrcm_entries(self):
        def entries(api):
            return api.get_mrcm_entries()

        await self.method("get_mrcm_entries", (), entries)

        async def after_init(api):
            return api.mrcm_entries

        await self.method("mrcm_entries after init", (), after_init)

    async def concepts(self, sweep: int):
        s = self.s
        edge = s.edge_cases(s.n(400))
        inputs = [c for v in edge.values() for c in v]
        inputs += s.domain_members(8)
        inputs += s.all if sweep == 0 else s.random(s.n(sweep))
        inputs = list(dict.fromkeys(inputs))
        await self.run_each(
            "get_concept", inputs, lambda api, c: api.get_concept(c)
        )
        self.ref._concepts_cache.clear()
        self.sub._concepts_cache.clear()

        batches = [s.random(k) for k in (1, 2, 17, 101, 500) for _ in range(4)]
        batches += [[], [ROOT], [*edge["concrete values"][:50]] * 2]
        for batch in batches:
            # Partly cached first, as the app does
            for api in (self.ref, self.sub):
                api._concepts_cache.clear()
                await api.get_concepts(batch[::3])
            await self.method(
                "get_concepts", batch, lambda api: api.get_concepts(batch)
            )

    async def children(self):
        s = self.s
        inputs = [c for v in s.edge_cases(s.n(150)).values() for c in v]
        inputs += s.random(s.n(6000)) + s.domain_members(3)
        inputs += [ROOT, *SUPERTYPES]
        await self.run_each(
            "get_concept_children",
            list(dict.fromkeys(inputs)),
            lambda api, c: api.get_concept_children(c),
        )
        await self.method(
            "get_concept_children require_property",
            (SUPERTYPES[0], {"definitionStatus": "PRIMITIVE"}),
            lambda api: api.get_concept_children(
                SUPERTYPES[0], {"definitionStatus": "PRIMITIVE"}
            ),
        )

    def related_pairs(self, n: int) -> list[tuple]:
        s, r, rng = self.s, self.r, self.s.rng
        pairs = []
        for child in s.random(n) + pick(rng, s.domain_members(3), n):
            above = r.above(child)
            if not above:
                continue
            ancestor = rng.choice(above)
            sibling_pool = r.children.get(rng.choice(sorted(r.parents[child])))
            pairs += [
                (child, ancestor, True),
                (ancestor, child, True),
                (child, rng.choice(s.all), True),
                (child, rng.choice(sorted(sibling_pool)), True),
                (child, rng.choice(r.above(ancestor) or [ROOT]), False),
            ]
        for c in s.random(s.n(50)) + [ROOT, *SUPERTYPES]:
            pairs += [(c, c, True), (c, c, False), (c, ROOT, True)]
            pairs += [(ROOT, c, False)]
        return pairs

    async def descendants(self):
        await self.run_each(
            "is_concept_descendant_of",
            self.related_pairs(self.s.n(1200)),
            lambda api, p: api.is_concept_descendant_of(*p),
        )

    def bunch(self, around: int, k: int) -> list[int]:
        """Concepts clustered below one concept, so that subsumptions occur."""
        return pick(self.s.rng, self.r.below(around), k)

    async def filtering(self):
        s, r, rng = self.s, self.r, self.s.rng
        cases = []
        for _ in range(s.n(300)):
            top = rng.choice(
                [*r.domains, *s.random(3), *pick(rng, r.children, 3), ROOT]
            )
            children = self.bunch(top, rng.choice([1, 5, 30, 150, 400]))
            bad = self.bunch(top, rng.choice([0, 1, 3, 10, 40, 80]))
            bad += s.random(rng.choice([0, 2]))
            if rng.random() < 0.4:
                bad += [a for c in children[:5] for a in r.above(c)[-3:]]
            if rng.random() < 0.4:
                bad += children[:2]
            cases.append((sorted(set(children)), sorted(set(bad))))
        cases += [([], []), ([], [ROOT]), ([ROOT], [ROOT]), (s.random(20), [])]
        for children, bad in cases:
            await self.method(
                "filter_bad_descendants",
                (children, bad),
                lambda api: api.filter_bad_descendants(children, bad),
            )

    async def redundant(self):
        s, r, rng = self.s, self.r, self.s.rng
        cases = [[], [ROOT], [ROOT, *SUPERTYPES]]
        for c in s.random(s.n(500)) + pick(rng, s.domain_members(3), s.n(500)):
            anchors = {c, *pick(rng, r.above(c), rng.randint(1, 4))}
            anchors |= set(s.random(rng.choice([0, 1, 2])))
            anchors |= set(self.bunch(c, rng.choice([0, 2])))
            cases.append(sorted(anchors))

        for anchors in cases:

            async def run(api):
                p = portrait(anchors)
                await api.remove_redundant_ancestors(p)
                return p.ancestor_anchors

            await self.method("remove_redundant_ancestors", anchors, run)

    async def ppp(self):
        s = self.s
        inputs = [c for v in s.edge_cases(s.n(200)).values() for c in v]
        inputs += s.random(s.n(4000)) + s.domain_members(4)
        await self.run_each(
            "get_concept_ppp",
            list(dict.fromkeys(inputs)),
            lambda api, c: api.get_concept_ppp(c),
        )

    async def subsumption(self):
        s, r, rng = self.s, self.r, self.s.rng
        cases = []
        pool = s.domain_members(6) + s.random(s.n(1000))
        for child in pick(rng, pool, s.n(2500)):
            above = [a for a in r.above(child) if a != ROOT]
            if not above:
                continue
            predicate = rng.choice(above + [child])
            if rng.random() < 0.15:
                predicate = rng.choice(s.all)
            anchors = pick(rng, above, rng.randint(1, 3))
            if rng.random() < 0.5:
                anchors += sorted(r.parents[child])
            attributes = {}
            for kind, value, _ in r.rels.get(child, ()):
                roll = rng.random()
                if roll < 0.15:
                    continue
                if roll < 0.3:
                    value = rng.choice(r.above(value) or [value])
                if roll > 0.9:
                    kind = rng.choice(r.above(kind) or [kind])
                attributes[kind] = value
            cases.append((predicate, sorted(set(anchors)), attributes))

        for predicate, anchors, attributes in cases:

            async def run(api):
                concept = await api.get_concept(predicate)
                return await api.check_inferred_subsumption(
                    concept, portrait(anchors, attributes)
                )

            await self.method(
                "check_inferred_subsumption",
                (predicate, anchors, attributes),
                run,
            )

    def parent_sets(self) -> list[tuple]:
        s, r, rng = self.s, self.r, self.s.rng
        single = [ROOT, *SUPERTYPES, *r.domains]
        single += [c for d in r.domains for c in sorted(r.children.get(d, ()))]
        single += s.domain_members(6)
        single += [c for v in s.edge_cases(s.n(60)).values() for c in v]
        single += s.random(s.n(600))
        single = [c for c in dict.fromkeys(single) if c in r.active]
        sets = [(c,) for c in single]
        for _ in range(s.n(500)):
            members = pick(rng, single, rng.choice([2, 2, 3, 5]))
            sets.append(tuple(sorted(members)))
        for a in r.domains:
            sets.append(tuple(sorted({a, rng.choice(r.domains)})))
        sets += [tuple(sorted(r.domains)), tuple(sorted(SUPERTYPES))]
        sets += [tuple(s.random(150)), tuple(s.random(350)), ()]
        return sets

    async def attributes(self):
        sets = self.parent_sets()
        seen_values: set = set()
        started = time.monotonic()
        for parents in sets:
            got = {}

            async def suggest(api):
                got[api] = await api.get_attribute_suggestions(list(parents))
                return got[api]

            await self.method("get_attribute_suggestions", parents, suggest)
            if len(got) != 2:
                continue
            common = sorted(got[self.ref].keys() & got[self.sub].keys())
            for attribute in common:
                key = canonical(
                    (got[self.ref][attribute], got[self.sub][attribute])
                )
                if key in seen_values:
                    continue
                seen_values.add(key)

                def values(api):
                    return api.get_attribute_values(
                        portrait(constraints=got[api]), attribute
                    )

                await self.method(
                    "get_attribute_values", (parents, attribute), values
                )

            # The worker pops from the returned dict; that must not stick
            if len(got[self.sub]) > 1 and self.s.rng.random() < 0.1:
                got[self.ref].clear()
                got[self.sub].clear()
                await self.method(
                    "get_attribute_suggestions after caller mutation",
                    parents,
                    suggest,
                )
        print(
            f"  attribute suggestions: {len(sets)} parent sets in "
            f"{time.monotonic() - started:.0f}s",
            flush=True,
        )

    async def concurrency(self):
        """Many different calls at once on the same instances."""
        sets = self.s.rng.sample(self.parent_sets(), 60)
        await asyncio.gather(
            *(
                self.method(
                    "get_attribute_suggestions concurrent",
                    p,
                    lambda api, p=p: api.get_attribute_suggestions(p),
                )
                for p in sets
            )
        )
        concepts = self.s.random(150)
        self.ref._concepts_cache.clear()
        self.sub._concepts_cache.clear()
        await asyncio.gather(
            *(
                self.method(
                    "get_concept_ppp concurrent",
                    c,
                    lambda api, c=c: api.get_concept_ppp(c),
                )
                for c in concepts * 2
            )
        )


STEPS = (
    "mrcm_entries",
    "attributes",
    "concepts",
    "children",
    "descendants",
    "filtering",
    "redundant",
    "ppp",
    "subsumption",
    "concurrency",
)


async def compare(args):
    release = Release(Path(args.snapshot))
    reference_class = load_reference(args.reference)
    out = []
    async with httpx2.AsyncClient() as client:
        started = time.monotonic()
        subject = await RF2API.init(args.snapshot, client)
        print(f"rf2 loaded in {time.monotonic() - started:.1f}s", flush=True)
        modes = ["upstream", "fork"] if args.mode == "both" else [args.mode]
        for mode in modes:
            reference = reference_class(
                args.hermes, client, upstream_only=mode == "upstream"
            )
            await reference.ping()
            reference.mrcm_entries = await reference.get_mrcm_entries()
            report = Report(mode)
            suite = Suite(
                reference,
                subject,
                Sampler(release, args.seed, args.scale),
                report,
            )
            steps = args.steps.split(",") if args.steps else STEPS
            if mode == "fork" and not args.steps and args.mode == "both":
                # Only the attribute suggestions take a different route
                steps = ("attributes",)
            for step in steps:
                if step == "concepts":
                    await suite.concepts(args.sweep)
                else:
                    await getattr(suite, step)()
                out_now = [*out, report.as_json()]
                Path(args.out).write_text(json.dumps(out_now, indent=1))
            report.print()
            out.append(report.as_json())
    return any(r["symptoms"] for r in out)


## Determinism of the rf2 backend on its own


async def digest(args):
    """Hash every result of a fixed set of rf2 calls, in an order of choice."""
    release = Release(Path(args.snapshot))
    sampler = Sampler(release, args.seed, args.scale)
    calls = []
    suite = Suite(None, None, sampler, None)
    for c in sampler.random(1500) + sampler.domain_members(2):
        calls.append(("get_concept", c, lambda api, c=c: api.get_concept(c)))
        calls.append(("ppp", c, lambda api, c=c: api.get_concept_ppp(c)))
        calls.append(
            ("children", c, lambda api, c=c: api.get_concept_children(c))
        )
    for p in suite.parent_sets():
        calls.append(
            (
                "suggestions",
                p,
                lambda api, p=p: api.get_attribute_suggestions(p),
            )
        )

        async def values(api, p=p):
            got = await api.get_attribute_suggestions(p)
            held = portrait(constraints=got)
            out = {}
            for attribute in sorted(got):
                try:
                    out[attribute] = api.get_attribute_values(held, attribute)
                except NotImplementedError:
                    out[attribute] = "not implemented"
            return out

        calls.append(("values", p, values))
    random.Random(int(os.environ.get("PYTHONHASHSEED", "0"))).shuffle(calls)

    async with httpx2.AsyncClient() as client:
        api = await RF2API.init(args.snapshot, client)
        out = {"mrcm": repr(await outcome(api.get_mrcm_entries))}
        for name, key, call in calls:
            result = repr(await outcome(lambda: call(api)))
            out[f"{name} {key}"] = hashlib.sha1(result.encode()).hexdigest()
    sys.stdout.write("DIGEST " + json.dumps(out, sort_keys=True) + "\n")


def determinism(args):
    runs = []
    for seed in ("1", "2", "3"):
        text = subprocess.check_output(
            [sys.executable, __file__, "--digest", "--snapshot", args.snapshot]
            + ["--seed", str(args.seed), "--scale", str(args.scale)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            text=True,
        )
        line = next(x for x in text.splitlines() if x.startswith("DIGEST "))
        runs.append(json.loads(line[7:]))
        print(f"process {seed}: {len(runs[-1])} results", flush=True)
    keys = set().union(*runs)
    unstable = sorted(k for k in keys if len({run.get(k) for run in runs}) != 1)
    print(f"{len(unstable)} of {len(keys)} results differ between processes")
    for k in unstable[:20]:
        print("  ", re.sub(r"\s+", " ", k)[:200])
    return bool(unstable)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--hermes", default="http://127.0.0.1:8090/")
    parser.add_argument(
        "--mode", choices=("upstream", "fork", "both"), default="both"
    )
    parser.add_argument("--reference", default="a2c7fcf")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument(
        "--sweep",
        type=int,
        default=20000,
        help="random concepts for get_concept; 0 for every active concept",
    )
    parser.add_argument("--steps", help="comma separated: " + ",".join(STEPS))
    parser.add_argument("--out", default="rf2_parity.json")
    parser.add_argument("--determinism", action="store_true")
    parser.add_argument("--digest", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    LOGGER.setLevel(logging.CRITICAL)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    if args.digest:
        asyncio.run(digest(args))
    elif args.determinism:
        sys.exit(determinism(args))
    else:
        sys.exit(asyncio.run(compare(args)))


if __name__ == "__main__":
    main()
