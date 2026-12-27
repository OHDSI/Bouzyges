"""\
MRCM logic shared by the backends that read the reference set items themselves.
"""

import re
from collections.abc import Container, Iterable

from bouzyges.models import AttributeConstraints, MRCMDomainRefsetEntry
from bouzyges.utils.constants.sctid import (
    CONTENT_TYPES,
    IS_A,
    SUGGESTED_CONTENT_TYPES,
)
from bouzyges.utils.types import SCTID


def mrcm_entry_from_json(item: dict, pt: str) -> MRCMDomainRefsetEntry:
    """\
Build an MRCMDomainRefsetEntry from an item of the MRCM domain reference set, as
returned by Hermes' `/mrcm-domains`; the referenced concept's preferred term is
`pt`.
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
Build AttributeConstraints from an item shaped like Hermes' `/mrcm-domain-attributes`.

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


def latest_items(items: Iterable[dict], *key: str) -> list[dict]:
    """\
The latest item per `key`; of equally recent ones, the first listed.
"""
    kept: dict[tuple, dict] = {}
    for item in items:
        k = tuple(item[field] for field in key)
        if k not in kept or item["effectiveTime"] > kept[k]["effectiveTime"]:
            kept[k] = item
    return [*kept.values()]


def suggestions_from_items(
    attributes: Iterable[tuple[int, str, list[dict], list[dict]]],
    domains: Container[int],
) -> dict[SCTID, AttributeConstraints]:
    """\
Attribute suggestions from `(attribute, preferred term, attribute domain items,
attribute range items)`, limited to the applicable `domains` and to the content
types usable for suggestions. The hierarchy ('Is a') is never suggested.
"""
    suggestions: dict[SCTID, AttributeConstraints] = {}
    for attribute, term, domain_items, range_items in attributes:
        domain_items = [
            d
            for d in domain_items
            if d["domainId"] in domains
            and d["contentTypeId"] in SUGGESTED_CONTENT_TYPES
        ]
        if not domain_items or attribute == IS_A:
            continue
        suggestions[SCTID(attribute)] = attribute_constraints_from_json(
            {
                "conceptId": attribute,
                "pt": {"term": term},
                "attributeDomain": domain_items,
                "attributeRange": [
                    r
                    for r in range_items
                    if r["contentTypeId"] in SUGGESTED_CONTENT_TYPES
                ],
            }
        )
    return suggestions
