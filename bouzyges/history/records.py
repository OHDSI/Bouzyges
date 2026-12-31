"""What is recorded and read back, in the terms of the writers and readers."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple


class Ref(NamedTuple):
    """A concept or attribute, by name if that is known."""

    sctid: int
    term: str | None = None


class Value(NamedTuple):
    """An attribute of a result with its value."""

    attribute: int
    value: int
    attribute_term: str | None = None
    value_term: str | None = None


@dataclasses.dataclass(frozen=True)
class Decision:
    """A concept or attribute accepted or rejected."""

    by: str
    """"llm", "s1" or "rule\""""
    question: str
    accepted: bool
    concept: Ref | None = None
    attribute: Ref | None = None
    parents: tuple[int, ...] = ()
    options: tuple[int, ...] = ()
    reason: str | None = None
    """Of a rule"""
    s1: dict | None = None
    """Scores of System One, if it was asked, whoever decided"""
    replayed: bool = False
    """Taken from an earlier attempt, not asked again"""
