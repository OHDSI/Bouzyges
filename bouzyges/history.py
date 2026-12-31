"""\
The history of a run: what was decided about every term, one JSON object to a
line, appended as it happens.

Every line has an `event` and a `time`, and all but "run" a `job`:

- "run": the first line, with what is needed to judge whether it is stale, and
  one more for every time the run was resumed;
- "job": an input row and its identifier;
- "decision": a concept or attribute accepted or rejected, `by` the "llm", "s1"
  (a System One model) or a "rule", then with its `reason`. `s1` holds the
  scores of System One if it was asked, also when the LLM decided. A resumed run
  marks as `replayed` the answers it took from the earlier ones;
- "candidates": children of the anchors that are about to be judged;
- "asking": a question that is with a model, not yet answered;
- "done", "failed" and "stopped": how a term ended. A term that the user has
  rejected is "failed" with the error REJECTED, and nothing else is left of it;
- "usage": what one request to a model has taken, or an answer from the cache;
- "llm_response" and "llm_vote", if asked for: the messages of a question with
  each raw answer to them, and what the answers came to.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import datetime
import json
import os
from collections.abc import Iterable, Iterator

from bouzyges.utils.exceptions import OutputError
from bouzyges.utils.types import SCTID

HISTORY_FILE = "history.jsonl"
# Version of what a run records and another one takes over: the events, their
# fields and the default prompts, recorded as `format`. A history of another
# version is not resumed
SCHEMA_VERSION = 3
# Error of a term whose result the user has turned down
REJECTED = "rejected"


def concept_ref(sctid: SCTID, term: str) -> dict:
    return {"id": sctid, "term": term}


_QUESTION: contextvars.ContextVar[str] = contextvars.ContextVar(
    "question", default="other"
)


@contextlib.contextmanager
def asking_about(kind: str) -> Iterator[None]:
    """Count the requests made meanwhile for questions of this kind."""
    token = _QUESTION.set(kind)
    try:
        yield
    finally:
        _QUESTION.reset(token)


def record_usage(
    by: str,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached: bool = False,
) -> None:
    current_history().write(
        "usage",
        by=by,
        question=_QUESTION.get(),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached=cached,
    )


@dataclasses.dataclass(frozen=True)
class History:
    """\
Writes the events of a run, or of one job of it. Writes nothing without a path.
"""

    path: str | None = None
    job: str | None = None
    rules: bool = False
    llm_detail: bool = False

    def for_job(self, job: str) -> History:
        return dataclasses.replace(self, job=job)

    def write(self, event: str, **fields) -> None:
        if self.path is None:
            return
        record: dict = {
            "event": event,
            "time": datetime.datetime.now().astimezone().isoformat(),
        }
        if self.job is not None:
            record["job"] = self.job
        line = json.dumps(record | fields, ensure_ascii=False, default=str)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:
            # No fault of a term: the output itself can not be written
            raise OutputError(f"Could not write the run history: {e}") from e

    def decision(
        self, by: str, question: str, accepted: bool, **fields
    ) -> None:
        if by == "rule" and not self.rules:
            return
        if not fields.get("replayed"):
            fields.pop("replayed", None)
        self.write(
            "decision", by=by, question=question, accepted=accepted, **fields
        )

    def detail(self, event: str, **fields) -> None:
        """Write an event of the exchange with the LLM, if asked for."""
        if self.llm_detail:
            self.write(event, **fields)

    @contextlib.contextmanager
    def current(self) -> Iterator[None]:
        """\
Take the exchanges with the LLM of the running task, and of those it starts.
"""
        token = _CURRENT.set(self)
        try:
            yield
        finally:
            _CURRENT.reset(token)


def read_history(path: str) -> list[dict]:
    """\
The events of a history. A line that a crash has cut short is left out.
"""
    events = []
    with open(path, "rb") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


class HistoryTail:
    """\
Reads a history that is still being written: every call of `read` returns the
events of the lines completed since the last one.
"""

    def __init__(self, path: str) -> None:
        self.path = path
        self._offset = 0

    def read(self) -> list[dict]:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except FileNotFoundError:
            return []  # Nothing is recorded yet
        complete = data.rfind(b"\n") + 1
        self._offset += complete
        events = []
        for line in data[:complete].splitlines():
            # A line that a crash has cut short is left out
            with contextlib.suppress(ValueError):
                events.append(json.loads(line))
        return events


def end_last_line(path: str) -> None:
    """End a line that was cut short, so that the next one is not lost in it."""
    try:
        with open(path, "rb+") as f:
            if f.seek(0, os.SEEK_END) == 0:
                return
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    except OSError as e:
        raise OutputError(f"Could not write the run history: {e}") from e


def _question_key(
    question: str,
    attribute: int | None,
    concept: int | None,
    parents: Iterable[int],
    options: Iterable[int],
) -> tuple:
    return (
        question,
        attribute,
        concept,
        tuple(sorted(parents)),
        tuple(sorted(options)),
    )


class Answers:
    """\
The decisions of the models recorded about one job, to take in place of asking
again. Questions are told apart by what was asked, not by their order; one asked
more than once gets its answers in turn.
"""

    def __init__(self, decisions: Iterable[dict] = ()) -> None:
        self._answers: dict[tuple, collections.deque[dict]] = {}
        for event in decisions:
            question, parents = event["question"], event.get("parents", [])
            concept = None
            # Only here is the concept what was asked about, not the answer
            if question == "supertype" and parents:
                concept = event["concept"]["id"]
            key = _question_key(
                question,
                (event.get("attribute") or {}).get("id"),
                concept,
                parents,
                event.get("options", []),
            )
            self._answers.setdefault(key, collections.deque()).append(event)

    def take(
        self,
        question: str,
        *,
        attribute: int | None = None,
        concept: int | None = None,
        parents: Iterable[int] = (),
        options: Iterable[int] = (),
    ) -> dict | None:
        """The recorded decision about this question, None if there is none."""
        key = _question_key(question, attribute, concept, parents, options)
        queue = self._answers.get(key)
        return queue.popleft() if queue else None


# The prompters are shared by all jobs, and learn whose question it is from here
_CURRENT: contextvars.ContextVar[History] = contextvars.ContextVar(
    "history", default=History()
)


def current_history() -> History:
    return _CURRENT.get()


def reject_terms(path: str, jobs: set[str]) -> None:
    """\
Scrap what is recorded about the jobs that are done, but for the input row, and
record them as failed because they were rejected.
"""
    try:
        events = read_history(path)
        done = {
            e["job"]: e
            for e in events
            if e.get("event") == "done" and e["job"] in jobs
        }
        kept, seen = [], set()
        for event in events:
            job = event.get("job")
            if job not in done:
                kept.append(event)
            elif event["event"] == "job" and job not in seen:
                seen.add(job)
                kept.append(event)
        with open(f"{path}.tmp", "w", encoding="utf-8") as f:
            for event in kept:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        rejected = History(f"{path}.tmp")
        for job, event in done.items():
            # To find its row in an output file when it is run again
            rejected.for_job(job).write(
                "failed", error=REJECTED, previous_scg=event.get("scg")
            )
        os.replace(f"{path}.tmp", path)
    except OSError as e:
        raise OutputError(f"Could not write the run history: {e}") from e
