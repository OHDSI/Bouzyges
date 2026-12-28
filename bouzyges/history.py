"""\
The history of a run: what was decided about every term, one JSON object to a
line, appended as it happens.

Every line has an `event` and a `time`, and all but the first a `job`:

- "run": the first line, with what is needed to judge whether it is stale;
- "job": an input row and its identifier;
- "decision": a concept or attribute accepted or rejected, `by` the "llm" or a
  "rule", then with its `reason`;
- "done", "failed" and "stopped": how a term ended;
- "llm_response" and "llm_vote", if asked for: the messages of a question with
  each raw answer to them, and what the answers came to.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import datetime
import json
from collections.abc import Iterator

from bouzyges.utils.exceptions import OutputError
from bouzyges.utils.types import SCTID

HISTORY_FILE = "history.jsonl"
# Version of the events and their fields
HISTORY_FORMAT = 1


def concept_ref(sctid: SCTID, term: str) -> dict:
    return {"id": sctid, "term": term}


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


# The prompters are shared by all jobs, and learn whose question it is from here
_CURRENT: contextvars.ContextVar[History] = contextvars.ContextVar(
    "history", default=History()
)


def current_history() -> History:
    return _CURRENT.get()
