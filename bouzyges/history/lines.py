"""\
The format of the history: one JSON object to a line, appended as it happens.
Only this package reads or writes the lines.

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
- "done", "failed" and "stopped": how an attempt at a term ended. A term that
  the user has rejected is "failed" with the error REJECTED, and nothing else is
  left of it;
- "usage": what one request to a model has taken, or an answer from the cache;
- "llm_response" and "llm_vote", if asked for: the messages of a question with
  each raw answer to them, and what the answers came to.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os

from bouzyges.utils.exceptions import OutputError

HISTORY_FILE = "history.jsonl"
# Version of what a run records and another one takes over: the events, their
# fields and the default prompts, recorded as `format`. A history of another
# version is not resumed
SCHEMA_VERSION = 4
# Error of a term whose result the user has turned down
REJECTED = "rejected"


def append_line(path: str, event: str, job: str | None, fields: dict) -> None:
    record: dict = {
        "event": event,
        "time": datetime.datetime.now().astimezone().isoformat(),
    }
    if job is not None:
        record["job"] = job
    line = json.dumps(record | fields, ensure_ascii=False, default=str)
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        # No fault of a term: the output itself can not be written
        raise OutputError(f"Could not write the run history: {e}") from e


def read_lines(path: str) -> list[dict]:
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


def read_new_lines(path: str, offset: int) -> tuple[list[dict], int]:
    """\
Of a history that is still being written, the events of the lines completed
since `offset`, and the offset after them.
"""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except FileNotFoundError:
        return [], offset  # Nothing is recorded yet
    complete = data.rfind(b"\n") + 1
    events = []
    for line in data[:complete].splitlines():
        # A line that a crash has cut short is left out
        with contextlib.suppress(ValueError):
            events.append(json.loads(line))
    return events, offset + complete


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
