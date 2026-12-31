"""\
The history of a run, `history.jsonl` in its directory: everything that writes it
and everything that reads it goes through here.

Writers tell a `History` what has happened. Readers get a `RunHistory`, the
state of every term. Neither sees the lines of the file.
"""

from .concepts import (
    ACCEPTED,
    ACCEPTED_LLM,
    ACCEPTED_RULE,
    ACCEPTED_S1,
    ASKING,
    CANDIDATE,
    PRUNED,
    REJECTED_CONCEPTS,
    REJECTED_LLM,
    REJECTED_S1,
    Attribute,
    Node,
)
from .lines import HISTORY_FILE, REJECTED, SCHEMA_VERSION, end_last_line
from .records import Decision, Ref, Value
from .state import (
    DONE,
    FAILED,
    RUNNING,
    STOPPED,
    WAITING,
    Answers,
    Attempt,
    Header,
    RunHistory,
    TermState,
    reject_terms,
)
from .writer import History, asking_about, current_history, record_usage

__all__ = [
    "ACCEPTED",
    "ACCEPTED_LLM",
    "ACCEPTED_RULE",
    "ACCEPTED_S1",
    "ASKING",
    "CANDIDATE",
    "DONE",
    "FAILED",
    "HISTORY_FILE",
    "PRUNED",
    "REJECTED",
    "REJECTED_CONCEPTS",
    "REJECTED_LLM",
    "REJECTED_S1",
    "RUNNING",
    "SCHEMA_VERSION",
    "STOPPED",
    "WAITING",
    "Answers",
    "Attempt",
    "Attribute",
    "Decision",
    "Header",
    "History",
    "Node",
    "Ref",
    "RunHistory",
    "TermState",
    "Value",
    "asking_about",
    "current_history",
    "end_last_line",
    "record_usage",
    "reject_terms",
]
