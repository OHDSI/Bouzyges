"""Writing the history: a method for every thing that happens in a run."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Iterable, Iterator, Sequence

from .lines import REJECTED, SCHEMA_VERSION, append_line
from .records import Ref, Value


def _ref(concept: Ref) -> dict:
    if concept.term is None:
        return {"id": concept.sctid}
    return {"id": concept.sctid, "term": concept.term}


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
    current_history().usage(
        by, _QUESTION.get(), model, input_tokens, output_tokens, cached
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

    def run_started(
        self,
        *,
        run: str,
        app_version: str,
        snomed_release: str | None,
        model: str,
        repeat_prompts: int,
        s1: dict | None,
        editorial_guide_tag: str | None,
        prompts: dict | None,
        input_file: str,
        config: dict,
    ) -> None:
        """Head the history, or a resumption of it."""
        self._write(
            "run",
            format=SCHEMA_VERSION,
            run=run,
            app_version=app_version,
            snomed_release=snomed_release,
            model=model,
            repeat_prompts=repeat_prompts,
            s1=s1,
            editorial_guide_tag=editorial_guide_tag,
            prompts=prompts,
            input_file=input_file,
            config=config,
        )

    def term_started(
        self,
        *,
        vocab: str | None,
        code: str | None,
        term: str,
        context: Sequence[str] = (),
    ) -> None:
        """An attempt at the term of the job begins."""
        self._write(
            "job", vocab=vocab, code=code, term=term, context=list(context)
        )

    def candidates(self, concepts: Iterable[tuple[Ref, Iterable[int]]]) -> None:
        """Concepts that are about to be judged, each with its parents."""
        self._write(
            "candidates",
            concepts=[
                _ref(concept) | {"parents": sorted(parents)}
                for concept, parents in concepts
            ],
        )

    def asking(
        self,
        question: str,
        *,
        concept: Ref | None = None,
        attribute: Ref | None = None,
        parents: Iterable[int] | None = None,
    ) -> None:
        """A question has gone to a model."""
        fields: dict = {"question": question}
        if concept is not None:
            fields["concept"] = _ref(concept)
        if attribute is not None:
            fields["attribute"] = _ref(attribute)
        if parents is not None:
            fields["parents"] = sorted(parents)
        self._write("asking", **fields)

    def decision(
        self,
        by: str,
        question: str,
        accepted: bool,
        *,
        concept: Ref | None = None,
        attribute: Ref | None = None,
        parents: Iterable[int] | None = None,
        options: Iterable[int] | None = None,
        reason: str | None = None,
        s1: dict | None = None,
        replayed: bool = False,
    ) -> None:
        """An answer to a question, of a model or of a rule."""
        if by == "rule" and not self.rules:
            return
        fields: dict = {"by": by, "question": question, "accepted": accepted}
        if reason is not None:
            fields["reason"] = reason
        if attribute is not None:
            fields["attribute"] = _ref(attribute)
        # That none of the values was chosen is told apart from no value
        if concept is not None or question == "value":
            fields["concept"] = concept and _ref(concept)
        if parents is not None:
            fields["parents"] = list(parents)
        if options is not None:
            fields["options"] = list(options)
        if replayed:
            fields["replayed"] = True
        if s1 is not None:
            fields["s1"] = s1
        self._write("decision", **fields)

    def done(
        self,
        anchors: Iterable[Ref],
        attributes: Iterable[Value],
        scg: str | None,
    ) -> None:
        """The attempt has a result."""
        self._write(
            "done",
            anchors=[_ref(anchor) for anchor in anchors],
            attributes=[value._asdict() for value in attributes],
            scg=scg,
        )

    def failed(self, error: str, previous_scg: str | None = None) -> None:
        """\
The attempt has failed. `previous_scg` is of the result that a rejection has
turned down.
"""
        fields: dict = {"error": error}
        if previous_scg is not None or error == REJECTED:
            fields["previous_scg"] = previous_scg
        self._write("failed", **fields)

    def stopped(self, cancelled: bool) -> None:
        """The attempt has ended without a result or a failure."""
        self._write("stopped", reason="cancelled" if cancelled else "aborted")

    def usage(
        self,
        by: str,
        question: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached: bool,
    ) -> None:
        self._write(
            "usage",
            by=by,
            question=question,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=cached,
        )

    def llm_response(
        self, messages, response: str, attempt: int, cached: bool
    ) -> None:
        """A raw answer of the LLM, recorded if asked for."""
        if self.llm_detail:
            self._write(
                "llm_response",
                messages=messages,
                response=response,
                attempt=attempt,
                cached=cached,
            )

    def llm_vote(self, answer, votes: dict[str, int]) -> None:
        """What the answers to a question came to, recorded if asked for."""
        if self.llm_detail:
            self._write("llm_vote", answer=answer, votes=votes)

    def _write(self, event: str, /, **fields) -> None:
        if self.path is not None:
            append_line(self.path, event, self.job, fields)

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
