"""\
Resuming a run in its directory: what its history says is done, and what the models
have already answered about the other terms.
"""

from __future__ import annotations

import dataclasses
import os

from bouzyges.decider import MODELS
from bouzyges.export import write_output
from bouzyges.file_io import FileReader
from bouzyges.history import (
    HISTORY_FILE,
    SCHEMA_VERSION,
    Answers,
    RunHistory,
)
from bouzyges.parameters import PARAMS, RunParameters
from bouzyges.prompt.validation import run_prompt_problems
from bouzyges.snomed import SnomedAPI
from bouzyges.utils.exceptions import BouzygesError


class ResumeError(BouzygesError):
    """The run can not be resumed."""


@dataclasses.dataclass
class Resume:
    """A run that is to be continued."""

    run_dir: str
    config: dict
    """Settings of the run, as recorded"""
    input_file: str
    snomed_release: str | None
    jobs: set[str]
    """Jobs of the input file"""
    done: set[str]
    failed: set[str]
    """Jobs that have failed and are not done"""
    answers: dict[str, Answers]
    rejected: set[str] = dataclasses.field(default_factory=set)
    """Jobs rejected and not done since"""

    @property
    def pending(self) -> int:
        """Jobs neither done nor failed."""
        return len(self.jobs - self.done - self.failed)

    @property
    def remaining(self) -> int:
        """Jobs left to do."""
        return len(self.jobs - self.done)

    def write_output(self) -> None:
        """\
Write the output file of the run anew, whatever is on disk, if the run is
completed. Takes no server, as all of it is in the history.
"""
        params = RunParameters(**self.config)
        if params.format == "history_only":
            return
        history = RunHistory.load(os.path.join(self.run_dir, HISTORY_FILE))
        if history.completed(self.jobs):
            write_output(
                history,
                os.path.join(self.run_dir, params.output_file),
                params.format,
                params.write,
            )

    def apply(self) -> None:
        """Set PARAMS to the recorded settings. Secrets stay as they are."""
        PARAMS.update(self.config)
        # Both may have been relative, and the directory may have moved
        PARAMS.read.file = self.input_file
        PARAMS.out_dir = os.path.dirname(self.run_dir)
        # Missing files are reported where the run is checked
        PARAMS.load_environment()

    async def check_release(self, snomed: SnomedAPI) -> None:
        """Raise unless the server has the SNOMED CT release of the run."""
        date = await snomed.get_release_date()
        release = date and date.isoformat()
        if release != self.snomed_release:
            raise ResumeError(
                f"The run used the SNOMED CT release {self.snomed_release}, "
                f"and the server has {release}. Start a new run instead"
            )


def load_resume(run_dir: str, allow_finished: bool = False) -> Resume:
    """Read what is needed to resume the run in `run_dir`."""
    run_dir = os.path.abspath(run_dir)
    path = os.path.join(run_dir, HISTORY_FILE)
    if not os.path.isfile(path):
        raise ResumeError(f"{run_dir} has no {HISTORY_FILE}")
    try:
        history = RunHistory.load(path)
    except OSError as e:
        raise ResumeError(f"Could not read {path}: {e}") from e
    header = history.header
    if header is None:
        raise ResumeError(f"{path} does not record the settings of the run")

    # First, as the rest of another version may not be what is expected here
    version = header.format
    if version != SCHEMA_VERSION:
        recorded = "(not recorded)" if version is None else version
        raise ResumeError(
            f"The history has schema version {recorded}, and this Bouzyges "
            f"resumes schema version {SCHEMA_VERSION}. Start a new run instead"
        )

    try:
        params = RunParameters(**header.config)
        if problems := run_prompt_problems(params):
            raise ValueError(" ".join(problems))
    except (TypeError, ValueError) as e:
        raise ResumeError(
            f"The settings recorded in {path} no longer load: {e}"
        ) from e

    input_file = header.input_file or os.path.abspath(params.read.file)
    reader = FileReader(params.read.model_copy(update={"file": input_file}))
    try:
        reader.read()
        jobs = {portrait.job_id for portrait in reader.parse()}
    except Exception as e:
        raise ResumeError(f"Could not read the input {input_file}: {e}") from e

    terms = history.terms.values()
    resume = Resume(
        run_dir=run_dir,
        config=header.config,
        input_file=input_file,
        snomed_release=header.snomed_release,
        jobs=jobs,
        done={term.job for term in terms if term.done} & jobs,
        failed={term.job for term in terms if term.failed} & jobs,
        answers={term.job: term.answers(MODELS) for term in terms},
        rejected={term.job for term in terms if term.rejected},
    )
    if not resume.remaining and not allow_finished:
        raise ResumeError(f"Nothing is left to do in {run_dir}")
    return resume
