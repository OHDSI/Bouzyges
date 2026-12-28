"""Step: check the settings and run."""

import asyncio
import html
from collections.abc import Sequence

import qasync
from PyQt6 import QtCore, QtWidgets

from bouzyges.core import Bouzyges
from bouzyges.file_io import create_run_directory
from bouzyges.parameters import PARAMS
from bouzyges.resume import Resume, ResumeError, load_resume
from bouzyges.utils.logger import run_log_file

from .base import ERROR_STYLE, StepPage


class ReviewPage(StepPage):
    title = "Review and run"
    intro = (
        "Check the settings, then run. Choose a step on the left to change it."
    )
    fill = True

    running_changed = QtCore.pyqtSignal(bool)
    step_requested = QtCore.pyqtSignal(int)

    def __init__(self, steps: Sequence[StepPage]) -> None:
        super().__init__()
        self.steps = steps
        self.running = False
        self.resume: Resume | None = None
        """The run that is being resumed, if it is not a new one"""
        self.outcome: str | None = None
        """How the last run ended, until a setting changes"""
        self._job: asyncio.Task | None = None
        self._stopping = False

        self.overview = QtWidgets.QLabel()
        self.overview.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.overview.setWordWrap(True)
        self.overview.linkActivated.connect(
            lambda link: self.step_requested.emit(int(link))
        )
        self.body.addWidget(self.overview)

        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.setMinimumWidth(120)
        self.run_button.clicked.connect(self.run_clicked)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setMinimumWidth(100)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.run_status = QtWidgets.QLabel()
        self.run_status.linkActivated.connect(
            lambda link: self.step_requested.emit(int(link))
        )
        self.run_status.setStyleSheet("font-weight: bold;")
        run_layout = QtWidgets.QHBoxLayout()
        run_layout.addWidget(self.run_button)
        run_layout.addWidget(self.stop_button)
        self.run_status.setWordWrap(True)
        run_layout.addWidget(self.run_status, 1)
        self.body.addLayout(run_layout)

        self.progress_bar = QtWidgets.QProgressBar()
        self.reset_progress()
        self.body.addWidget(self.progress_bar)

        self.body.addStretch()

    def stop(self) -> None:
        """Abandon the run under way. What it has written stays."""
        if self._job is None or self._stopping:
            return
        self._stopping = True
        self.logger.warning("Stopping the run")
        self.stop_button.setEnabled(False)
        self.run_status.setText("Status: Stopping...")
        self._job.cancel()

    def reset(self) -> None:
        self.stop()

    def _load(self) -> None:
        self.outcome = None
        self.reset_progress()

    def show_resume(self, resume: Resume | None) -> None:
        self.resume = resume
        self.outcome = None
        self.run_button.setText("Resume" if resume else "Run")
        self.intro_label.setText(
            "Check what is left to do, then resume." if resume else self.intro
        )
        self.show_state()

    def _show_resume_state(self) -> None:
        """Count the terms of the run to resume, and gate the button."""
        resume = self.resume
        problems = [p for step in self.steps for p in step.problems()]
        lines = [
            f"Resuming the run in <b>{html.escape(resume.run_dir)}</b>, with "
            "the settings it had.",
            f"Terms: {len(resume.done)} done, {len(resume.failed)} failed, "
            f"{resume.pending} pending.",
        ]
        lines += [
            f'<span style="{ERROR_STYLE}">{html.escape(p)}</span>'
            for p in problems
        ]
        self.overview.setText("<br>".join(lines))
        self.run_button.setEnabled(
            not problems and not self.running and resume.remaining > 0
        )
        if self.running:
            return
        status = "Not ready" if problems else self.outcome or "Ready"
        self.run_status.setText(f"Status: {status}")

    def show_state(self) -> None:
        """List the settings and what is wrong with them, and gate Run."""
        if self.resume:
            self._show_resume_state()
            return
        rows = []
        invalid = []
        for index, step in enumerate(self.steps):
            problems = step.problems()
            link = f'<a href="{index}">{index + 1}. {step.title}</a>'
            if problems:
                invalid.append(link)
            lines = [html.escape(step.summary())]
            lines += [
                f'<span style="{ERROR_STYLE}">{html.escape(p)}</span>'
                for p in problems
            ]
            rows.append(
                f"<tr><td>{link}&nbsp;&nbsp;</td>"
                f"<td>{'<br>'.join(lines)}</td></tr>"
            )
        self.overview.setText(f'<table cellpadding="2">{"".join(rows)}</table>')
        self.run_button.setEnabled(not invalid and not self.running)
        if self.running:
            return
        if invalid:
            status = f"Not ready, fix {', '.join(invalid)}"
        else:
            status = self.outcome or "Ready"
        self.run_status.setText(f"Status: {status}")

    @qasync.asyncSlot()
    async def run_clicked(self) -> None:
        await self.run()

    async def run(self) -> None:
        """Run the job described by PARAMS, or resume one."""
        # Files may have changed since the last check
        self.show_state()
        if not self.run_button.isEnabled():
            return

        self._stopping = False
        self._set_running(True)
        outcome = "Error occurred"
        try:
            if self.resume:
                # Anew: what is done may have changed
                self.resume = load_resume(self.resume.run_dir)
                run_dir = self.resume.run_dir
            else:
                run_dir = create_run_directory(PARAMS.out_dir)
            with run_log_file(PARAMS.log.log_to_file, run_dir):
                self.logger.info(f"Run directory: {run_dir}")
                self._job = asyncio.ensure_future(self._run_job(run_dir))
                try:
                    # Results of the terms done are written either way
                    outcome = (
                        "Finished"
                        if await self._job
                        else "Finished with errors, see the log"
                    )
                except asyncio.CancelledError:
                    # Not ours to swallow if the whole program is stopping
                    if asyncio.current_task().cancelling():
                        raise
                except Exception:
                    self.logger.exception("Could not complete the run")
        except OSError:
            self.logger.exception("Could not write to the output directory")
        except ResumeError:
            self.logger.exception("Could not resume the run")
        finally:
            if self._stopping:
                outcome = "Stopped. Results already written are kept"
                self.logger.warning("The run was stopped")
            self._job = None
            self.reset_progress()
            self.outcome = outcome
            if self.resume:
                self._count_again()
            self._set_running(False)

    def _count_again(self) -> None:
        try:
            self.resume = load_resume(self.resume.run_dir, allow_finished=True)
        except ResumeError:
            self.logger.exception("Could not read the history of the run")

    async def _run_job(self, run_dir: str) -> bool:
        self._start_stage("Preparation")
        bouzyges = await Bouzyges.prepare(
            progress_callback=self.update_progress,
            run_dir=run_dir,
            resume=self.resume,
        )
        self._start_stage("Run")
        return await bouzyges.run(progress_callback=self.update_progress)

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.running_changed.emit(running)
        self.stop_button.setEnabled(running)
        self.show_state()

    def _start_stage(self, name: str) -> None:
        self.logger.info(f"Starting {name}")
        self.run_status.setText(f"Status: Bouzy ({name})")
        self.reset_progress()
        self.progress_bar.setEnabled(True)

    def update_progress(self, value: int, maximum: int) -> None:
        self.progress_bar.setRange(0, maximum)
        self.progress_bar.setValue(value)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat(f"{value}/{maximum}")

    def reset_progress(self) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setEnabled(False)
