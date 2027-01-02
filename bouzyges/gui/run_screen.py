"""\
The screen of a run: the one under way, one to resume, or an earlier one to
look at. All it shows about the terms is read from the history of the run.
"""

import asyncio
import os
from collections.abc import Callable, Hashable, Sequence

import qasync
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges import history
from bouzyges.core import Bouzyges
from bouzyges.file_io import create_run_directory
from bouzyges.history import HISTORY_FILE, REJECTED, RunHistory
from bouzyges.models import scg_expression
from bouzyges.parameters import PARAMS, config_yaml
from bouzyges.resume import Resume, ResumeError, load_resume
from bouzyges.utils.exceptions import InputError
from bouzyges.utils.logger import LOGGER, run_log_file

from .graph import GraphView, attribute_boxes, hierarchy_boxes
from .pages.base import ERROR_STYLE
from .releases import missing_release
from .settings import config_dialog_dir
from .widgets import heading, hint, set_icon

REFRESH_MS = 300
COLUMNS = ("Term", "Status", "Step", "Accepted", "Rejected")


class ConfigDialog(QtWidgets.QDialog):
    """The settings of a run, to read, copy or save, not to change."""

    def __init__(self, config: dict, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configuration of the run")
        self.resize(640, 600)
        self.text = QtWidgets.QPlainTextEdit(config_yaml(config))
        self.text.setReadOnly(True)
        self.text.setFont(
            QtGui.QFontDatabase.systemFont(
                QtGui.QFontDatabase.SystemFont.FixedFont
            )
        )

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        self.save_button = buttons.addButton(
            "Save", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
        )
        self.copy_button = buttons.addButton(
            "Copy", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole
        )
        self.save_button.clicked.connect(self.save)
        self.copy_button.clicked.connect(self.copy)
        set_icon(self.copy_button, QtGui.QIcon.ThemeIcon.EditCopy)
        set_icon(self.save_button, QtGui.QIcon.ThemeIcon.DocumentSave)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.text)
        layout.addWidget(buttons)

    def copy(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.text.toPlainText())

    def save(self) -> None:
        file, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save configuration",
            os.path.join(config_dialog_dir(), "config.yaml"),
        )
        if not file:
            return
        try:
            with open(file, "w", encoding="utf-8") as f:
                f.write(self.text.toPlainText())
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Could not save", str(e))


class RunScreen(QtWidgets.QWidget):
    start_requested = QtCore.pyqtSignal()
    """The user is leaving for the home screen"""
    resume_requested = QtCore.pyqtSignal(str)
    """The run in this directory is to be continued"""
    failed_to_start = QtCore.pyqtSignal(str)
    """A new run has not begun, so its settings are to be looked at again"""
    results_requested = QtCore.pyqtSignal()
    release_missing = QtCore.pyqtSignal(object)
    """The SNOMED CT release to run with is not downloaded"""
    """Every term of the run is over, so its place is the result screen"""

    def __init__(self, problems: Callable[[], list[str]]) -> None:
        super().__init__()
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self.problems = problems
        self.running = False
        self.resume: Resume | None = None
        """What the history of the run shown says is left of it"""
        self.resumed = False
        """The settings in place are those recorded by the run"""
        self.viewing = False
        """An earlier run is only looked at"""
        self.outcome: str | None = None
        self.input_error: str | None = None
        """Why the last run could not take its input"""
        self.view = RunHistory()
        self.config: dict | None = None
        self._job: asyncio.Task | None = None
        self._job_started = False
        """The terms of the job under way are being worked on"""
        self._stopping = False
        self._expanded: set[Hashable] = set()
        self._toggles: dict[Hashable, Hashable] = {}
        self._rows: dict[str, int] = {}
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.poll)
        self._build()

    def _build(self) -> None:
        self.title = heading("Run")
        self.overview = hint()
        self.release_label = QtWidgets.QLabel()
        self.release_label.hide()
        self.run_status = QtWidgets.QLabel()
        self.run_status.setStyleSheet("font-weight: bold;")
        self.run_status.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar()

        self.resume_button = QtWidgets.QPushButton("Resume")
        set_icon(self.resume_button, QtGui.QIcon.ThemeIcon.MediaPlaybackStart)
        self.resume_button.clicked.connect(
            lambda: self.resume_requested.emit(self.resume.run_dir)
        )
        self.stop_button = QtWidgets.QPushButton("Stop")
        set_icon(self.stop_button, QtGui.QIcon.ThemeIcon.MediaPlaybackStop)
        self.stop_button.clicked.connect(self.stop)
        self.config_button = QtWidgets.QPushButton("Review configuration")
        set_icon(self.config_button, QtGui.QIcon.ThemeIcon.DocumentProperties)
        self.config_button.clicked.connect(self.review_configuration)
        self.start_button = QtWidgets.QPushButton("Home")
        set_icon(self.start_button, QtGui.QIcon.ThemeIcon.GoHome)
        self.start_button.clicked.connect(lambda: self.start_requested.emit())
        self.buttons = QtWidgets.QHBoxLayout()
        self.buttons.addWidget(self.resume_button)
        self.buttons.addWidget(self.stop_button)
        self.buttons.addWidget(self.config_button)
        self.buttons.addStretch()
        self.buttons.addWidget(self.start_button)

        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            COLUMNS.index("Term"), QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        self.table.setColumnWidth(COLUMNS.index("Term"), 330)
        header.setSectionResizeMode(
            COLUMNS.index("Step"), QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.table.itemSelectionChanged.connect(self._term_selected)

        self.hierarchy = GraphView(legend=True)
        self.hierarchy.clicked.connect(self.toggle_group)
        self.hierarchy.collapse_requested.connect(self.collapse_groups)
        self.attributes = GraphView()
        # Not a label: compositions have no spaces to wrap at
        self.term_note = QtWidgets.QPlainTextEdit()
        self.term_note.setReadOnly(True)
        self.term_note.setMaximumHeight(4 * self.fontMetrics().lineSpacing())
        # Why there is no result: a rejected term has nothing to draw
        self.failure_note = QtWidgets.QPlainTextEdit()
        self.failure_note.setReadOnly(True)
        self.failure_note.setMaximumHeight(3 * self.fontMetrics().lineSpacing())
        self.failure_note.hide()
        hierarchy = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(hierarchy)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.failure_note)
        column.addWidget(self.hierarchy, 1)
        attributes = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(attributes)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.attributes, 1)
        column.addWidget(self.term_note)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(hierarchy, "Hierarchy")
        self.tabs.addTab(attributes, "Attributes")

        # Above the graphs, not beside them: its columns need the whole width
        self.terms = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.terms.addWidget(self.table)
        self.terms.addWidget(self.tabs)
        self.terms.setChildrenCollapsible(False)
        self.terms.setSizes([210, 400])
        self.terms.setStretchFactor(1, 1)
        top = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(top)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.overview)
        layout.addWidget(self.release_label)
        layout.addLayout(self.buttons)
        layout.addWidget(self.run_status)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.terms, 1)
        self._terms_layout = layout

        # The window puts the run log below
        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.split.addWidget(top)
        self.split.setChildrenCollapsible(False)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(self.split)

    ## What is shown
    def _clear(self, title: str) -> None:
        self.title.setText(title)
        self.view = RunHistory()
        self.resume = None
        self.resumed = False
        self.viewing = False
        self.outcome = None
        self.config = None
        self._expanded.clear()
        self._rows.clear()
        self.table.setRowCount(0)
        self.hierarchy.show_boxes([])
        self.hierarchy.set_collapsible(False)
        self.attributes.show_boxes([])
        self.term_note.clear()
        self.failure_note.clear()
        self.failure_note.hide()
        self.reset_progress()
        self._show_release()

    def open_new(self) -> None:
        """Make way for a new run."""
        self._clear("Run")
        self.config = PARAMS.model_dump()
        self.show_state()

    def open_resume(self, resume: Resume) -> None:
        """Show a run that can be continued, with its settings in place."""
        self._clear("Resume a run")
        self.resume = resume
        self.resumed = True
        self.config = PARAMS.model_dump()
        self._follow(resume.run_dir)
        self.show_state()

    def open_view(self, run_dir: str) -> None:
        """Show an earlier run."""
        self._clear("Earlier run")
        self.viewing = True
        self._follow(run_dir)
        self.config = self.view.config
        self.resume = self._left_of(run_dir)
        self.overview.setText(run_dir)
        self.show_state()

    def show_state(self) -> None:
        """Gate the buttons, and say what a run to resume has left."""
        resume = self.resume
        left = resume is not None and resume.remaining > 0
        # Until a viewed run is resumed, the settings in place are not its own
        problems = self.problems() if left and not self.viewing else []
        self.resume_button.setVisible(left and not self.running)
        self.resume_button.setEnabled(not problems and not self.running)
        self.stop_button.setVisible(not self.viewing)
        self.stop_button.setEnabled(self.running and not self._stopping)
        self.config_button.setEnabled(self.config is not None)
        self.start_button.setEnabled(not self.running)
        self.progress_bar.setVisible(not self.viewing)
        self.run_status.setVisible(not self.viewing)

        if resume:
            self._show_overview(problems)
        elif not self.viewing:
            self.overview.clear()
        self.overview.setVisible(bool(self.overview.text()))
        if not self.running:
            if resume:
                over = len(resume.done) + len(resume.failed)
                self.update_progress(over, len(resume.jobs))
                self.progress_bar.setEnabled(True)
            status = "Not ready" if problems else self.outcome or "Ready"
            self.run_status.setText(f"Status: {status}")

    def complete(self) -> bool:
        """Whether every term of the run shown is done or has failed."""
        # Some of the input may not even be in the history
        return self.view.completed(self.resume.jobs if self.resume else ())

    @property
    def run_dir(self) -> str | None:
        return self.view.path and os.path.dirname(self.view.path)

    def reload(self) -> None:
        """Read the history of the run shown again, after it was rewritten."""
        run_dir = self.run_dir
        self.view = RunHistory()
        self._rows.clear()
        self._expanded.clear()
        self.table.setRowCount(0)
        self._follow(run_dir)
        self.resume = self._left_of(run_dir)
        self.show_state()

    def take_back_terms(self) -> None:
        """Have the terms and graphs, which the result screen borrows, here."""
        if self.terms.parentWidget() is not self.split.widget(0):
            self._terms_layout.addWidget(self.terms, 1)
        self.hierarchy.show_open_states(True)
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )

    def _show_overview(self, problems: Sequence[str] = ()) -> None:
        """Say how many terms of the run to resume are done and left."""
        resume = self.resume
        done, failed = resume.done, resume.failed
        if self.running:
            # The history moves on; `resume` is what it was at the start
            done, failed = (
                {
                    job
                    for job, term in self.view.terms.items()
                    if term.shown(running=True).status == status
                }
                for status in (history.DONE, history.FAILED)
            )
        pending = len(resume.jobs - done - failed)
        lines = [
            f"{resume.run_dir}",
            f"Terms: {len(done)} done, {len(failed)} failed, "
            f"{pending} pending.",
        ]
        lines += [
            f'<span style="{ERROR_STYLE}">{problem}</span>'
            for problem in problems
        ]
        self.overview.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.overview.setText("<br>".join(lines))

    ## Reading the history
    def _left_of(self, run_dir: str) -> Resume | None:
        """What is left of a run, if its history can be resumed from."""
        if not os.path.exists(os.path.join(run_dir, HISTORY_FILE)):
            return None
        try:
            return load_resume(run_dir, allow_finished=True)
        except ResumeError as e:
            self.logger.warning(f"Can not resume: {e}")
            return None

    def _follow(self, run_dir: str) -> None:
        self.view.follow(os.path.join(run_dir, HISTORY_FILE))
        self.poll()

    def _show_release(self) -> None:
        header = self.view.header
        release = header and header.snomed_release
        self.release_label.setText(f"SNOMED CT release: {release}")
        self.release_label.setVisible(bool(release))

    def poll(self) -> None:
        """Show what the history has gained."""
        try:
            changed = self.view.update()
        except OSError:
            self.logger.exception("Could not read the history of the run")
            self._timer.stop()
            return
        self._show_release()
        for job in changed:
            self._show_row(job)
        if not changed:
            return
        if self.running and self.resume is not None:
            self._show_overview()
        if not self.table.selectedItems():
            self.table.selectRow(0)  # Draws it
        elif self.selected_job() in changed:
            self.show_term()

    def _show_row(self, job: str) -> None:
        term = self.view.terms[job]
        row = self._rows.get(job)
        if row is None:
            row = self._rows[job] = self.table.rowCount()
            self.table.insertRow(row)
            for column in range(len(COLUMNS)):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem())
            self.table.item(row, 0).setData(
                QtCore.Qt.ItemDataRole.UserRole, job
            )
        shown = term.shown(self.running)
        status = shown.status
        if status == history.FAILED and shown.error == REJECTED:
            status = "failure (rejected)"
        unfinished = status in (history.WAITING, history.RUNNING)
        if unfinished and not self.running:
            status = "pending"
        values = (
            term.term,
            status,
            shown.step,
            str(shown.count(history.ACCEPTED)),
            str(shown.count(history.REJECTED_CONCEPTS)),
        )
        for column, value in enumerate(values):
            item = self.table.item(row, column)
            item.setText(value)
            item.setToolTip(shown.error or value)

    def selected_job(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return rows[0].data(QtCore.Qt.ItemDataRole.UserRole)

    def _term_selected(self) -> None:
        self._expanded.clear()
        for view in (self.hierarchy, self.attributes):
            view.start_anew()
        self.show_term()

    def show_term(self) -> None:
        """Draw the selected term."""
        term = self.view.terms.get(self.selected_job())
        if term is None:
            return
        shown = term.shown(self.running)
        live = self.running and shown.status in (
            history.WAITING,
            history.RUNNING,
        )
        boxes, self._toggles = hierarchy_boxes(
            shown, self.view, self._expanded, live
        )
        self.hierarchy.show_boxes(boxes, live)
        self.hierarchy.set_collapsible(bool(self._expanded))
        self.attributes.show_boxes(
            attribute_boxes(term.term, shown, self.view), live
        )
        note = shown.error or ""
        if shown.status == history.DONE:
            note = scg_expression(
                [anchor.sctid for anchor in shown.anchors],
                {v.attribute: v.value for v in shown.values},
            )
        if note != self.term_note.toPlainText():
            self.term_note.setPlainText(note)
        self.term_note.setVisible(bool(note))

        reason = ""
        if shown.status == history.FAILED:
            reason = (
                "Failure (rejected): the user rejected the result, and its "
                "history was deleted."
                if shown.error == REJECTED
                else f"Failed: {shown.error}"
            )
        if reason != self.failure_note.toPlainText():
            self.failure_note.setPlainText(reason)
        self.failure_note.setVisible(bool(reason))

    def collapse_groups(self) -> None:
        self._expanded.clear()
        self.show_term()

    def toggle_group(self, key: Hashable) -> None:
        """Expand or collapse the group of rejected concepts clicked."""
        if group := self._toggles.get(key):
            self._expanded ^= {group}
            self.show_term()

    def review_configuration(self) -> None:
        if self.config is not None:
            ConfigDialog(self.config, self).exec()

    ## Running
    @qasync.asyncSlot()
    async def resume_now(self) -> None:
        await self.run()

    async def run(self) -> None:
        """Run the job described by PARAMS, or resume one."""
        # Files may have changed since the last check
        self.show_state()
        resuming = self.resume is not None
        if self.running or (
            resuming
            and not (self.resume.remaining and self.resume_button.isEnabled())
        ):
            return
        if missing := missing_release():
            self.release_missing.emit(missing)
            return

        self._stopping = False
        self._set_running(True)
        self._job_started = False
        self.input_error = None
        outcome = "Error occurred"
        run_dir = None
        try:
            if self.resume:
                # Anew: what is done may have changed
                self.resume = load_resume(self.resume.run_dir)
                run_dir = self.resume.run_dir
            else:
                run_dir = create_run_directory(PARAMS.out_dir)
                self.view.follow(os.path.join(run_dir, HISTORY_FILE))
            self.title.setText(f"Run {os.path.basename(run_dir)}")
            self._timer.start()
            with run_log_file(PARAMS.log.log_to_file, run_dir):
                self.logger.info(f"Run directory: {run_dir}")
                self._job = asyncio.ensure_future(self._run_job(run_dir))
                try:
                    # Results of the terms done are kept either way
                    outcome = (
                        "Finished"
                        if await self._job
                        else "Finished with errors, see the log"
                    )
                except asyncio.CancelledError:
                    # Not ours to swallow if the whole program is stopping
                    if asyncio.current_task().cancelling():
                        raise
                except InputError as e:
                    # The message is for the user to act on, not the log only
                    outcome = self.input_error = str(e)
                    self.logger.error(outcome)
                except Exception:
                    self.logger.exception("Could not complete the run")
        except OSError:
            self.logger.exception("Could not write to the output directory")
        except ResumeError:
            self.logger.exception("Could not resume the run")
        finally:
            self._timer.stop()
            if self._stopping:
                outcome = "Stopped. Results already obtained are kept"
                self.logger.warning("The run was stopped")
            self._job = None
            self.outcome = outcome
            if run_dir:
                # What is left of any run can be resumed at once
                self.resume = self._left_of(run_dir) or self.resume
            self._set_running(False)
            self.poll()
            # Terms that are left are not running any more
            for job in self.view.terms:
                self._show_row(job)
            self.show_term()

        if not (self._job_started or resuming or self._stopping):
            self.failed_to_start.emit(outcome)
        elif self._job_started and self.complete():
            self.results_requested.emit()

    async def _run_job(self, run_dir: str) -> bool:
        self._start_stage("Preparation")
        bouzyges = await Bouzyges.prepare(
            # The bar is for the terms, not for these steps
            progress_callback=lambda done, total: None,
            run_dir=run_dir,
            resume=self.resume,
        )
        self._job_started = True
        self._start_stage("Run")
        return await bouzyges.run(progress_callback=self.update_progress)

    def stop(self) -> None:
        """Abandon the run under way. What it has recorded stays."""
        if self._job is None or self._stopping:
            return
        self._stopping = True
        self.logger.warning("Stopping the run")
        self.stop_button.setEnabled(False)
        self.run_status.setText("Status: Stopping")
        self._job.cancel()

    def _set_running(self, running: bool) -> None:
        self.running = running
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
