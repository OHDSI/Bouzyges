import asyncio
import os
import webbrowser
from importlib import resources

import qasync
import yaml
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.history import HISTORY_FILE
from bouzyges.parameters import PARAMS, read_config
from bouzyges.snomedctl import ReleaseNotAvailable, iso_date
from bouzyges.resume import Resume, ResumeError, load_resume
from bouzyges.utils import env
from bouzyges.utils.logger import LOGGER

from .environment import EnvironmentDialog
from .settings import (
    config_dialog_dir,
    remember_env_files,
    remembered_env_files,
)
from .log_handler import BouzygesLoggingSpace
from .pages import (
    AdvancedPage,
    GuidePage,
    EnvironmentPage,
    InputPage,
    ModelPage,
    OutputPage,
    ReviewPage,
    SnomedPage,
    StepPage,
    SystemOnePage,
)
from .releases import ReleaseManager, missing_release
from .result_screen import ResultScreen
from .run_screen import RunScreen
from .welcome import WelcomeScreen
from .widgets import set_icon

CONFIG_FILE_FILTER = "Configuration (*.yaml *.yml *.json);;All files (*)"


def _mark(valid: bool | None) -> QtGui.QIcon:
    """\
The status mark of a step in the outline: wrong, fine, or (None) nothing to say.
"""
    size = 32
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    if valid is None:
        painter.setPen(QtGui.QPen(QtGui.QColor("#909090"), 3))
        painter.drawEllipse(3, 3, size - 6, size - 6)
    else:
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#2e8b57" if valid else "#d35400"))
        painter.drawEllipse(1, 1, size - 2, size - 2)
        font = painter.font()
        font.setPixelSize(22)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("white"))
        painter.drawText(
            pixmap.rect(),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            "\u2713" if valid else "!",
        )
    painter.end()
    return QtGui.QIcon(pixmap)


class BouzygesWindow(QtWidgets.QMainWindow):
    """\
Main window of Bouzyges: the steps of a configuration in an outline, and the
run at the end of it. A run has a screen of its own, without the steps. The
window may start on a welcome screen, from which an earlier run can be opened
on that screen, to review or resume it.
"""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *args,
        welcome: bool = False,
        resume: Resume | None = None,
        imported: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.logger = LOGGER.getChild("GUI")
        self.setWindowTitle("OHDSI Bouzyges")
        self.setWindowIcon(
            QtGui.QIcon(str(resources.files("bouzyges") / "icon.png"))
        )
        # An opened config says which files to read, else what was used last
        if imported is not None:
            remember_env_files(PARAMS.env_files)
        # A finished run is only shown, so its settings do not come in place
        elif resume is None or not resume.remaining:
            PARAMS.env_files = remembered_env_files()
        # Missing files are a problem of the model step
        PARAMS.load_environment()
        # What the steps go back to when their settings are discarded
        self._fresh_settings = PARAMS.model_copy(deep=True)
        LOGGER.setLevel(PARAMS.log.logging_level)

        # Async support
        self.loop = loop

        settings: list[StepPage] = []
        # From the start, to show what the steps have to say
        self.log_display = BouzygesLoggingSpace()
        LOGGER.addHandler(self.log_display)
        self.review = ReviewPage(settings)
        self.run_screen = RunScreen(
            lambda: [p for page in settings for p in page.problems()]
        )
        self.environment = EnvironmentPage()
        self.snomed = SnomedPage()
        self.guide = GuidePage()
        self.model = ModelPage()
        self.systemone = SystemOnePage()
        self.inputs = InputPage()
        self.output = OutputPage()
        self.advanced = AdvancedPage()
        settings += [
            self.snomed,
            self.guide,
            self.systemone,
            self.model,
            self.inputs,
            self.output,
            self.advanced,
            self.environment,
        ]
        self.steps: list[StepPage] = [*settings, self.review]
        self.visited: set[StepPage] = set()

        self._build_layout()
        menubar = self.menuBar()
        if menubar is not None:
            self.populate_menu(menubar)

        for page in settings:
            page.changed.connect(self.settings_changed)
        self.review.step_requested.connect(self.go_to)
        self.environment.environment_requested.connect(self.edit_environment)
        self.environment.environment_changed.connect(self.environment_changed)
        # These steps need only their own variables
        for page in (self.model, self.systemone):
            page.environment_requested.connect(
                lambda page=page: self.edit_environment(names=page.variables())
            )
        self.review.run_requested.connect(self.start_run)
        self.run_screen.start_requested.connect(self.to_start)
        self.run_screen.failed_to_start.connect(self.back_to_review)
        self.run_screen.resume_requested.connect(self.resume_run)
        self.run_screen.results_requested.connect(self._show_result_screen)
        self.result_screen.retry_requested.connect(self.resume_run)
        self.result_screen.start_requested.connect(self.to_start)
        self.welcome.new_requested.connect(self.start_new)
        self.welcome.open_requested.connect(self.pick_run)
        self.welcome.load_requested.connect(self.load_from_start)
        # Made when first asked for
        self.release_manager: ReleaseManager | None = None
        self.welcome.releases_requested.connect(lambda: self.open_releases())
        self.snomed.releases_requested.connect(self.open_releases)
        self.run_screen.release_missing.connect(self._offer_later)

        # Smaller than this, the steps and the log leave each other no room
        # The width is left to the layout, which knows that of the buttons
        self.setMinimumHeight(600)
        self.resize(980, 800)
        self.go_to(0)
        if imported:
            self.show_imported()
        if resume and resume.remaining:
            self.open_resume(resume)
        elif resume:
            self.open_view(resume.run_dir)
        elif welcome:
            self._show_welcome()
        self.logger.info("Logging to GUI is initialized")

    def _build_layout(self) -> None:
        self.outline = QtWidgets.QListWidget()
        self.outline.setIconSize(QtCore.QSize(18, 18))
        self.outline.setSpacing(3)
        self.stack = QtWidgets.QStackedWidget()
        for number, page in enumerate(self.steps, start=1):
            self.outline.addItem(f"{number}. {page.title}")
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        self.outline.item(len(self.steps) - 1).setIcon(_mark(None))
        # Wide enough for the names of the steps in whatever font
        # (the icon, which most steps do not have yet, and the margins)
        self.outline.setFixedWidth(
            max(210, self.outline.sizeHintForColumn(0) + 40)
        )

        self.back_button = QtWidgets.QPushButton("Back")
        set_icon(self.back_button, QtGui.QIcon.ThemeIcon.GoPrevious)
        self.back_button.clicked.connect(
            lambda: self.go_to(self.stack.currentIndex() - 1)
        )
        self.next_button = QtWidgets.QPushButton("Next")
        set_icon(self.next_button, QtGui.QIcon.ThemeIcon.GoNext)
        self.next_button.clicked.connect(
            lambda: self.go_to(self.stack.currentIndex() + 1)
        )
        # The log stays in sight on every step, unless turned off
        self.log_panel = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(self.log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.addWidget(QtWidgets.QLabel("Run log"))
        log_layout.addWidget(self.log_display.widget)

        split = self.wizard_split = QtWidgets.QSplitter(
            QtCore.Qt.Orientation.Vertical
        )
        split.addWidget(self.stack)
        split.addWidget(self.log_panel)
        split.setChildrenCollapsible(False)
        # The step takes what a larger window adds
        split.setStretchFactor(0, 1)
        split.setSizes([590, 170])

        self.log_action = QtGui.QAction("Show run log", self)
        self.log_action.setCheckable(True)
        self.log_action.setChecked(False)
        self.log_panel.setVisible(False)
        self.log_action.setShortcut(QtGui.QKeySequence("Ctrl+L"))
        self.log_action.toggled.connect(self.log_panel.setVisible)
        self.log_action.setIcon(
            QtGui.QIcon.fromTheme(QtGui.QIcon.ThemeIcon.FormatJustifyLeft)
        )
        log_button = QtWidgets.QToolButton()
        log_button.setDefaultAction(self.log_action)
        log_button.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.run_screen.buttons.insertWidget(3, self._log_button())

        self.start_button = QtWidgets.QPushButton("Home")
        set_icon(self.start_button, QtGui.QIcon.ThemeIcon.GoHome)
        self.start_button.setToolTip("Set up a new run, or open an earlier one")
        self.start_button.clicked.connect(self.to_start)

        navigation = QtWidgets.QHBoxLayout()
        navigation.addWidget(self.start_button)
        navigation.addWidget(log_button)
        navigation.addStretch()
        navigation.addWidget(self.back_button)
        navigation.addWidget(self.next_button)

        right = QtWidgets.QVBoxLayout()
        right.addWidget(split)
        right.addLayout(navigation)

        self.wizard = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(self.wizard)
        layout.addWidget(self.outline)
        layout.addLayout(right, 1)
        self.result_screen = ResultScreen(self.run_screen)
        self.result_screen.buttons.insertWidget(3, self._log_button())
        self.welcome = WelcomeScreen()
        self.screens = QtWidgets.QStackedWidget()
        self.screens.addWidget(self.wizard)
        self.screens.addWidget(self.welcome)
        self.screens.addWidget(self.run_screen)
        self.screens.addWidget(self.result_screen)
        self.setCentralWidget(self.screens)

        self.outline.currentRowChanged.connect(self._show_step)

    def _log_button(self) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setDefaultAction(self.log_action)
        button.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        return button

    ## Screens
    def _show_welcome(self) -> None:
        # A configuration is loaded into the steps, which are not in sight
        self.load_action.setEnabled(False)
        self.save_action.setEnabled(False)
        self.environment_action.setEnabled(False)
        self.screens.setCurrentWidget(self.welcome)

    def _show_wizard(self) -> None:
        self._take_log(self.wizard_split)
        self.load_action.setEnabled(True)
        self.save_action.setEnabled(True)
        self.environment_action.setEnabled(True)
        self.screens.setCurrentWidget(self.wizard)

    def _show_result_screen(self) -> None:
        self.result_screen.show_run()
        self._take_log(self.result_screen.split)
        self.load_action.setEnabled(False)
        self.save_action.setEnabled(False)
        self.environment_action.setEnabled(False)
        self.screens.setCurrentWidget(self.result_screen)

    def _show_run_screen(self) -> None:
        self.run_screen.take_back_terms()
        self._take_log(self.run_screen.split)
        self.load_action.setEnabled(False)
        self.save_action.setEnabled(False)
        self.environment_action.setEnabled(False)
        self.screens.setCurrentWidget(self.run_screen)

    def _take_log(self, split: QtWidgets.QSplitter) -> None:
        """Move the run log below what `split` shows."""
        if self.log_panel.parentWidget() is split:
            return
        split.addWidget(self.log_panel)
        # What is above takes what a larger window adds
        split.setStretchFactor(0, 1)
        split.setSizes([590, 170])
        self.log_panel.setVisible(self.log_action.isChecked())

    def start_new(self) -> None:
        """Go to the steps of a new run, where the user left them."""
        self._show_wizard()

    def load_from_start(self) -> None:
        """Go to the steps with a configuration file in them."""
        if self.load_config():
            self._show_wizard()
            self.go_to(0)

    @qasync.asyncSlot()
    async def start_run(self) -> None:
        await self.run_new()

    async def run_new(self) -> None:
        """Run what the steps describe, on the screen of the run."""
        # Files may have changed since the last check
        self.review.show_state()
        if not self.review.run_button.isEnabled():
            return
        if missing := missing_release():
            self._offer_later(missing)
            return
        self.run_screen.open_new()
        self._show_run_screen()
        await self.run_screen.run()

    def back_to_review(self, outcome: str) -> None:
        """A run that has not begun leaves its settings to be changed."""
        self._show_wizard()
        self.go_to(self.steps.index(self.review))
        if error := self.run_screen.input_error:
            self.inputs.refuse(error)
        self.review.outcome = outcome
        # The marks of the steps as well as the review
        self.refresh()

    ## SNOMED CT releases
    def open_releases(self, wanted: str | None = None) -> None:
        if self.release_manager is None:
            self.release_manager = ReleaseManager(self)
            self.release_manager.releases_changed.connect(
                self._releases_changed
            )
            self.release_manager.environment_changed.connect(
                self._environment_edited
            )
            self.release_manager.finished.connect(
                lambda _: self.snomed.releases_closed()
            )
        self.release_manager.show_releases(wanted)

    def _releases_changed(self) -> None:
        self.snomed.show_releases()
        # What was tested and looked up may be of another release
        self.snomed.reset()
        self.refresh()

    def _environment_edited(self) -> None:
        self.environment.load()
        self.environment_changed()

    def _offer_later(self, missing: ReleaseNotAvailable) -> None:
        # Not from within a task: a dialog runs an event loop of its own
        QtCore.QTimer.singleShot(0, lambda: self.offer_download(missing))

    def offer_download(self, missing: ReleaseNotAvailable) -> None:
        """Ask to download the release that a run needs."""
        buttons = QtWidgets.QMessageBox.StandardButton
        needed = (
            f"The release {iso_date(missing.release)} is"
            if missing.release
            else "A release is"
        )
        answer = QtWidgets.QMessageBox.question(
            self,
            "Download SNOMED CT first?",
            f"{needed} needed and not downloaded. Download SNOMED CT first?",
            buttons.Yes | buttons.No,
            buttons.Yes,
        )
        if answer == buttons.Yes:
            self.open_releases(missing.release)

    def to_start(self) -> None:
        """Leave for the home screen, discarding what was entered."""
        if self.run_screen.running:
            return
        screen = self.screens.currentWidget()
        on_run = screen in (self.run_screen, self.result_screen)
        if on_run and self.run_screen.viewing:
            pass  # Nothing was entered for it, and nothing was changed
        elif on_run and self.run_screen.resumed:
            # Nothing was entered for it, and secrets stay as they are
            self._restore_settings()
        elif self._confirm_discard():
            env.set_session({})
            self._restore_settings()
            remember_env_files(PARAMS.env_files)
        else:
            return
        self._show_welcome()

    def _confirm_discard(self) -> bool:
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self,
            "Return to the home screen?",
            "The settings entered here will be discarded, environment "
            "variables included.",
            buttons.Yes | buttons.No,
            buttons.No,
        )
        return answer == buttons.Yes

    def _restore_settings(self) -> None:
        """Put the settings and the steps as they were at the start."""
        fresh = self._fresh_settings.model_copy(deep=True)
        for name in type(fresh).model_fields:
            if name != "env":
                setattr(PARAMS, name, getattr(fresh, name))
        PARAMS.log.update(PARAMS.log.logging_level)
        PARAMS.load_environment()
        self.go_to(0)
        self.visited = set()
        self.load_pages()

    def resume_run(self, run_dir: str) -> None:
        """Continue the run in `run_dir`, if it can be."""
        try:
            resume = load_resume(run_dir)
        except ResumeError as e:
            self.logger.error(f"Can not resume: {e}")
            QtWidgets.QMessageBox.warning(self, "Can not resume", str(e))
            return
        self.open_resume(resume)

    def open_resume(self, resume: Resume) -> None:
        """Resume a run at once, with its settings in place."""
        resume.apply()
        self.load_pages()
        self.run_screen.open_resume(resume)
        self._show_run_screen()
        # Once the event loop runs; with problems it waits for them to be fixed
        if self.loop:
            self.loop.call_soon(self.run_screen.resume_now)

    def pick_run(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select the history of the run",
            PARAMS.out_dir,
            f"Run history ({HISTORY_FILE})",
        )
        if not path:  # empty if the dialog was cancelled
            return
        self.open_view(os.path.dirname(path))

    def open_view(self, run_dir: str) -> None:
        """Show an earlier run."""
        try:
            self.run_screen.open_view(run_dir)
        except (OSError, KeyError, TypeError) as e:
            self.logger.error(f"Can not show the run: {e!r}")
            problem = f"The history in {run_dir} can not be read: {e!r}"
        else:
            if self.run_screen.view.terms:
                if self.run_screen.complete():
                    self._show_result_screen()
                else:
                    self._show_run_screen()
                return
            problem = f"There is no run history in {run_dir}."
        QtWidgets.QMessageBox.warning(self, "Can not show the run", problem)

    ## Navigation
    def go_to(self, index: int) -> None:
        if 0 <= index < len(self.steps):
            self.outline.setCurrentRow(index)

    def _show_step(self, index: int) -> None:
        # A step is judged once the user has left it
        left = self.stack.currentIndex()
        if left != index:
            self.visited.add(self.steps[left])
        self.stack.setCurrentIndex(index)
        self.back_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(self.steps) - 1)
        self.refresh()

    def refresh(self) -> None:
        """Check every step and show the results."""
        for index, page in enumerate(self.steps[:-1]):
            item = self.outline.item(index)
            problems = page.check() + page.run_failures()
            page.show_problems(problems)
            valid = not problems
            mark = valid if page in self.visited else None
            item.setIcon(_mark(mark))
            item.setToolTip("\n".join(m for _, m in problems))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, valid)
        self.review.show_state()
        if self.run_screen.resume:
            self.run_screen.show_state()

    def is_marked_valid(self, page: StepPage) -> bool:
        item = self.outline.item(self.steps.index(page))
        return item.data(QtCore.Qt.ItemDataRole.UserRole)

    def settings_changed(self) -> None:
        self.review.outcome = None
        self.refresh()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.run_screen.stop()
        if self.release_manager is not None:
            self.release_manager.stop()
            # Not left on screen, which would keep the application running
            self.release_manager.hide()
        self.snomed.athena.cancel()
        for page in self.steps:
            page.reset()
        super().closeEvent(event)

    async def finish(self) -> None:
        """Wait for what closing the window has stopped."""
        if self.release_manager is not None:
            await self.release_manager.finish()

    def load_pages(self) -> None:
        """Show PARAMS, after all of it was replaced."""
        for page in self.steps:
            page.reset()
            page.load()
        self.refresh()

    def show_imported(self) -> None:
        """Show the settings of a file, and judge every step by them."""
        self.visited.update(self.steps[:-1])
        self.load_pages()

    # Keyword only: the menu action would pass whether it is checked
    def edit_environment(self, *, names: tuple[str, ...] | None = None) -> None:
        if EnvironmentDialog(self, names).exec():
            self.environment.load()
            self.environment_changed()

    def environment_changed(self) -> None:
        self.model.connection.reset()
        self.systemone.connection.reset()
        self.settings_changed()

    ## Menu
    def populate_menu(self, menubar: QtWidgets.QMenuBar) -> None:
        file_menu = menubar.addMenu("File")
        edit_menu = menubar.addMenu("Edit")
        view_menu = menubar.addMenu("View")
        help_menu = menubar.addMenu("Help")

        if None in (file_menu, edit_menu, view_menu, help_menu):
            raise RuntimeError("Could not create menu bar")

        def action(menu, icon, text, slot, shortcut=None):
            item = QtGui.QAction(
                icon=QtGui.QIcon.fromTheme(icon), text=text, parent=self
            )
            item.triggered.connect(slot)
            if shortcut is not None:
                item.setShortcut(shortcut)
            menu.addAction(item)
            return item

        keys = QtGui.QKeySequence.StandardKey
        self.load_action = action(
            file_menu,
            "document-open",
            "Load configuration",
            self.load_config,
            keys.Open,
        )
        self.save_action = action(
            file_menu,
            "document-save",
            "Save configuration",
            self.save_config,
            keys.Save,
        )
        action(file_menu, "application-exit", "Quit", self.close, keys.Quit)

        self.environment_action = action(
            edit_menu,
            "preferences-system",
            "Edit environment variables",
            self.edit_environment,
        )

        view_menu.addAction(self.log_action)

        action(
            help_menu,
            "help-contents",
            "User guide",
            self.open_guide,
            keys.HelpContents,
        )
        action(help_menu, "help-about", "About", self.about)
        action(help_menu, "help-about", "License", self.license)
        action(
            help_menu,
            "help-report-bug",
            "Report an issue or get help",
            self.report_issue,
        )

    def about(self):
        label = (
            "Bouzyges is a tool for identifying the most specific "
            "ancestors of a set of terms in the SNOMED CT ontology."
            "\n\n"
            "All information is available at the project's GitHub page."
        )
        QtWidgets.QMessageBox.about(self, "About Bouzyges", label)

    def open_guide(self):
        webbrowser.open("https://ohdsi.github.io/Bouzyges/guide/gui/")

    def report_issue(self):
        webbrowser.open("https://github.com/OHDSI/Bouzyges")

    def license(self):
        QtWidgets.QMessageBox.about(
            self,
            "License",
            """\
Copyright ©️ 2024 Eduard Korchmar, EPAM Systems and OHDSI community

This program is free software: you can redistribute it and/or modify \
it under the terms of the GNU General Public License as published by \
the Free Software Foundation, either version 3 of the License, or \
(at your option) any later version.

This program is distributed in the hope that it will be useful, \
but WITHOUT ANY WARRANTY; without even the implied warranty of \
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the \
GNU General Public License for more details.

You should have received a copy of the GNU General Public License \
along with this program.  If not, see <https://www.gnu.org/licenses/>.

Bouzyges logo is generated by DALL-E model by OpenAI and is not copyrightable.
""",
        )

    def load_config(self) -> bool:
        """Take the settings of a file the user picks, if it has any."""
        file = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select configuration file",
            config_dialog_dir(),
            filter=CONFIG_FILE_FILTER,
        )
        if not file[0]:  # empty if the dialog was cancelled
            return False
        try:
            PARAMS.update(read_config(file[0]))
        except (OSError, ValueError, yaml.YAMLError) as e:
            self.logger.error(f"Invalid configuration {file[0]}: {e}")
            QtWidgets.QMessageBox.information(
                self,
                "Configuration not loaded",
                "This configuration file could not be loaded. In files of an "
                "earlier format, the `api` section has to be split into "
                "`snomed`, `eg`, `llm` and `run`, and `prompts` moved to "
                "`llm.prompts`.\n\n"
                f"Details:\n{e}",
            )
            return False
        for problem in PARAMS.load_environment():
            self.logger.warning(problem)
        remember_env_files(PARAMS.env_files)
        self.show_imported()
        self.logger.info(f"Configuration loaded from {file[0]}")
        return True

    def save_config(self):
        file = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save configuration file",
            config_dialog_dir(),
            filter=CONFIG_FILE_FILTER,
        )
        if not file[0]:  # empty if the dialog was cancelled
            return
        try:
            PARAMS.save(file[0])
        except OSError as e:
            self.logger.error(f"Could not save {file[0]}: {e}")
            QtWidgets.QMessageBox.warning(
                self, "Configuration not saved", str(e)
            )
            return
        self.logger.info(f"Configuration saved to {file[0]}")
