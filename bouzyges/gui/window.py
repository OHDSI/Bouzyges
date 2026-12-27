import asyncio
import webbrowser
from importlib import resources

import yaml
from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges.parameters import PARAMS, read_config
from bouzyges.utils.logger import LOGGER

from .environment import EnvironmentDialog
from .log_handler import BouzygesLoggingSpace
from .pages import (
    AdvancedPage,
    GuidePage,
    InputPage,
    ModelPage,
    OutputPage,
    ReviewPage,
    SnomedPage,
    StepPage,
)
from .pages.model import HUMAN_MESSAGE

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
run at the end of it.
"""

    def __init__(self, loop: asyncio.AbstractEventLoop, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger = LOGGER.getChild("GUI")
        self.setWindowTitle("OHDSI Bouzyges")
        self.setWindowIcon(
            QtGui.QIcon(str(resources.files("bouzyges") / "icon.png"))
        )
        # .env is loaded by now; secrets reach PARAMS from the environment
        PARAMS.env.fill_from_env()
        LOGGER.setLevel(PARAMS.log.logging_level)

        # Async support
        self.loop = loop

        settings: list[StepPage] = []
        # From the start, to show what the steps have to say
        self.log_display = BouzygesLoggingSpace()
        LOGGER.addHandler(self.log_display)
        self.review = ReviewPage(settings)
        self.snomed = SnomedPage()
        self.guide = GuidePage()
        self.model = ModelPage()
        self.inputs = InputPage()
        self.output = OutputPage()
        self.advanced = AdvancedPage()
        settings += [
            self.snomed,
            self.guide,
            self.model,
            self.inputs,
            self.output,
            self.advanced,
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
        self.model.environment_requested.connect(self.edit_environment)
        self.review.running_changed.connect(self.running_changed)

        self.resize(980, 800)
        self.go_to(0)
        self.logger.info("Logging to GUI is initialized")

    def _build_layout(self) -> None:
        self.outline = QtWidgets.QListWidget()
        self.outline.setFixedWidth(210)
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

        self.back_button = QtWidgets.QPushButton("Back")
        self.back_button.clicked.connect(
            lambda: self.go_to(self.stack.currentIndex() - 1)
        )
        self.next_button = QtWidgets.QPushButton("Next")
        self.next_button.clicked.connect(
            lambda: self.go_to(self.stack.currentIndex() + 1)
        )
        # The log stays in sight on every step, unless turned off
        self.log_panel = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(self.log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.addWidget(QtWidgets.QLabel("Run log"))
        log_layout.addWidget(self.log_display.widget)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(self.stack)
        split.addWidget(self.log_panel)
        split.setChildrenCollapsible(False)
        # The step takes what a larger window adds
        split.setStretchFactor(0, 1)
        split.setSizes([590, 170])

        self.log_action = QtGui.QAction("Toggle run log", self)
        self.log_action.setCheckable(True)
        self.log_action.setChecked(True)
        self.log_action.setShortcut(QtGui.QKeySequence("Ctrl+L"))
        self.log_action.toggled.connect(self.log_panel.setVisible)
        log_button = QtWidgets.QToolButton()
        log_button.setDefaultAction(self.log_action)

        navigation = QtWidgets.QHBoxLayout()
        navigation.addWidget(log_button)
        navigation.addStretch()
        navigation.addWidget(self.back_button)
        navigation.addWidget(self.next_button)

        right = QtWidgets.QVBoxLayout()
        right.addWidget(split)
        right.addLayout(navigation)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.addWidget(self.outline)
        layout.addLayout(right, 1)
        self.setCentralWidget(central)

        self.outline.currentRowChanged.connect(self._show_step)

    ## Navigation
    def go_to(self, index: int) -> None:
        if 0 <= index < len(self.steps):
            self.outline.setCurrentRow(index)

    def _show_step(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.visited.add(self.steps[index])
        self.back_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(self.steps) - 1)
        self.refresh()

    def refresh(self) -> None:
        """Check every step and show the results."""
        for index, page in enumerate(self.steps[:-1]):
            item = self.outline.item(index)
            problems = page.check()
            page.show_problems(problems)
            valid = not problems
            # No tick for a step the user has not seen
            mark = None if valid and page not in self.visited else valid
            item.setIcon(_mark(mark))
            item.setToolTip("\n".join(m for _, m in problems))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, valid)
        self.review.show_state()

    def is_marked_valid(self, page: StepPage) -> bool:
        item = self.outline.item(self.steps.index(page))
        return item.data(QtCore.Qt.ItemDataRole.UserRole)

    def settings_changed(self) -> None:
        self.review.outcome = None
        self.refresh()

    def running_changed(self, running: bool) -> None:
        # Settings must not change under a run, but can be looked at
        for page in self.steps:
            if page is not self.review:
                page.setEnabled(not running)
        self.load_action.setEnabled(not running)
        self.environment_action.setEnabled(not running)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        for page in self.steps:
            page.reset()
        super().closeEvent(event)

    def load_pages(self) -> None:
        """Show PARAMS, after all of it was replaced."""
        for page in self.steps:
            page.reset()
            page.load()
        self.refresh()

    def warn_about_prompter(self) -> None:
        """Tell the user of a prompter that the window can not run."""
        if PARAMS.api.prompter == "human":
            self.logger.warning(HUMAN_MESSAGE)
            QtWidgets.QMessageBox.warning(
                self, "Prompter not available here", HUMAN_MESSAGE
            )

    def edit_environment(self) -> None:
        if EnvironmentDialog(self).exec():
            self.environment_changed()

    def environment_changed(self) -> None:
        self.model.connection.reset()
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
        action(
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
            "Environment variables",
            self.edit_environment,
        )

        view_menu.addAction(self.log_action)

        action(help_menu, "help-about", "About", self.about)
        action(help_menu, "help-about", "License", self.license)
        action(
            help_menu,
            "help-report-bug",
            "Report an issue or get help",
            self.report_issue,
            keys.HelpContents,
        )

    def about(self):
        label = (
            "Bouzyges is a tool for identifying the most specific "
            "ancestors of a set of terms in the SNOMED CT ontology."
            "\n\n"
            "All information is available at the project's GitHub page."
        )
        QtWidgets.QMessageBox.about(self, "About Bouzyges", label)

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

    def load_config(self):
        file = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select configuration file",
            filter=CONFIG_FILE_FILTER,
        )
        if not file[0]:  # empty if the dialog was cancelled
            return
        try:
            PARAMS.update(read_config(file[0]))
        except (OSError, ValueError, yaml.YAMLError) as e:
            self.logger.error(f"Invalid configuration {file[0]}: {e}")
            QtWidgets.QMessageBox.information(
                self,
                "Configuration not loaded",
                "This configuration file could not be loaded. Files "
                "saved before version 1.0.0 use an old format "
                "(`snowstorm_url`, `snomed_provider`) and must be "
                "re-created: use `snomed_url` and `snomed_api_schema` "
                '("snowstorm", "hermes" or "rf2") instead.\n\n'
                f"Details:\n{e}",
            )
            return
        self.load_pages()
        self.logger.info(f"Configuration loaded from {file[0]}")
        self.warn_about_prompter()

    def save_config(self):
        file = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save configuration file",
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
