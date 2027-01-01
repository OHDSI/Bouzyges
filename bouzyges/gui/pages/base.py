"""The common shape of a step."""

from collections.abc import Callable

from PyQt6 import QtCore, QtWidgets

from bouzyges.parameters import PARAMS, RunParameters
from bouzyges.utils.logger import LOGGER

from ..widgets import heading, hint

FIELD_WIDTH = 680
ERROR_STYLE = "color: #c0392b;"

# What is wrong, and the field to say it under, if any
Problem = tuple[QtWidgets.QWidget | None, str]


class StepPage(QtWidgets.QWidget):
    """\
One step of the configuration. It owns its widgets, shows the parts of PARAMS
they edit, and knows what is wrong with those.
"""

    title: str
    intro: str
    fill = False
    """The step takes the whole height, not only what its fields need"""
    resets: tuple[str, ...] = ()
    """The parts of PARAMS that "Reset this page" resets, as dotted names"""
    changed = QtCore.pyqtSignal()
    """A setting of this step was changed by the user"""

    def __init__(self) -> None:
        super().__init__()
        self.logger = LOGGER.getChild("GUI").getChild(type(self).__name__)
        self._loading = False
        self._errors: dict[QtWidgets.QWidget, QtWidgets.QLabel] = {}

        body = QtWidgets.QWidget()
        if not self.fill:
            body.setMaximumWidth(FIELD_WIDTH)
        self.body = QtWidgets.QVBoxLayout(body)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(14)

        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(heading(self.title))
        self.intro_label = hint(self.intro)
        outer.addWidget(self.intro_label)
        outer.addSpacing(12)
        outer.addWidget(body, 1 if self.fill else 0)
        if not self.fill:
            outer.addStretch()
        if self.resets:
            self.default_button = QtWidgets.QPushButton("Reset this page")
            self.default_button.clicked.connect(self.restore_defaults)
            outer.addWidget(
                self.default_button, 0, QtCore.Qt.AlignmentFlag.AlignRight
            )

    ## Building
    def add_field(
        self,
        label: str,
        widget: QtWidgets.QWidget,
        explanation: str = "",
    ) -> QtWidgets.QWidget:
        """Add a labelled setting; the returned box can be hidden as one."""
        box = QtWidgets.QWidget()
        # Never shorter than its wrapped texts need: the page scrolls instead
        box.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        if label:
            title = QtWidgets.QLabel(label)
            title.setStyleSheet("font-weight: bold;")
            title.setBuddy(widget)
            layout.addWidget(title)
            box.label = title
        layout.addWidget(widget)
        error = QtWidgets.QLabel()
        error.setWordWrap(True)
        error.setStyleSheet(ERROR_STYLE)
        error.hide()
        layout.addWidget(error)
        self._errors[box] = error
        if explanation:
            layout.addWidget(hint(explanation))
        self.body.addWidget(box)
        return box

    def on(self, signal, handler: Callable) -> None:
        """Call `handler` when the user, not `load`, changes a widget."""

        def forward(*args) -> None:
            if not self._loading:
                handler(*args)
                self.changed.emit()

        signal.connect(forward)

    def restore_defaults(self) -> None:
        defaults = RunParameters()
        for path in self.resets:
            *sections, name = path.split(".")
            target, source = PARAMS, defaults
            for section in sections:
                target = getattr(target, section)
                source = getattr(source, section)
            setattr(target, name, getattr(source, name))
        self.load()
        self.changed.emit()

    ## Protocol
    def load(self) -> None:
        """Show PARAMS without writing them."""
        self._loading = True
        try:
            self._load()
        finally:
            self._loading = False

    def _load(self) -> None:
        raise NotImplementedError

    def check(self) -> list[Problem]:
        """Why a run can not start with the settings of this step."""
        return []

    def run_failures(self) -> list[Problem]:
        """\
What a run found wrong with these settings and no check here looks for. It
marks the step, and does not keep a run from being started.
"""
        return []

    def problems(self) -> list[str]:
        return [message for _, message in self.check()]

    def show_problems(self, problems: list[Problem]) -> None:
        """Say under each field what is wrong with it."""
        for box, label in self._errors.items():
            text = "\n".join(m for field, m in problems if field is box)
            label.setText(text)
            label.setVisible(bool(text))

    def summary(self) -> str:
        """The settings of this step in one line."""
        raise NotImplementedError

    def reset(self) -> None:
        """Forget what was learnt about settings that are now replaced."""
