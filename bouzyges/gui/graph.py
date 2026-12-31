"""\
Plain drawings of what a run found about a term: boxes in columns, joined by
lines from left to right.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges import history

GROUP_SIZE = 7
"""Rejected siblings of one reason are collapsed from this many on"""

# In the order of the legend: what is open, then what was accepted and rejected
DECIDERS = {"llm": "LLM", "s1": "System One"}
"""Names of the models that decide"""

REASONS = {
    "only_entry_domain": "the only starting concept",
    "attribute_match": "attributes match its definition",
    "attribute_mismatch": "attributes contradict its definition",
    "descendant_of_rejected": "descendant of a rejected concept",
    "redundant_ancestor": "a more specific ancestor covers it",
}

COLORS = {
    history.ASKING: "#ffe08a",
    history.CANDIDATE: "#ffffff",
    history.ACCEPTED_RULE: "#a9d4f5",
    history.ACCEPTED_S1: "#a6e3a1",
    history.ACCEPTED_LLM: "#a6e3a1",
    history.PRUNED: "#d4d4d4",
    history.REJECTED_S1: "#f5b5b5",
    history.REJECTED_LLM: "#f5b5b5",
}

BY_S1 = (history.ACCEPTED_S1, history.REJECTED_S1)
"""\
Filled with the color of the same answer of the LLM, and striped to tell who gave
it
"""

_NODE_WIDTH = 220
_COLUMN_GAP = 48
_ROW_GAP = 12
_PADDING = 8
_MARGIN = 16
"""Kept free around the boxes"""
_RADIUS = 8
"""Of the corners of boxes and of the turns of lines"""
_LINE_WIDTH = 5
"""Of the lines of the box under the pointer, in pixels at any zoom"""
_ZOOM_STEP = 1.25
"""One press of a zoom button"""


@dataclasses.dataclass
class Box:
    key: Hashable
    lines: tuple[str, ...]
    parents: list[Hashable] = dataclasses.field(default_factory=list)
    color: str = "#ffffff"
    tooltip: str = ""
    above: bool = False
    """\
Stacked over the first box it hangs from, further left, not in a column after it.
Its first line says what it is to that box, the name is on the second
"""
    striped: bool = False
    group: bool = False
    """Stands for many concepts, drawn with a dashed border"""
    unfolded: bool = False
    """One of the concepts of a group that was expanded"""
    paired: bool = False
    """Goes in the order of its parents, not of its name"""
    focus: bool = False
    """What the view is to show: asked about, or what was arrived at"""


def _why(node: history.Node) -> str:
    if node.reason is None:
        return node.state
    return REASONS.get(node.reason, node.reason)


def hierarchy_boxes(
    attempt: history.Attempt,
    view: history.RunHistory,
    expanded: set[Hashable],
    live: bool = False,
) -> tuple[list[Box], dict[Hashable, Hashable]]:
    """\
The boxes of the hierarchy of one attempt at a term, and for every box that expands or
collapses a group when clicked, the key of that group. In focus are the
concepts asked about; if there are none and the attempt is not `live`, the
anchors of its result, or else the most specific concepts accepted.
"""
    with_children = {p for node in attempt.nodes.values() for p in node.parents}
    groups: dict[tuple, list[history.Node]] = {}
    for node in attempt.nodes.values():
        if (
            node.state in history.REJECTED_CONCEPTS
            and node.sctid not in with_children
        ):
            parent = min(node.parents, default=None)
            key = ("group", parent, node.state, node.reason)
            groups.setdefault(key, []).append(node)

    collapsed: set[int] = set()
    toggles: dict[Hashable, Hashable] = {}
    boxes = []
    for key, nodes in groups.items():
        if len(nodes) < GROUP_SIZE:
            continue
        if key in expanded:
            toggles |= {node.sctid: key for node in nodes}
            continue
        collapsed |= {node.sctid for node in nodes}
        toggles[key] = key
        boxes.append(
            Box(
                key,
                (f"{len(nodes)} rejected",)
                + ((_why(nodes[0]),) if nodes[0].reason else ()),
                [] if key[1] is None else [key[1]],
                COLORS[nodes[0].state],
                "Click to show them",
                striped=nodes[0].state in BY_S1,
                group=True,
            )
        )

    focus = _focus(attempt, live)
    for node in attempt.nodes.values():
        if node.sctid in collapsed:
            continue
        name = view.name(node.sctid)
        tooltip = f"{name}\n{node.sctid}\n{node.state}"
        if node.reason:
            tooltip += f": {_why(node)}"
        if node.sctid in toggles:
            tooltip += "\nClick to collapse the group"
        boxes.append(
            Box(
                node.sctid,
                (name,),
                sorted(node.parents),
                COLORS[node.state],
                tooltip,
                striped=node.state in BY_S1,
                unfolded=node.sctid in toggles,
                focus=node.sctid in focus,
            )
        )
    return boxes, toggles


def _focus(attempt: history.Attempt, live: bool) -> set[int]:
    nodes = attempt.nodes
    asked = {s for s, n in nodes.items() if n.state == history.ASKING}
    if asked or live:
        return asked
    if anchors := {a.sctid for a in attempt.anchors} & nodes.keys():
        return anchors
    accepted = {s for s, n in nodes.items() if n.state in history.ACCEPTED}
    return accepted - {p for s in accepted for p in nodes[s].parents}


def attribute_boxes(
    term: str, attempt: history.Attempt, view: history.RunHistory
) -> list[Box]:
    """The term, its anchors, and its attributes with their values."""
    anchors = [a.sctid for a in attempt.anchors] or sorted(
        node.sctid
        for node in attempt.nodes.values()
        if node.state in history.ACCEPTED
    )
    root = "term"
    boxes = [Box(root, (term,), color=COLORS[history.ASKING])]
    for sctid in sorted(anchors, key=lambda a: view.name(a).casefold()):
        node = attempt.nodes.get(sctid)
        by_s1 = node is not None and node.state == history.ACCEPTED_S1
        boxes.append(
            Box(
                ("is a", sctid),
                ("is a", view.name(sctid)),
                [root],
                COLORS[history.ACCEPTED_S1 if by_s1 else history.ACCEPTED_LLM],
                str(sctid),
                above=True,
                striped=by_s1,
            )
        )
    # Who decided is only worth saying if it was not always the LLM
    cascade = any(
        "s1" in (a.by, a.value_by) for a in attempt.attributes.values()
    ) or any(
        node.state in (history.ACCEPTED_S1, history.REJECTED_S1)
        for node in attempt.nodes.values()
    )

    def lines(name: str, by: str | None) -> tuple[str, ...]:
        if cascade and by:
            return (name, f"by {DECIDERS[by]}")
        return (name,)

    for attribute in attempt.attributes.values():
        key = ("attribute", attribute.sctid)
        asked = attribute.sctid in attempt.concepts.asking_attributes
        boxes.append(
            Box(
                key,
                lines(view.name(attribute.sctid), attribute.by),
                [root],
                COLORS[history.CANDIDATE],
                str(attribute.sctid),
                focus=asked,
            )
        )
        value = attribute.value
        boxes.append(
            Box(
                ("value", attribute.sctid),
                lines(
                    "not chosen yet" if value is None else view.name(value),
                    attribute.value_by,
                ),
                [key],
                COLORS[history.ACCEPTED_RULE],
                "" if value is None else str(value),
                paired=True,
                focus=asked,
            )
        )
    return boxes


def _border(color: str) -> QtGui.QColor:
    return QtGui.QColor(color).darker(150)


def _stripes(color: str) -> QtGui.QBrush:
    """A tile of soft diagonal stripes over the color."""
    tile = QtGui.QPixmap(12, 12)
    tile.fill(QtGui.QColor(color))
    painter = QtGui.QPainter(tile)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor(color).darker(118), 3.5))
    # The neighbouring stripes too, for the tiles to join
    for x in (-12, 0, 12):
        painter.drawLine(x, 12, x + 12, 0)
    painter.end()
    return QtGui.QBrush(tile)


def _related(
    key: Hashable, links: dict[Hashable, list[Hashable]]
) -> set[Hashable]:
    """The key and all that can be reached from it over the links."""
    found, left = {key}, [key]
    while left:
        for other in links.get(left.pop(), []):
            if other not in found:
                found.add(other)
                left.append(other)
    return found


class _Card(QtWidgets.QGraphicsPathItem):
    """A rounded box whose border thickens under the pointer."""

    hovered: Callable[[bool], None] | None = None
    """Told when the pointer comes and goes"""

    def __init__(
        self,
        place: QtCore.QRectF,
        color: str,
        striped: bool = False,
        dashed: bool = False,
    ) -> None:
        path = QtGui.QPainterPath()
        path.addRoundedRect(place, _RADIUS, _RADIUS)
        super().__init__(path)
        self.setBrush(_stripes(color) if striped else QtGui.QColor(color))
        pen = QtGui.QPen(_border(color), 1.2)
        if dashed:
            pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        self.setPen(pen)
        self.setAcceptHoverEvents(True)

    def hoverEnterEvent(
        self, event: QtWidgets.QGraphicsSceneHoverEvent
    ) -> None:
        self._set_border_width(2.8)
        if self.hovered:
            self.hovered(True)

    def hoverLeaveEvent(
        self, event: QtWidgets.QGraphicsSceneHoverEvent
    ) -> None:
        self._set_border_width(1.2)
        if self.hovered:
            self.hovered(False)

    def _set_border_width(self, width: float) -> None:
        pen = self.pen()
        pen.setWidthF(width)
        self.setPen(pen)


def _edge(
    start: QtCore.QRectF, end: QtCore.QRectF, above: bool
) -> QtGui.QPainterPath:
    """The line from a parent box to a child box."""
    path = QtGui.QPainterPath()
    if above:
        # Up a trunk that the boxes stacked above share, with a round turn
        trunk = start.right() - _COLUMN_GAP / 4
        y = end.center().y()
        path.moveTo(trunk, start.top())
        path.lineTo(trunk, y + _RADIUS)
        path.quadTo(trunk, y, trunk - _RADIUS, y)
        path.lineTo(end.right(), y)
        return path
    # Curves across the gap before the child, straight until then
    turn = end.left() - _COLUMN_GAP
    middle = end.left() - _COLUMN_GAP / 2
    path.moveTo(start.right(), start.center().y())
    path.lineTo(turn, start.center().y())
    path.cubicTo(
        middle,
        start.center().y(),
        middle,
        end.center().y(),
        end.left(),
        end.center().y(),
    )
    return path


def _columns(boxes: list[Box]) -> list[list[Box]]:
    """\
Boxes by their longest distance from a root. In a column the groups come first,
then what was expanded out of them, and within each they go by name, so that a
box does not move about while a run is followed.
"""
    by_key = {box.key: box for box in boxes}
    depths: dict[Hashable, int] = {}

    def depth(box: Box) -> int:
        if box.key not in depths:
            depths[box.key] = 0  # Guards against a cycle
            depths[box.key] = max(
                (depth(by_key[p]) + 1 for p in box.parents if p in by_key),
                default=0,
            )
        return depths[box.key]

    columns: list[list[Box]] = [
        [] for _ in range(max(map(depth, boxes), default=-1) + 1)
    ]
    for box in boxes:
        columns[depth(box)].append(box)
    rows: dict[Hashable, int] = {}
    for column in columns:
        column.sort(
            key=lambda box: (
                not box.group,
                not box.unfolded,
                min((rows[p] for p in box.parents if p in rows), default=0)
                if box.paired
                else 0,
                # A group by what it is of: its count changes as the run goes
                str(box.key) if box.group else box.lines[0].casefold(),
            )
        )
        rows |= {box.key: row for row, box in enumerate(column)}
    return columns


def _swatch(color: str, side: int, striped: bool) -> QtGui.QPixmap:
    """A small box, filled as the boxes of the graph are."""
    pixmap = QtGui.QPixmap(side, side)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setBrush(_stripes(color) if striped else QtGui.QColor(color))
    painter.setPen(QtGui.QPen(_border(color), 1))
    area = QtCore.QRectF(0.5, 0.5, side - 1, side - 1)
    painter.drawRoundedRect(area, 3, 3)
    painter.end()
    return pixmap


class Legend(QtWidgets.QFrame):
    """What the colors of the boxes mean."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(_PADDING, _PADDING, _PADDING, _PADDING)
        layout.setVerticalSpacing(2)
        side = self.fontMetrics().ascent() + 2
        self._entries: dict[tuple[str, bool], tuple[QtWidgets.QLabel, ...]] = {}
        """The swatch and name of each state, by how its boxes are filled"""
        for row, (state, color) in enumerate(COLORS.items()):
            swatch = QtWidgets.QLabel()
            swatch.setPixmap(_swatch(color, side, state in BY_S1))
            name = QtWidgets.QLabel(state)
            layout.addWidget(swatch, row, 0)
            layout.addWidget(name, row, 1)
            self._entries[color, state in BY_S1] = swatch, name
        self.adjustSize()

    def show_open_states(self, shown: bool) -> None:
        """List, or not, what only a run under way has."""
        for state in (history.ASKING, history.CANDIDATE):
            for label in self._entries[COLORS[state], False]:
                label.setVisible(shown)
        self.adjustSize()

    def gray_out_all_but(self, boxes: list[Box]) -> None:
        """Gray out the states that none of the boxes is in."""
        drawn = {(box.color, box.striped) for box in boxes}
        for key, labels in self._entries.items():
            for label in labels:
                label.setEnabled(key in drawn)


class ZoomButtons(QtWidgets.QWidget):
    """\
Buttons to zoom a graph in and out and back to the normal size, and for one with
groups to collapse those that were expanded.
"""

    collapse: QtWidgets.QToolButton | None = None

    def __init__(self, view: GraphView, groups: bool = False) -> None:
        super().__init__(view)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        theme = QtGui.QIcon.ThemeIcon
        actions = [
            (theme.ZoomIn, "+", "Zoom in", lambda: view.zoom_step(_ZOOM_STEP)),
            (
                theme.ZoomOut,
                "-",
                "Zoom out",
                lambda: view.zoom_step(1 / _ZOOM_STEP),
            ),
            (theme.ViewRefresh, "R", "Reset zoom", view.reset_view),
        ]
        if groups:
            actions.append(
                (
                    theme.ViewRestore,
                    "C",
                    "Collapse groups",
                    view.collapse_requested.emit,
                )
            )
        for icon, text, name, action in actions:
            button = QtWidgets.QToolButton()
            # The icons of the OS, or a letter where it has none
            if QtGui.QIcon.hasThemeIcon(icon):
                button.setIcon(QtGui.QIcon.fromTheme(icon))
            else:
                button.setText(text)
            button.setToolTip(name)
            button.setAccessibleName(name)
            button.setFixedSize(28, 28)
            button.clicked.connect(action)
            layout.addWidget(button)
            if name == "Collapse groups":
                self.collapse = button
                button.hide()  # Nothing is expanded yet
        self.adjustSize()


class GraphView(QtWidgets.QGraphicsView):
    """\
Scrolls over the boxes; dragging moves them, the wheel zooms, and a double
click beside them shows them all.
"""

    clicked = QtCore.pyqtSignal(object)
    collapse_requested = QtCore.pyqtSignal()
    legend: Legend | None = None
    _box_height = 0
    """Of the highest box drawn"""
    _root_y = 0.0
    """The middle of the first box of the first column"""
    _at_start = True
    """\
Nobody has moved the view: it stays with the boxes in focus, or else the first box
"""
    _hovered: Hashable | None = None
    """The box under the pointer"""

    def __init__(self, legend: bool = False) -> None:
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop
        )
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(
            QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.boxes: dict[Hashable, Box] = {}
        self._places: dict[Hashable, QtCore.QRectF] = {}
        self._followed: set[Hashable] = set()
        """Keys of the boxes that were last in focus"""
        # Each line with the keys of the parent and the child that it joins
        self._edges: list[
            tuple[Hashable, Hashable, QtWidgets.QGraphicsPathItem]
        ] = []
        self._items: dict[QtWidgets.QGraphicsItem, Hashable] = {}
        # The graph with a legend is the one with groups of concepts
        self.buttons = ZoomButtons(self, groups=legend)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.actionTriggered.connect(self._moved)
        if legend:
            # Not of the viewport, whose children scroll with the boxes
            self.legend = Legend(self)

    def _place_legend(self) -> None:
        if self.legend:
            corner = self.viewport().geometry().bottomRight()
            self.legend.move(
                corner.x() - self.legend.width() - _PADDING,
                corner.y() - self.legend.height() - _PADDING,
            )

    def show_open_states(self, shown: bool) -> None:
        if self.legend:
            self.legend.show_open_states(shown)
            self._place_legend()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_area()  # The room for the legend goes by the height
        if self._at_start:
            self._scroll_to_start()
        corner = self.viewport().geometry().topLeft()
        self.buttons.move(corner.x() + _PADDING, corner.y() + _PADDING)
        self._place_legend()

    def zoom(self, factor: float) -> None:
        """Scale the drawing by a factor, up to where one box fills the view."""
        self._moved()
        now = self.transform().m11()
        # A smaller window lowers the limit: do not jump back to it
        new = min(now * factor, max(now, self._largest_scale()))
        self.scale(new / now, new / now)
        self._update_area()

    def zoom_step(self, factor: float) -> None:
        """Zoom about the middle of the view, not where the pointer last was."""
        anchor = self.transformationAnchor()
        self.setTransformationAnchor(
            QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter
        )
        self.zoom(factor)
        self.setTransformationAnchor(anchor)

    def _room_for_buttons(self) -> int:
        return self.buttons.height() + _PADDING

    def _moved(self) -> None:
        self._at_start = False

    def _scroll_to_start(self) -> None:
        """\
To the left, and down as far as it takes to see the first box; with boxes in
focus, as far as it takes to see them.
"""
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.setValue(bar.minimum())
        if self._followed:
            self._scroll_to_followed()
            return
        below = self.mapFromScene(0, self._root_y).y()
        below -= self.viewport().height() // 2
        if below > 0:
            bar.setValue(bar.minimum() + below)

    def _scroll_to_followed(self) -> None:
        """\
Bring the boxes in focus into a view that is scrolled all the way back. What
leads to them is on their left, so they go to the right, with room for what
hangs from them, and clear of the legend.
"""
        rects = [
            self.mapFromScene(self._places[key]).boundingRect()
            for key in self._followed
        ]
        space = self.viewport().size()
        area = functools.reduce(QtCore.QRect.united, rects)
        if (
            area.width() > space.width() - 2 * _MARGIN
            or area.height() > space.height() - self._room_for_buttons()
        ):
            # Not all fit: the furthest along, and the highest of those
            area = max(rects, key=lambda r: (r.right(), -r.top()))

        peek = _COLUMN_GAP + _NODE_WIDTH + _MARGIN
        across = self.horizontalScrollBar()
        right = area.right() + peek - space.width()
        across.setValue(
            across.minimum() + max(0, min(right, area.left() - _MARGIN))
        )
        middle = space.height() // 2
        if self.legend:
            left = space.width() - self.legend.width() - _PADDING
            if area.right() - (across.value() - across.minimum()) > left:
                top = space.height() - self.legend.height() - _PADDING
                clear = top - _PADDING - area.height() // 2
                if clear >= self._room_for_buttons() + area.height() // 2:
                    middle = min(middle, clear)
                else:  # No room over the legend: beside it
                    right = area.right() + _PADDING - left
                    across.setValue(
                        max(
                            across.value(),
                            across.minimum()
                            + min(right, area.left() - _MARGIN),
                        )
                    )
        down = self.verticalScrollBar()
        down.setValue(down.minimum() + max(0, area.center().y() - middle))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self._moved()
        super().mousePressEvent(event)

    def _largest_scale(self) -> float:
        """The scale at which one box, with a margin, fills the view."""
        space = self.viewport().size()
        # The border reaches past the box: 2 more, or a scroll bar shows up
        around = 2 * _MARGIN + 2
        return min(
            space.width() / (_NODE_WIDTH + around),
            (space.height() - self._room_for_buttons())
            / (self._box_height + around),
        )

    def fit(self) -> None:
        """Show all the boxes at once."""
        self._moved()
        area = self._drawn_area()
        space = self.viewport().size()
        width = space.width()
        height = space.height() - self._room_for_buttons()
        if self.legend:
            height -= self.legend.height() + _PADDING
        if area.isEmpty() or height <= 0:
            return
        scale = min(width / area.width(), height / area.height())
        scale = min(scale, self._largest_scale())
        self.setTransform(QtGui.QTransform.fromScale(scale, scale))
        self._update_area()
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.setValue(bar.minimum())

    def reset_view(self) -> None:
        """Back to the normal size, and to the focus or the first boxes."""
        self.resetTransform()
        self._at_start = True
        self._update_area()
        self._scroll_to_start()

    def start_anew(self) -> None:
        """Forget what was followed, for the drawing of something else."""
        self._followed = set()
        self.boxes = {}
        self.reset_view()

    def _drawn_area(self) -> QtCore.QRectF:
        area = self.scene().itemsBoundingRect()
        if area.isEmpty():
            return area
        # From the origin, where scrolled all the way back is
        return QtCore.QRectF(
            0, 0, area.right() + _MARGIN, area.bottom() + _MARGIN
        )

    def _update_area(self) -> None:
        area = self._drawn_area()
        # Room over the first boxes for the buttons, at any zoom
        area.adjust(0, -self._room_for_buttons() / self.transform().m11(), 0, 0)
        if self.legend:
            # Room to scroll the last boxes out from under the legend, which
            # keeps its size at any zoom
            below = (self.legend.height() + _PADDING) / self.transform().m11()
            area.adjust(0, 0, 0, below)
            # And, in a view too low for a box over it, to beside it
            if (
                self.viewport().height() - self._room_for_buttons()
                < self.legend.height()
                + (self._box_height + _MARGIN) * self.transform().m11()
            ):
                beside = self.legend.width() + _PADDING
                area.adjust(0, 0, beside / self.transform().m11(), 0)
        self.scene().setSceneRect(area)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        # 120 is one notch of a wheel; touchpads send smaller steps
        self.zoom(1.0015 ** event.angleDelta().y())
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.itemAt(event.position().toPoint()) is None:
            self.fit()
        else:
            super().mouseDoubleClickEvent(event)

    def _labels(self, box: Box) -> list[QtWidgets.QGraphicsTextItem]:
        """The texts of a box, wrapped to its width, yet to be placed."""
        bold = QtGui.QFont(self.font())
        bold.setBold(True)
        name = 1 if box.above else 0
        labels = []
        for number, text in enumerate(box.lines):
            label = QtWidgets.QGraphicsTextItem()
            label.document().setDocumentMargin(0)
            label.setFont(bold if number == name else self.font())
            # The boxes are light in any theme, so their text is dark
            label.setDefaultTextColor(
                QtGui.QColor("#1e1e1e" if number == name else "#555555")
            )
            label.setPlainText(text)
            label.setTextWidth(_NODE_WIDTH - 2 * _PADDING)
            labels.append(label)
        return labels

    def _hover(self, key: Hashable, inside: bool) -> None:
        self._hovered = key if inside else None
        self._highlight()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        # A box drawn anew under the pointer may never be told that it left
        self._hovered = None
        self._highlight()
        super().leaveEvent(event)

    def _highlight(self) -> None:
        """Make the lines to all over and under the hovered box stand out."""
        above: set[Hashable] = set()
        below: set[Hashable] = set()
        if self._hovered in self.boxes:
            parents = {key: box.parents for key, box in self.boxes.items()}
            children: dict[Hashable, list[Hashable]] = {}
            for key, over in parents.items():
                for parent in over:
                    children.setdefault(parent, []).append(key)
            above = _related(self._hovered, parents)
            below = _related(self._hovered, children)
        # Black on a light ground, white on a dark one
        base = self.palette().color(QtGui.QPalette.ColorRole.Base)
        strong = QtGui.QPen(
            QtGui.QColor("#000000" if base.lightness() > 127 else "#ffffff"),
            _LINE_WIDTH,
        )
        strong.setCosmetic(True)
        plain = self._line_pen()
        for parent, child, edge in self._edges:
            on = child in above or parent in below
            edge.setPen(strong if on else plain)
            edge.setZValue(0.5 if on else 0)

    def _line_pen(self) -> QtGui.QPen:
        """The pen of a line that is not highlighted."""
        # Opaque, so that lines which share their way do not darken
        text = self.palette().color(QtGui.QPalette.ColorRole.Text)
        base = self.palette().color(QtGui.QPalette.ColorRole.Base)
        muted = QtGui.QColor.fromRgbF(
            *(
                0.4 * a + 0.6 * b
                for a, b in zip(text.getRgbF()[:3], base.getRgbF()[:3])
            )
        )
        return QtGui.QPen(muted, 1.4)

    def set_collapsible(self, collapsible: bool) -> None:
        """Offer to collapse the groups, while some are expanded."""
        if button := self.buttons.collapse:
            button.setVisible(collapsible)
            self.buttons.adjustSize()

    def show_boxes(self, boxes: list[Box], live: bool = False) -> None:
        """\
Draw these boxes. While what they show is `live`, one question may be answered
and the next not yet asked: the view then stays with the last focus.
"""
        if self.legend:
            self.legend.gray_out_all_but(boxes)
        bars = (self.horizontalScrollBar(), self.verticalScrollBar())
        position = [bar.value() - bar.minimum() for bar in bars]
        scene = self.scene()
        scene.clear()
        self.boxes = {box.key: box for box in boxes}
        focus = {box.key for box in boxes if box.focus}
        if focus or not live:
            self._followed = focus
        else:
            self._followed &= self.boxes.keys()
        self._items = {}
        self._edges = []

        labels = {box.key: self._labels(box) for box in boxes}
        heights = {
            key: sum(label.boundingRect().height() for label in texts)
            + 2 * _PADDING
            for key, texts in labels.items()
        }
        self._box_height = max(heights.values(), default=0)
        places: dict[Hashable, QtCore.QRectF] = {}
        above = [box for box in boxes if box.above]
        beside = [box for box in boxes if not box.above]
        indent = _COLUMN_GAP if above else 0
        top = 0.0
        for box in above:
            places[box.key] = QtCore.QRectF(
                0, top, _NODE_WIDTH, heights[box.key]
            )
            top += heights[box.key] + _ROW_GAP
        # The columns start under what is stacked above them, and to its right.
        # Each is stacked on its own, every box as high as its text, and
        # centred against the highest
        columns = _columns(beside)
        spans = [
            sum(heights[box.key] + _ROW_GAP for box in column) - _ROW_GAP
            for column in columns
        ]
        for x, (column, span) in enumerate(zip(columns, spans)):
            y = top + (max(spans) - span) / 2
            for box in column:
                places[box.key] = QtCore.QRectF(
                    indent + x * (_NODE_WIDTH + _COLUMN_GAP),
                    y,
                    _NODE_WIDTH,
                    heights[box.key],
                )
                y += heights[box.key] + _ROW_GAP
        for place in places.values():
            place.translate(_MARGIN, _MARGIN)
        self._places = places

        line = self._line_pen()
        for box in boxes:
            for parent in box.parents:
                if start := places.get(parent):
                    path = _edge(start, places[box.key], box.above)
                    edge = scene.addPath(path, line)
                    self._edges.append((parent, box.key, edge))
        for box in boxes:
            place = places[box.key]
            item = _Card(place, box.color, box.striped, box.group)
            item.setZValue(1)  # Over every line
            item.hovered = functools.partial(self._hover, box.key)
            scene.addItem(item)
            item.setToolTip(box.tooltip)
            self._items[item] = box.key
            top = place.center().y() - (heights[box.key] / 2 - _PADDING)
            for label in labels[box.key]:
                label.setParentItem(item)
                label.setPos(place.left() + _PADDING, top)
                top += label.boundingRect().height()
        self._highlight()
        self._update_area()
        # Boxes stacked over the first one are read from the top
        self._root_y = (
            places[columns[0][0].key].center().y()
            if columns and not above
            else 0.0
        )
        if self._at_start:
            self._scroll_to_start()
            return
        for bar, value in zip(bars, position):
            bar.setValue(bar.minimum() + value)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        item = self.itemAt(event.position().toPoint())
        while item is not None and item not in self._items:
            item = item.parentItem()
        if item is not None:
            self.clicked.emit(self._items[item])
