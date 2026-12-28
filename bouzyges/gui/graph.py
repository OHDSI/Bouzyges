"""\
Plain drawings of what a run found about a term: boxes in columns, joined by
lines from left to right.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Hashable

from PyQt6 import QtCore, QtGui, QtWidgets

from bouzyges import run_view

GROUP_SIZE = 7
"""Rejected siblings of one reason are collapsed from this many on"""

COLORS = {
    run_view.CANDIDATE: "#ffffff",
    run_view.ASKING: "#ffe08a",
    run_view.ACCEPTED_LLM: "#a6e3a1",
    run_view.ACCEPTED_RULE: "#a9d4f5",
    run_view.REJECTED_LLM: "#f5b5b5",
    run_view.ACCEPTED_S1: "#bfe39a",
    run_view.REJECTED_S1: "#f5a9c0",
    run_view.PRUNED: "#d4d4d4",
}

_NODE_WIDTH = 200
_COLUMN_GAP = 24
_ROW_GAP = 8
_PADDING = 6
_MARGIN = 12
"""Kept free around the boxes"""


@dataclasses.dataclass
class Box:
    key: Hashable
    lines: tuple[str, ...]
    parents: list[Hashable] = dataclasses.field(default_factory=list)
    color: str = "#ffffff"
    tooltip: str = ""
    above: bool = False
    """Stacked over the first box it hangs from, not in a column after it"""


def _why(node: run_view.Node) -> str:
    if node.reason is None:
        return node.state
    return run_view.REASONS.get(node.reason, node.reason)


def hierarchy_boxes(
    term: run_view.Term, view: run_view.RunView, expanded: set[Hashable]
) -> tuple[list[Box], dict[Hashable, Hashable]]:
    """\
The boxes of the hierarchy of a term, and for every box that expands or
collapses a group when clicked, the key of that group.
"""
    with_children = {p for node in term.nodes.values() for p in node.parents}
    groups: dict[tuple, list[run_view.Node]] = {}
    for node in term.nodes.values():
        if node.state in run_view.REJECTED and node.sctid not in with_children:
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
            )
        )

    for node in term.nodes.values():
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
            )
        )
    return boxes, toggles


def attribute_boxes(term: run_view.Term, view: run_view.RunView) -> list[Box]:
    """The term, its anchors, and its attributes with their values."""
    anchors = term.anchors or sorted(
        node.sctid
        for node in term.nodes.values()
        if node.state in run_view.ACCEPTED
    )
    root = "term"
    boxes = [Box(root, (term.term,), color=COLORS[run_view.ASKING])]
    for sctid in anchors:
        node = term.nodes.get(sctid)
        by_s1 = node is not None and node.state == run_view.ACCEPTED_S1
        boxes.append(
            Box(
                ("is a", sctid),
                ("is a", view.name(sctid)),
                [root],
                COLORS[
                    run_view.ACCEPTED_S1 if by_s1 else run_view.ACCEPTED_LLM
                ],
                str(sctid),
                above=True,
            )
        )
    # Who decided is only worth saying if it was not always the LLM
    cascade = any(
        "s1" in (a.by, a.value_by) for a in term.attributes.values()
    ) or any(
        node.state in (run_view.ACCEPTED_S1, run_view.REJECTED_S1)
        for node in term.nodes.values()
    )

    def lines(name: str, by: str | None) -> tuple[str, ...]:
        if cascade and by:
            return (name, f"by {run_view.DECIDERS[by]}")
        return (name,)

    for attribute in term.attributes.values():
        key = ("attribute", attribute.sctid)
        boxes.append(
            Box(
                key,
                lines(view.name(attribute.sctid), attribute.by),
                [root],
                COLORS[run_view.CANDIDATE],
                str(attribute.sctid),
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
                COLORS[run_view.ACCEPTED_RULE],
                "" if value is None else str(value),
            )
        )
    return boxes


def _columns(boxes: list[Box]) -> list[list[Box]]:
    """Boxes by their longest distance from a root, parents' order kept."""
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
            key=lambda box: min(
                (rows[p] for p in box.parents if p in rows), default=0
            )
        )
        rows |= {box.key: row for row, box in enumerate(column)}
    return columns


class Legend(QtWidgets.QFrame):
    """What the colors of the boxes mean."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(_PADDING, _PADDING, _PADDING, _PADDING)
        layout.setVerticalSpacing(2)
        side = self.fontMetrics().ascent()
        for row, (state, color) in enumerate(COLORS.items()):
            swatch = QtWidgets.QLabel()
            swatch.setFixedSize(side, side)
            swatch.setStyleSheet(
                f"background: {color}; border: 1px solid #555555;"
            )
            layout.addWidget(swatch, row, 0)
            layout.addWidget(QtWidgets.QLabel(state), row, 1)
        self.adjustSize()


class GraphView(QtWidgets.QGraphicsView):
    """Scrolls over the boxes; dragging moves them."""

    clicked = QtCore.pyqtSignal(object)
    legend: Legend | None = None

    def __init__(self, legend: bool = False) -> None:
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop
        )
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.boxes: dict[Hashable, Box] = {}
        self._items: dict[QtWidgets.QGraphicsItem, Hashable] = {}
        if legend:
            # Not of the viewport, whose children scroll with the boxes
            self.legend = Legend(self)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.legend:
            corner = self.viewport().geometry().bottomRight()
            self.legend.move(
                corner.x() - self.legend.width() - _PADDING,
                corner.y() - self.legend.height() - _PADDING,
            )

    def show_boxes(self, boxes: list[Box]) -> None:
        bars = (self.horizontalScrollBar(), self.verticalScrollBar())
        position = [bar.value() for bar in bars]
        scene = self.scene()
        scene.clear()
        self.boxes = {box.key: box for box in boxes}
        self._items = {}

        metrics = QtGui.QFontMetrics(self.font())
        most = max((len(box.lines) for box in boxes), default=1)
        height = most * metrics.height() + 2 * _PADDING
        places: dict[Hashable, QtCore.QRectF] = {}
        above = [box for box in boxes if box.above]
        beside = [box for box in boxes if not box.above]
        # The columns start under what is stacked above them
        top_of_columns = len(above) * (height + _ROW_GAP)
        for row, box in enumerate(above):
            places[box.key] = QtCore.QRectF(
                _COLUMN_GAP, row * (height + _ROW_GAP), _NODE_WIDTH, height
            )
        for x, column in enumerate(_columns(beside)):
            for y, box in enumerate(column):
                places[box.key] = QtCore.QRectF(
                    x * (_NODE_WIDTH + _COLUMN_GAP),
                    top_of_columns + y * (height + _ROW_GAP),
                    _NODE_WIDTH,
                    height,
                )

        for place in places.values():
            place.translate(_MARGIN, _MARGIN)

        line = QtGui.QPen(self.palette().color(QtGui.QPalette.ColorRole.Text))
        for box in boxes:
            end = places[box.key]
            for parent in box.parents:
                if start := places.get(parent):
                    # Elbows: the lines of many children share their way
                    path = QtGui.QPainterPath()
                    if box.above:
                        trunk = start.left() + _COLUMN_GAP / 2
                        path.moveTo(trunk, start.top())
                        path.lineTo(trunk, end.center().y())
                    else:
                        trunk = end.left() - _COLUMN_GAP / 2
                        path.moveTo(start.right(), start.center().y())
                        path.lineTo(trunk, start.center().y())
                        path.lineTo(trunk, end.center().y())
                    path.lineTo(end.left(), end.center().y())
                    scene.addPath(path, line)

        # The boxes are light in any theme, so their text is dark
        ink = QtGui.QBrush(QtGui.QColor("#1e1e1e"))
        for box in boxes:
            place = places[box.key]
            item = scene.addRect(
                place,
                QtGui.QPen(QtGui.QColor("#555555")),
                QtGui.QBrush(QtGui.QColor(box.color)),
            )
            item.setToolTip(box.tooltip)
            self._items[item] = box.key
            top = place.top() + (height - len(box.lines) * metrics.height()) / 2
            for number, text in enumerate(box.lines):
                label = QtWidgets.QGraphicsSimpleTextItem(
                    metrics.elidedText(
                        text,
                        QtCore.Qt.TextElideMode.ElideRight,
                        _NODE_WIDTH - 2 * _PADDING,
                    ),
                    item,
                )
                label.setFont(self.font())
                label.setBrush(ink)
                label.setPos(
                    place.left() + _PADDING, top + number * metrics.height()
                )

        area = scene.itemsBoundingRect()
        # From the origin, where scrolled all the way back is
        area = QtCore.QRectF(
            0, 0, area.right() + _MARGIN, area.bottom() + _MARGIN
        )
        if self.legend:
            # Room to scroll the last boxes out from under the legend
            area.adjust(0, 0, 0, self.legend.height() + _PADDING)
        scene.setSceneRect(area)
        for bar, value in zip(bars, position):
            bar.setValue(value)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        item = self.itemAt(event.position().toPoint())
        while item is not None and item not in self._items:
            item = item.parentItem()
        if item is not None:
            self.clicked.emit(self._items[item])
