"""
chart/tool_palette.py

Draggable floating palette of drawing tool buttons and their icon renderer.
"""

from collections.abc import Callable

from PyQt6.QtCore import QEvent, QObject, QPoint, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from simplechart.api import ToolIconSpec


class DrawingToolPalette(QWidget):
    """Floating palette of checkable drawing-tool buttons owned by ChartLegend."""

    def __init__(
        self,
        tools: list[tuple[str, str, ToolIconSpec | None]],
        on_drawing_tool: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tools")
        self.setObjectName("drawingToolPalette")
        self._drag_offset: QPoint | None = None
        self._tool_buttons: dict[str, QToolButton] = {}
        self.hide()

        frame = QFrame(self)
        frame.setObjectName("drawingToolPaletteFrame")
        frame.installEventFilter(self)

        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(0, 0, 0, 6)
        frame_layout.setSpacing(5)

        title_bar = QFrame(frame)
        title_bar.setObjectName("drawingToolPaletteTitleBar")
        title_bar.setCursor(Qt.CursorShape.SizeAllCursor)
        title_bar.installEventFilter(self)

        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(6, 3, 5, 3)
        title_layout.setSpacing(4)

        title = QLabel("Tools", title_bar)
        title.setObjectName("drawingToolPaletteTitle")
        title.setCursor(Qt.CursorShape.SizeAllCursor)
        title.installEventFilter(self)
        title_layout.addWidget(title)
        title_layout.addStretch(1)

        close_button = QToolButton(title_bar)
        close_button.setObjectName("drawingToolPaletteClose")
        close_button.setText("x")
        close_button.setToolTip("Close")
        close_button.setFixedSize(18, 18)
        close_button.clicked.connect(self.hide)
        title_layout.addWidget(close_button)
        frame_layout.addWidget(title_bar)

        tool_row = QFrame(frame)
        tool_row.setObjectName("drawingToolPaletteToolRow")

        tool_layout = QHBoxLayout(tool_row)
        tool_layout.setContentsMargins(6, 0, 6, 0)
        tool_layout.setSpacing(4)

        for tool_name, tool_label, icon_spec in tools:
            button = QToolButton(tool_row)
            button.setObjectName(f"drawingToolButton_{tool_name}")
            button.setIcon(_tool_icon(icon_spec, button))
            button.setIconSize(QSize(20, 20))
            button.setToolTip(tool_label)
            button.setFixedSize(28, 28)
            button.setCheckable(True)
            button.clicked.connect(
                lambda _checked=False, name=tool_name: on_drawing_tool(name)
            )
            self._tool_buttons[tool_name] = button
            tool_layout.addWidget(button)
        frame_layout.addWidget(tool_row)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(frame)

    def set_active_tool(self, tool_name: str | None) -> None:
        for name, button in self._tool_buttons.items():
            button.setChecked(name == tool_name)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        if isinstance(event, QMouseEvent):
            if event.type() == QEvent.Type.MouseButtonPress:
                self._begin_drag(event)
                return True
            if event.type() == QEvent.Type.MouseMove:
                self._continue_drag(event)
                return True
            if event.type() == QEvent.Type.MouseButtonRelease:
                self._end_drag(event)
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event: object) -> None:
        if isinstance(event, QMouseEvent):
            self._begin_drag(event)

    def mouseMoveEvent(self, event: object) -> None:
        if isinstance(event, QMouseEvent):
            self._continue_drag(event)

    def mouseReleaseEvent(self, event: object) -> None:
        if isinstance(event, QMouseEvent):
            self._end_drag(event)

    def _begin_drag(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = (
                event.globalPosition().toPoint()
                - self.mapToGlobal(QPoint(0, 0))
            )
            event.accept()

    def _continue_drag(self, event: QMouseEvent) -> None:
        if self._drag_offset is None:
            return
        if event.buttons() & Qt.MouseButton.LeftButton:
            position = event.globalPosition().toPoint() - self._drag_offset
            parent = self.parentWidget()
            if parent is not None:
                position = parent.mapFromGlobal(position)
            self.move(position)
            event.accept()

    def _end_drag(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            event.accept()


def _tool_icon(spec: ToolIconSpec | None, widget: QWidget) -> QIcon:
    if spec is None:
        style = widget.style()
        assert style is not None
        return style.standardIcon(QStyle.StandardPixmap.SP_ArrowRight)

    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(spec.color), spec.line_width))
    for line in spec.lines:
        painter.drawLine(line.x1, line.y1, line.x2, line.y2)
    painter.end()
    return QIcon(pixmap)
