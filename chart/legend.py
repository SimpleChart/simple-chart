"""
chart/legend.py

ChartExtension legend — horizontal strip of clickable extension labels
above the chart, plus the trigger button for the floating drawing-tool
palette (chart/tool_palette.py).
"""

from collections.abc import Callable
from typing import cast

from PyQt6.QtCore import QPoint, QPointF, QSize, Qt
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QIcon,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QToolButton,
    QWidget,
)

from chart.styles import LEGEND_FONT_SIZE, ChartColors
from chart.tool_palette import DrawingToolPalette
from simplechart.api import ToolIconSpec

__all__ = ["ChartLegend", "DrawingToolPalette", "ExtensionLabel"]


class ExtensionLabel(QLabel):
    """A single clickable label in the legend strip; muted when hidden."""

    def __init__(
        self,
        series_key: str,
        display_text: str,
        color: str,
        on_toggle: Callable[[str], None],
        on_configure: Callable[[str], None],
        on_remove: Callable[[str], None],
        hidden_color: str = ChartColors.legend_hidden,
    ) -> None:
        super().__init__(display_text)
        self._hidden_color = hidden_color
        self._series_key   = series_key
        self._color        = color
        self._on_toggle    = on_toggle
        self._on_configure = on_configure
        self._on_remove    = on_remove
        self._visible      = True
        self._apply_style()

    def set_color(self, color: str) -> None:
        self._color = color
        self._apply_style()

    def set_hidden_color(self, color: str) -> None:
        self._hidden_color = color
        self._apply_style()

    def set_extension_visible(self, visible: bool) -> None:
        self._visible = visible
        self._apply_style()

    def mousePressEvent(self, event: object) -> None:
        if not isinstance(event, QMouseEvent):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_toggle(self._series_key)
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu()

    def _show_context_menu(self) -> None:
        menu = QMenu(self)
        configure_action = menu.addAction("Configure...")
        remove_action    = menu.addAction("Remove")
        action = menu.exec(QCursor.pos())
        if action == configure_action:
            self._on_configure(self._series_key)
        elif action == remove_action:
            self._on_remove(self._series_key)

    def _apply_style(self) -> None:
        color = self._color if self._visible else self._hidden_color
        font = QFont()
        font.setPointSize(LEGEND_FONT_SIZE)
        self.setFont(font)
        self.setStyleSheet(f"color: {color}; padding: 0px 6px;")
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class ChartLegend(QWidget):
    """Horizontal strip of extension labels displayed above the chart."""

    def __init__(
        self,
        on_toggle:    Callable[[str], None],
        on_configure: Callable[[str], None],
        on_remove:    Callable[[str], None],
        on_add:       Callable[[], None],
        on_drawing_tool: Callable[[str], None],
        drawing_tools: list[tuple[str, str, ToolIconSpec | None]],
        parent: QWidget | None = None,
        legend_hidden_color: str = ChartColors.legend_hidden,
    ) -> None:
        super().__init__(parent)
        self._legend_hidden_color = legend_hidden_color
        self._on_toggle    = on_toggle
        self._on_configure = on_configure
        self._on_remove    = on_remove
        self._labels: dict[str, ExtensionLabel] = {}
        palette_parent = parent if parent is not None else self
        self._tool_palette = DrawingToolPalette(
            drawing_tools,
            on_drawing_tool,
            palette_parent,
        )
        self.destroyed.connect(self._tool_palette.deleteLater)
        self._tools_button: QToolButton | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.setLayout(layout)
        self.setFixedHeight(24)

        add_btn = QToolButton()
        add_btn.setIcon(_indicator_icon())
        add_btn.setIconSize(QSize(16, 16))
        add_btn.setFixedSize(20, 20)
        add_btn.setToolTip("Add indicator")
        add_btn.setObjectName("addIndicatorButton")
        add_btn.clicked.connect(on_add)
        layout.addWidget(add_btn)

        layout.addStretch(1)

        tools_btn = QToolButton(self)
        tools_btn.setText("Tools")
        tools_btn.setFixedHeight(20)
        tools_btn.setToolTip("Drawing tools")
        tools_btn.setEnabled(bool(drawing_tools))
        tools_btn.setObjectName("drawingToolsButton")
        tools_btn.clicked.connect(self._toggle_tool_palette)
        layout.addWidget(tools_btn)
        self._tools_button = tools_btn

    def add_extension(
        self,
        series_key: str,
        display_text: str,
        color: str,
    ) -> None:
        if series_key in self._labels:
            return
        label = ExtensionLabel(
            series_key,
            display_text,
            color,
            self._on_toggle,
            self._on_configure,
            self._on_remove,
            self._legend_hidden_color,
        )
        self._labels[series_key] = label
        layout = cast(QHBoxLayout, self.layout())
        assert layout is not None
        layout.insertWidget(max(1, layout.count() - 2), label)

    def remove_extension(self, series_key: str) -> None:
        if series_key not in self._labels:
            return
        label = self._labels.pop(series_key)
        self.layout().removeWidget(label)  # type: ignore[union-attr]
        label.deleteLater()

    def extension_text(self, series_key: str) -> str | None:
        label = self._labels.get(series_key)
        return label.text() if label is not None else None

    def set_extension_visible(self, series_key: str, visible: bool) -> None:
        if series_key in self._labels:
            self._labels[series_key].set_extension_visible(visible)

    def set_active_drawing_tool(self, tool_name: str | None) -> None:
        self._tool_palette.set_active_tool(tool_name)

    def clear_all(self) -> None:
        for series_key in list(self._labels.keys()):
            self.remove_extension(series_key)

    def update_color(self, series_key: str, color: str) -> None:
        if series_key in self._labels:
            self._labels[series_key].set_color(color)

    def set_hidden_color(self, color: str) -> None:
        self._legend_hidden_color = color
        for label in self._labels.values():
            label.set_hidden_color(color)

    def _toggle_tool_palette(self) -> None:
        if self._tool_palette.isVisible():
            self._tool_palette.hide()
            return
        if self._tools_button is not None:
            self._tool_palette.adjustSize()
        self._tool_palette.show()
        self._position_tool_palette()
        self._tool_palette.raise_()

    def _position_tool_palette(self) -> None:
        self._tool_palette.adjustSize()
        self._tool_palette.move(self._tool_palette_position())

    def _tool_palette_position(self) -> QPoint:
        if self._tools_button is None:
            global_position = self.mapToGlobal(QPoint(0, self.height()))
        else:
            x = self._tools_button.mapToGlobal(
                QPoint(-self._tool_palette.width() - 12, 0)
            ).x()
            legend_bottom = self.mapToGlobal(QPoint(0, self.height())).y()
            y = legend_bottom - (self._tool_palette.height() // 4)
            global_position = QPoint(x, y)
        parent = self._tool_palette.parentWidget()
        if parent is None:
            return global_position
        return parent.mapFromGlobal(global_position)


def _indicator_icon(size: int = 20) -> QIcon:
    """White zig-zag-with-arrowhead glyph for the Add-indicator button."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    white = QColor("#ffffff")
    pen = QPen(white, 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    tip = QPointF(0.88 * size, 0.20 * size)
    painter.drawPolyline(
        QPolygonF(
            [
                QPointF(0.12 * size, 0.72 * size),
                QPointF(0.36 * size, 0.46 * size),
                QPointF(0.52 * size, 0.62 * size),
                QPointF(0.72 * size, 0.39 * size),
            ]
        )
    )
    wing_back = QPointF(0.23 * size, -0.265 * size)
    wing_perp = QPointF(0.125 * size, 0.108 * size)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(white)
    painter.drawPolygon(
        QPolygonF(
            [
                tip,
                tip - wing_back + wing_perp,
                tip - wing_back - wing_perp,
            ]
        )
    )
    painter.end()
    return QIcon(pixmap)
