"""
chart/window.py

The chart widget — the native pyqtgraph plot area plus the legend strip.

This is a QWidget (not QMainWindow) containing everything visual that
is specific to the chart: candlesticks, volume, extension lines, and
the legend. The overall application window (symbol bar, timeframe
buttons, menu bar) is assembled in app/controller.py.

Layout:
    ┌─────────────────────────────────────┐
    │ Legend strip (extension labels)      │
    ├─────────────────────────────────────┤
    │                                      │
    │  Price panel (candles + extensions)  │
    │                                      │
    ├─────────────────────────────────────┤
    │  Volume panel                        │
    └─────────────────────────────────────┘
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QKeySequence, QResizeEvent, QShortcut
from PyQt6.QtWidgets import QFrame, QLabel, QProgressBar, QVBoxLayout, QWidget

from chart._crosshair import CrosshairCoordinator
from chart.interactions import ChartInteractions
from chart.legend import ChartLegend
from chart.panel import ChartPlotItem, ExtensionPanelSlot, Panel, PanelType
from chart.plot_manager import PlotManager
from chart.styles import ChartColors
from chart.viewport import (
    install_extension_panel_behavior,
    install_viewport_behavior,
    reset_viewports,
    sync_x_axis_labels,
)
from data.errors import UserFacingError
from data.history_policy import INITIAL_VISIBLE_BARS
from simplechart.api import ToolIconSpec

# Quiet time after the last x-range change before asking for older history.
_OLDER_HISTORY_SETTLE_MS = 150
_ACTIVITY_PROGRESS_SCALE = 1000
_ACTIVITY_BAR_WIDTH = 260
_ACTIVITY_BAR_HEIGHT = 8


class ChartActivityOverlay(QFrame):
    """Centred chart-area status card with a progress bar."""

    def __init__(
        self,
        parent: QWidget,
        *,
        colors: ChartColors = ChartColors(),
        reposition: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("chartActivityOverlay")
        self._reposition = reposition
        self._progress_fraction: float | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        self._label = QLabel(self)
        self._label.setObjectName("chartActivityLabel")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._label)

        self._progress = QProgressBar(self)
        self._progress.setObjectName("chartActivityProgress")
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(_ACTIVITY_BAR_HEIGHT)
        self._progress.setMinimumWidth(_ACTIVITY_BAR_WIDTH)
        self._progress.setRange(0, 0)
        layout.addWidget(self._progress)

        self.set_colors(colors)
        self.hide()

    def set_colors(self, colors: ChartColors) -> None:
        self.setStyleSheet(
            f"QFrame#chartActivityOverlay {{"
            f" background: {colors.overlay_background};"
            f" border: 1px solid {colors.overlay_border};"
            f" border-radius: 6px;"
            f"}}"
            f"QLabel#chartActivityLabel {{"
            f" color: {colors.foreground};"
            f" background: transparent;"
            f" font-size: 12px;"
            f"}}"
            f"QProgressBar#chartActivityProgress {{"
            f" background: {colors.overlay_track};"
            f" border: 1px solid {colors.overlay_border};"
            f" border-radius: 4px;"
            f"}}"
            f"QProgressBar#chartActivityProgress::chunk {{"
            f" background: {colors.overlay_accent};"
            f" border-radius: 3px;"
            f"}}"
        )

    def text(self) -> str:
        return self._label.text()

    def progress(self) -> float | None:
        return self._progress_fraction

    def show_activity(self, text: str) -> None:
        self._label.setText(text)
        self.adjustSize()
        if self._reposition is not None:
            self._reposition()
        self.show()
        self.raise_()

    def set_progress(self, fraction: float | None) -> None:
        if fraction is None:
            self._progress_fraction = None
            self._progress.setRange(0, 0)
            return
        clamped = max(0.0, min(1.0, float(fraction)))
        self._progress_fraction = clamped
        self._progress.setRange(0, _ACTIVITY_PROGRESS_SCALE)
        self._progress.setValue(round(clamped * _ACTIVITY_PROGRESS_SCALE))

    def hide_activity(self) -> None:
        self.hide()


class ExtensionPanelLimitError(UserFacingError, RuntimeError):
    """Every extension panel slot is taken; the user must remove one."""


class _ChartMaster(pg.GraphicsLayoutWidget):  # type: ignore[misc]
    """
    pg.GraphicsLayoutWidget hosting all vertically stacked ChartPlotItems.

    Exposes `.axs` (ordered list of PlotItems) for viewport, gesture, and
    crosshair coordination, plus ASCII symbol-entry forwarding when the user
    types a ticker directly on the chart.
    """

    symbol_entry: Callable[[str], bool] | None = None
    navigation: Callable[[Qt.Key], bool] | None = None

    def __init__(self) -> None:
        super().__init__()
        self.ci.layout.setContentsMargins(0, 0, 0, 0)
        self.ci.layout.setSpacing(0)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is not None:
            if (
                self.navigation is not None
                and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
                and self.navigation(Qt.Key(event.key()))
            ):
                event.accept()
                return
            if self.symbol_entry is not None:
                char = event.text()
                allowed = Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.KeypadModifier
                if (
                    not event.modifiers() & ~allowed
                    and len(char) == 1 and char.isascii()
                    and (char.isalnum() or char == "^")
                    and self.symbol_entry(char)
                ):
                    event.accept()
                    return
        super().keyPressEvent(event)

    @property
    def axs(self) -> list[pg.PlotItem]:
        return [ax for ax in self.ci.items if isinstance(ax, pg.PlotItem)]


class ChartWidget(QWidget):
    """
    Self-contained chart area widget.

    Public interface used by the controller:
        plot_manager   — draw/update/remove data and extensions
        legend         — add/remove/toggle extension labels
        interactions   — register click/drag/hover handlers
    """

    # Bars the view wants left of the oldest loaded bar (see
    # older_history_bars_wanted), after the view settles.
    older_history_wanted: pyqtSignal = pyqtSignal(int)
    go_to_date_requested: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        on_toggle:    Callable[[str], None],
        on_configure: Callable[[str], None],
        on_remove:    Callable[[str], None],
        on_add:       Callable[[], None],
        on_drawing_tool: Callable[[str], None],
        drawing_tools: list[tuple[str, str, ToolIconSpec | None]],
        parent: QWidget | None = None,
        colors: ChartColors = ChartColors(),
        *,
        install_window_shortcuts: bool = True,
    ) -> None:
        super().__init__(parent)
        self._colors = colors
        self._setup_plots()
        self._legend = ChartLegend(
            on_toggle=on_toggle,
            on_configure=on_configure,
            on_remove=on_remove,
            on_add=on_add,
            on_drawing_tool=on_drawing_tool,
            drawing_tools=drawing_tools,
            parent=self,
            legend_hidden_color=colors.legend_hidden,
        )
        self._build_layout()
        self._install_shortcuts(install_window_shortcuts=install_window_shortcuts)

    def _setup_plots(self) -> None:
        """
        Create the five vertically stacked native pyqtgraph panels:
          row 0 — price panel  (stretch 4)
          row 1 — volume panel (stretch 1)
          rows 2–4 — extension panel slots (stretch 0, hidden until assigned)
        """
        colors = self._colors
        self._master = _ChartMaster()
        self._master.setBackground(colors.background)

        price_ax = ChartPlotItem(
            self._master,
            PanelType.PRICE,
            init_steps=INITIAL_VISIBLE_BARS,
            colors=colors,
        )
        volume_ax = ChartPlotItem(
            self._master,
            PanelType.VOLUME,
            init_steps=INITIAL_VISIBLE_BARS,
            colors=colors,
        )
        extension_axes = [
            ChartPlotItem(
                self._master,
                PanelType.EXTENSION,
                init_steps=INITIAL_VISIBLE_BARS,
                colors=colors,
            )
            for _ in range(3)
        ]

        axes = [price_ax, volume_ax, *extension_axes]
        for ax in axes:
            self._master.addItem(ax, col=0)
            self._master.nextRow()

        self._master.ci.layout.setRowStretchFactor(0, 4)
        self._master.ci.layout.setRowStretchFactor(1, 1)
        for row in range(2, 5):
            self._master.ci.layout.setRowStretchFactor(row, 0)
            self._master.ci.layout.setRowMaximumHeight(row, 0.0)

        price_ax.showGrid(x=True, y=True, alpha=colors.grid_alpha)

        install_viewport_behavior(price_ax, volume_ax)
        self._crosshair_coordinator = CrosshairCoordinator(self._master)

        self._price_panel = Panel(price_ax, PanelType.PRICE, ratio=4)
        self._volume_panel = Panel(volume_ax, PanelType.VOLUME, ratio=1)
        self._extension_slots: list[ExtensionPanelSlot] = [
            ExtensionPanelSlot(Panel(ax, PanelType.EXTENSION, ratio=0))
            for ax in extension_axes
        ]
        self._cancel_cb: Callable[[], None] | None = None
        self._commit_cb: Callable[[], None] | None = None

        for slot in self._extension_slots:
            slot.panel.ax.hide()

        sync_x_axis_labels(self._all_axes())

    def _build_layout(self) -> None:
        """Assemble the legend strip above the pyqtgraph master widget."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._legend)
        layout.addWidget(self._master)
        self.setLayout(layout)
        self._master.navigation = self._handle_nav_key

        self._plot_manager = PlotManager(
            self._price_panel,
            self._volume_panel,
            self._extension_slots,
            self._colors,
        )
        self._interactions = ChartInteractions(self._price_panel.ax, self._master)
        self._price_viewbox: Any = self._price_panel.ax.vb
        self._older_history_timer = QTimer(self)
        self._older_history_timer.setSingleShot(True)
        self._older_history_timer.setInterval(_OLDER_HISTORY_SETTLE_MS)
        self._older_history_timer.timeout.connect(self._check_older_history)
        self._price_viewbox.sigXRangeChanged.connect(
            lambda *_args: self._older_history_timer.start()
        )
        self._activity_overlay = ChartActivityOverlay(
            self,
            colors=self._colors,
            reposition=self._position_activity_overlay,
        )

    def _install_shortcuts(self, *, install_window_shortcuts: bool = True) -> None:
        if install_window_shortcuts:
            reset_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
            reset_shortcut.activated.connect(self.reset_viewport)
            self._reset_shortcut = reset_shortcut

            go_to_date_shortcut = QShortcut(QKeySequence("Ctrl+G"), self)
            go_to_date_shortcut.activated.connect(self.go_to_date_requested.emit)
            self._go_to_date_shortcut = go_to_date_shortcut

            cancel_drag_shortcut = QShortcut(QKeySequence("Esc"), self)
            cancel_drag_shortcut.activated.connect(self.cancel_interaction)
            self._cancel_drag_shortcut = cancel_drag_shortcut

        self._commit_shortcuts = [
            QShortcut(QKeySequence(key), self) for key in ("Return", "Enter")
        ]
        for shortcut in self._commit_shortcuts:
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._commit_drawing)

    # ------------------------------------------------------------------
    # Public interface for the controller
    # ------------------------------------------------------------------

    @property
    def plot_manager(self) -> PlotManager:
        return self._plot_manager

    @property
    def legend(self) -> ChartLegend:
        return self._legend

    @property
    def interactions(self) -> ChartInteractions:
        return self._interactions

    @property
    def activity_overlay(self) -> ChartActivityOverlay:
        return self._activity_overlay

    def _position_activity_overlay(self) -> None:
        area = self._master.geometry()
        if area.width() <= 0 or area.height() <= 0:
            area = self.rect()
        size = self._activity_overlay.sizeHint()
        self._activity_overlay.resize(size)
        x = area.x() + max(0, (area.width() - size.width()) // 2)
        y = area.y() + max(0, (area.height() - size.height()) // 2)
        self._activity_overlay.move(x, y)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        if not self._activity_overlay.isHidden():
            self._position_activity_overlay()

    def set_colors(self, colors: ChartColors) -> None:
        self._colors = colors
        self._master.setBackground(colors.background)
        for panel in (
            self._price_panel,
            self._volume_panel,
            *(slot.panel for slot in self._extension_slots),
        ):
            panel.ax.set_colors(colors)
        self._price_panel.ax.showGrid(x=True, y=True, alpha=colors.grid_alpha)
        self._legend.set_hidden_color(colors.legend_hidden)
        self._plot_manager.set_colors(colors)
        self._activity_overlay.set_colors(colors)

    def set_active_drawing_tool(self, tool_name: str | None) -> None:
        self._legend.set_active_drawing_tool(tool_name)

    def older_history_bars_wanted(self) -> int:
        """
        How many bars of older history the price view wants: the gap from
        its left edge to the oldest loaded bar (x = 0) plus one view-width,
        once the left edge is within one view-width of that bar; else 0.
        """
        rect = self._price_viewbox.viewRect()
        left, width = float(rect.left()), float(rect.width())
        if width <= 0 or left >= width:
            return 0
        return math.ceil(max(0.0, -left) + width)

    def _check_older_history(self) -> None:
        bars_wanted = self.older_history_bars_wanted()
        if bars_wanted > 0:
            self.older_history_wanted.emit(bars_wanted)

    def reset_viewport(self) -> None:
        reset_viewports(self._price_panel.ax, self._volume_panel.ax)

    def _handle_nav_key(self, key: Qt.Key) -> bool:
        vb = self._price_viewbox
        if key == Qt.Key.Key_Left:
            vb.pan_x_fraction(-0.15)
            return True
        if key == Qt.Key.Key_Right:
            vb.pan_x_fraction(0.15)
            return True
        if key == Qt.Key.Key_Home:
            vb.jump_to_first_bar()
            return True
        if key == Qt.Key.Key_End:
            vb.jump_to_last_bar()
            return True
        return False

    def cancel_interaction(self) -> None:
        if self._interactions.cancel_drag():
            return
        if self._cancel_cb is not None:
            self._cancel_cb()

    def _cancel_drag(self) -> None:
        self.cancel_interaction()

    def _all_axes(self) -> list[object]:
        return [self._price_panel.ax, self._volume_panel.ax] + [
            s.panel.ax for s in self._extension_slots
        ]

    def ensure_extension_panel(self, name: str) -> Panel:
        """
        Return the Panel for the given render_target name, allocating a
        slot if needed.
        """
        for slot in self._extension_slots:
            if slot.name == name:
                return slot.panel

        for i, slot in enumerate(self._extension_slots):
            if slot.name is None:
                slot.name = name
                self._master.ci.layout.setRowMaximumHeight(i + 2, 10000.0)
                self._master.ci.layout.setRowStretchFactor(i + 2, 2)
                slot.panel.ax.show()
                if not slot.behavior_installed:
                    install_extension_panel_behavior(slot.panel.ax, self._price_panel.ax)
                    slot.behavior_installed = True
                sync_x_axis_labels(self._all_axes())
                return slot.panel

        raise ExtensionPanelLimitError(
            "All 3 extension panel slots are in use. "
            "Remove an existing panel extension before adding another."
        )

    def release_extension_panel(self, name: str) -> None:
        """Release the slot assigned to name, hiding the panel."""
        for i, slot in enumerate(self._extension_slots):
            if slot.name == name:
                slot.panel.ax.vb.setXLink(None)
                slot.behavior_installed = False
                slot.panel.ax.reset()
                slot.panel.ax.hide()
                self._master.ci.layout.setRowStretchFactor(i + 2, 0)
                self._master.ci.layout.setRowMaximumHeight(i + 2, 0.0)
                slot.name = None
                sync_x_axis_labels(self._all_axes())
                return

    def on_cancel(self, callback: Callable[[], None]) -> None:
        self._cancel_cb = callback

    def on_commit(self, callback: Callable[[], None]) -> None:
        self._commit_cb = callback

    def on_symbol_entry(self, callback: Callable[[str], bool]) -> None:
        self._master.symbol_entry = callback

    def _commit_drawing(self) -> None:
        if self._commit_cb is not None:
            self._commit_cb()

    def clear_all(self) -> None:
        """Clear all plot data, legend entries, and extension panel slots."""
        self._plot_manager.clear_all()
        self._legend.clear_all()
        for slot in self._extension_slots:
            if slot.name is not None:
                self.release_extension_panel(slot.name)
