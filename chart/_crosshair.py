"""
chart/_crosshair.py

Native pyqtgraph crosshair overlay (vertical + horizontal hairlines and
reticle coordinate labels) synchronized across all chart panels.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QFont

from chart.axis_format import TimeAxisItem

_RIGHT_EDGE_FLIP_PX = 140.0
_BOTTOM_EDGE_FLIP_PX = 38.0
_LABEL_GAP = "   "


class PanelCrosshair:
    """Crosshair hairlines and reticle date/price labels attached to one PlotItem."""

    def __init__(
        self,
        plot_item: Any,
        color: str,
        *,
        text_color: str = "#333333",
        format_y: Callable[[float], str] = lambda y: f"{y:.2f}",
    ) -> None:
        self._plot_item = plot_item
        self._format_y = format_y
        pen = pg.mkPen(color=color, width=1, style=Qt.PenStyle.DashLine)
        self.vline: pg.InfiniteLine = pg.InfiniteLine(angle=90, movable=False, pen=pen)
        self.hline: pg.InfiniteLine = pg.InfiniteLine(angle=0, movable=False, pen=pen)
        self.xtext: pg.TextItem = pg.TextItem(color=text_color, anchor=(0.0, 1.0))
        self.ytext: pg.TextItem = pg.TextItem(color=text_color, anchor=(0.0, 0.0))
        font = QFont()
        font.setPointSize(9)
        self.xtext.setFont(font)
        self.ytext.setFont(font)
        self.vline.setZValue(100)
        self.hline.setZValue(100)
        self.xtext.setZValue(101)
        self.ytext.setZValue(101)
        self.vline.setVisible(False)
        self.hline.setVisible(False)
        self.xtext.setVisible(False)
        self.ytext.setVisible(False)
        self._attached = False
        self._ensure_attached()

    @property
    def graphics_items(self) -> tuple[Any, ...]:
        """All graphics items owned by this crosshair on its PlotItem."""
        return (self.vline, self.hline, self.xtext, self.ytext)

    def set_colors(self, color: str, *, text_color: str) -> None:
        pen = pg.mkPen(color=color, width=1, style=Qt.PenStyle.DashLine)
        self.vline.setPen(pen)
        self.hline.setPen(pen)
        self.xtext.setColor(text_color)
        self.ytext.setColor(text_color)

    def _ensure_attached(self) -> None:
        items = self._plot_item.items
        if self._attached and all(item in items for item in self.graphics_items):
            return
        for item in self.graphics_items:
            if item not in items:
                self._plot_item.addItem(item, ignoreBounds=True)
        self._attached = True

    def reattach_after_reset(self) -> None:
        self._attached = False
        self.hide()
        self._ensure_attached()

    def show(self) -> None:
        self._ensure_attached()
        self.vline.setVisible(True)
        self.hline.setVisible(True)

    def hide(self) -> None:
        self.vline.setVisible(False)
        self.hline.setVisible(False)
        self.xtext.setVisible(False)
        self.ytext.setVisible(False)

    def update(self, pos: QPointF, *, show_hline: bool = True) -> None:
        """Move crosshair to view coordinates `pos`."""
        self._ensure_attached()
        x = float(pos.x())
        view_y = float(pos.y())
        self.vline.setPos(x)
        self.vline.setVisible(True)
        if show_hline:
            self.hline.setPos(view_y)
            self.hline.setVisible(True)
            self._update_reticle_labels(x, view_y)
        else:
            self.hline.setVisible(False)
            self.xtext.setVisible(False)
            self.ytext.setVisible(False)

    def _update_reticle_labels(self, x: float, view_y: float) -> None:
        vb = self._plot_item.vb
        raw_y = vb.yscale.xform(view_y)
        xtext, ytext = self.format_labels(x, raw_y)

        scene_pos = vb.mapViewToScene(QPointF(x, view_y))
        vb_scene = vb.sceneBoundingRect()
        close_right = scene_pos.x() > (vb_scene.right() - _RIGHT_EDGE_FLIP_PX)
        close_bottom = scene_pos.y() > (vb_scene.bottom() - _BOTTOM_EDGE_FLIP_PX)

        if close_right:
            x_anchor = (1.0, 2.0 if close_bottom else 1.0)
            y_anchor = (1.0, 1.0 if close_bottom else 0.0)
            x_display = f"{xtext}{_LABEL_GAP}" if xtext else ""
            y_display = f"{ytext}{_LABEL_GAP}" if ytext else ""
        else:
            x_anchor = (0.0, 2.0 if close_bottom else 1.0)
            y_anchor = (0.0, 1.0 if close_bottom else 0.0)
            x_display = f"{_LABEL_GAP}{xtext}" if xtext else ""
            y_display = f"{_LABEL_GAP}{ytext}" if ytext else ""

        self.xtext.setPos(x, view_y)
        self.ytext.setPos(x, view_y)
        self.xtext.setAnchor(x_anchor)
        self.ytext.setAnchor(y_anchor)
        self.xtext.setText(x_display)
        self.ytext.setText(y_display)
        self.xtext.setVisible(bool(xtext))
        self.ytext.setVisible(bool(ytext))

    def format_labels(self, x: float, raw_y: float) -> tuple[str, str]:
        bottom = self._plot_item.axes.get("bottom", {}).get("item")
        xtext = bottom.format_crosshair_time(x) if isinstance(bottom, TimeAxisItem) else ""
        ytext = self._format_y(raw_y)
        return xtext, ytext

    def refresh_labels(self) -> None:
        if self.hline.isVisible():
            pos = self.xtext.pos()
            self._update_reticle_labels(float(pos.x()), float(pos.y()))


class CrosshairCoordinator:
    """Tracks cursor movement across a master widget and syncs panel crosshairs."""

    def __init__(self, master: Any) -> None:
        self._master = master
        scene = master.scene()
        if scene is not None:
            scene.sigMouseMoved.connect(self._on_mouse_moved)

    def _on_mouse_moved(self, scene_pos: QPointF) -> None:
        axes = list(getattr(self._master, "axs", []))
        hovered: Any = None
        hovered_view_pos: QPointF | None = None
        for ax in axes:
            if not ax.isVisible():
                continue
            vb = ax.vb
            if vb.sceneBoundingRect().contains(scene_pos):
                hovered = ax
                hovered_view_pos = vb.mapSceneToView(scene_pos)
                break

        if hovered is None or hovered_view_pos is None:
            for ax in axes:
                crosshair = getattr(ax, "crosshair", None)
                if crosshair is not None:
                    crosshair.hide()
            return

        x_val = float(hovered_view_pos.x())
        for ax in axes:
            crosshair = getattr(ax, "crosshair", None)
            if crosshair is None:
                continue
            if not ax.isVisible():
                crosshair.hide()
                continue
            if ax is hovered:
                crosshair.update(hovered_view_pos, show_hline=True)
            else:
                crosshair.update(QPointF(x_val, 0.0), show_hline=False)
