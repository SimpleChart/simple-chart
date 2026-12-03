"""
chart/panel.py

Panel wrappers and `ChartPlotItem` — one horizontal region of the chart.

A typical SimpleChart layout has two always-visible panels:
  - Price panel  (candlesticks + chart extensions like MA and AVWAP)
  - Volume panel (volume bars below the price panel)

Up to three extension panels sit below volume. They are pre-allocated at
startup with zero height and revealed when a panel extension is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

import pyqtgraph as pg

from chart._crosshair import PanelCrosshair
from chart.axis_format import (
    ExtensionAxisItem,
    PriceAxisItem,
    TimeAxisItem,
    VolumeAxisItem,
    fmt_volume,
)
from chart.styles import ChartColors
from chart.viewport import ChartViewBox

_RIGHT_AXIS_WIDTH = 76


class PanelType(Enum):
    PRICE     = auto()
    VOLUME    = auto()
    EXTENSION = auto()


class ChartPlotItem(pg.PlotItem):  # type: ignore[misc]
    """Native pyqtgraph PlotItem configured for one horizontal chart panel."""

    def __init__(
        self,
        win: Any,
        panel_type: PanelType,
        *,
        init_steps: int = 200,
        colors: ChartColors = ChartColors(),
    ) -> None:
        allow_vertical_pan = panel_type == PanelType.PRICE
        y_pad = 0.03
        v_zoom_baseline = 0.0 if panel_type == PanelType.VOLUME else 0.5
        viewbox = ChartViewBox(
            win,
            init_steps=init_steps,
            allow_vertical_pan=allow_vertical_pan,
            y_pad=y_pad,
            v_zoom_baseline=v_zoom_baseline,
        )
        bottom_axis = TimeAxisItem(orientation="bottom")
        right_axis: pg.AxisItem
        if panel_type == PanelType.PRICE:
            right_axis = PriceAxisItem(orientation="right")
        elif panel_type == PanelType.VOLUME:
            right_axis = VolumeAxisItem(orientation="right")
        else:
            right_axis = ExtensionAxisItem(orientation="right")

        super().__init__(
            viewBox=viewbox,
            axisItems={"bottom": bottom_axis, "right": right_axis},
        )
        self.panel_type = panel_type
        self.showAxis("left", False)
        self.showAxis("top", False)
        self.showAxis("right", True)
        self.showAxis("bottom", False)
        self.hideButtons()
        self.setMenuEnabled(False)

        self._apply_axis_colors(colors)
        self.getAxis("right").setWidth(_RIGHT_AXIS_WIDTH)

        format_y = fmt_volume if panel_type == PanelType.VOLUME else (lambda y: f"{y:.2f}")
        self.crosshair = PanelCrosshair(
            self,
            colors.crosshair,
            text_color=colors.foreground,
            format_y=format_y,
        )

    def set_colors(self, colors: ChartColors) -> None:
        self._apply_axis_colors(colors)
        self.crosshair.set_colors(colors.crosshair, text_color=colors.foreground)

    def _apply_axis_colors(self, colors: ChartColors) -> None:
        axis_pen = pg.mkPen(colors.foreground)
        for name in ("bottom", "right"):
            axis = self.getAxis(name)
            axis.setPen(axis_pen)
            axis.setTextPen(axis_pen)

    def set_visible(self, *, xaxis: bool) -> None:
        self.showAxis("bottom", xaxis)

    def reset(self) -> None:
        """Clear all plotted items and reset viewbox/axis state, keeping crosshair ready."""
        crosshair_items = self.crosshair.graphics_items
        for item in list(self.items):
            if item in crosshair_items:
                continue
            self.removeItem(item)
        self.vb.reset()
        bottom = self.getAxis("bottom")
        if isinstance(bottom, TimeAxisItem):
            bottom.clear_timestamps()
        self.crosshair.reattach_after_reset()


class Panel:
    """
    Represents one horizontal region of the chart.

    The `ax` attribute is the panel's `ChartPlotItem` (a `pg.PlotItem`).
    `ratio` controls relative vertical height (e.g. price=4, volume=1).
    """

    def __init__(
        self,
        ax: Any,
        panel_type: PanelType,
        ratio: int = 1,
    ) -> None:
        self.ax = ax
        self.panel_type = panel_type
        self.ratio = ratio


@dataclass
class ExtensionPanelSlot:
    """
    One of three pre-allocated extension panel slots below the volume panel.

    name is the render_target() string of the extension currently
    occupying this slot, or None if the slot is unoccupied.
    """

    panel: Panel
    name: str | None = None
    behavior_installed: bool = False
