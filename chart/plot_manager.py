"""
chart/plot_manager.py

Owns all active pyqtgraph plot objects and is the only place in the app
where chart draw calls are made.

Responsibilities:
  - Draw and update candlesticks and volume bars directly from numpy arrays
  - Create, update, and remove extension render items
  - Show/hide extension render items (for legend toggles)
  - Clear everything when switching symbols
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import count
from sys import float_info
from typing import Any, Callable, Protocol, cast

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QFont, QFontInfo, QPainter

from chart._fill_between import FillBetweenItem
from chart._items import CandlestickItem, VolumeItem, YScale
from chart.axis_format import TimeAxisItem
from chart.panel import ExtensionPanelSlot, Panel
from chart.styles import (
    ChartColors,
    LAST_PRICE_LINE_ALPHA,
    LAST_PRICE_TAG_ALPHA,
    LAST_PRICE_TAG_TEXT,
    LINE_WIDTH_INDICATOR,
)
from chart.viewport import (
    ChartViewBox,
    apply_interaction_modes,
    restore_viewports,
    shift_viewports,
    snapshot_viewports,
    unlock_x_pan,
)
from data.models import OHLCVSeries, Timeframe
from data.session import daily_bar_date
from simplechart.api import (
    AxisPriceLabelRender,
    FillBetweenRender,
    HorizontalLineRender,
    HorizontalSegmentRender,
    MarkerRender,
    PolylineRender,
    SeriesRender,
    VerticalLineRender,
    series_arrays,
)
from simplechart.extensions._base import _RenderPrimitive

_LINE_STYLES: dict[str, Qt.PenStyle] = {
    "solid":    Qt.PenStyle.SolidLine,
    "dash":     Qt.PenStyle.DashLine,
    "dot":      Qt.PenStyle.DotLine,
    "dash_dot": Qt.PenStyle.DashDotLine,
}

_HALF_DAY_MS = 43_200_000
_LARGE_PRICE_SCALE_THRESHOLD = 1_000_000.0
_LARGE_PRICE_SCALE_FACTOR = 1_000_000.0

type RenderAddress = tuple[str, type[_RenderPrimitive]]


def _make_pen(color: str, width: float, style: str) -> Any:
    return pg.mkPen(color=color, width=width, style=_LINE_STYLES.get(style, Qt.PenStyle.SolidLine))


@dataclass
class _SeriesRecord:
    item: pg.PlotDataItem
    ax: Any
    raw_values: np.ndarray


@dataclass
class _DrawnItem:
    item: Any
    owner: Any
    order: int
    remove: Callable[[], None]
    extension_name: str | None = None
    owns_legend: bool = False
    axis_label: _AxisPriceLabelHandle | None = None
    series_record: _SeriesRecord | None = None


@dataclass(frozen=True)
class _RenderHandler:
    draw: Callable[[Any, bool | None], bool]
    legend: Callable[[Any], tuple[str, str] | None] | None = None


class _ReferenceLine(Protocol):
    label: str
    color: str
    reference: bool


def _reference_legend(line: _ReferenceLine) -> tuple[str, str] | None:
    return None if line.reference else (line.label, line.color)


def _render_handler(
    update: Callable[[Any], None],
    legend: Callable[[Any], tuple[str, str] | None] | None = None,
) -> _RenderHandler:
    def draw(primitive: _RenderPrimitive, state_visible: bool | None) -> bool:
        if state_visible is not None:
            primitive.visible = state_visible and primitive.visible
        update(primitive)
        return primitive.visible

    return _RenderHandler(draw, legend)


@dataclass
class _AxisPriceLabelHandle:
    text_item: Any
    viewbox: Any
    scene: Any
    reposition: Callable[..., None]
    y_value: float


_LAST_PRICE_TAG_POINTS_SMALLER = 3
_LAST_PRICE_TAG_PADDING = 1
_LAST_PRICE_TAG_CORNER_RADIUS = 3.0


class _RoundedTag(pg.TextItem):  # type: ignore[misc]
    """An axis tag with rounded corners; pg.TextItem fills a square box."""

    def __init__(self, text: str, text_color: str, fill_color: str) -> None:
        super().__init__(text=text, color=text_color, anchor=(0.0, 0.5))
        self._tag_brush = pg.mkBrush(fill_color)

    def paint(self, p: QPainter, *args: object) -> None:
        super().paint(p, *args)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._tag_brush)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.drawRoundedRect(
            self.textItem.mapRectToParent(self.textItem.boundingRect()),
            _LAST_PRICE_TAG_CORNER_RADIUS,
            _LAST_PRICE_TAG_CORNER_RADIUS,
        )


def _series_y_bounds(values: np.ndarray, x0: float, x1: float) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return math.nan, math.nan, 0
    start = max(0, math.floor(x0))
    stop = min(n, math.ceil(x1) + 1)
    if stop <= start:
        return math.nan, math.nan, 0
    window = values[start:stop]
    finite = window[np.isfinite(window)]
    if finite.size == 0:
        return math.nan, math.nan, 0
    return float(finite.min()), float(finite.max()), int(finite.size)


def _series_global_bounds(values: np.ndarray) -> tuple[float, float] | None:
    if values.size == 0:
        return None
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.min()), float(finite.max())


class PlotManager:
    """
    Central registry of pyqtgraph plot handles.

    One PlotManager exists per chart window. The controller calls its
    methods whenever data or extension state changes.
    """

    def __init__(
        self,
        price_panel: Panel,
        volume_panel: Panel,
        extension_slots: list[ExtensionPanelSlot],
        colors: ChartColors = ChartColors(),
    ) -> None:
        self._colors          = colors
        self._price_panel     = price_panel
        self._volume_panel    = volume_panel
        self._extension_slots = extension_slots

        self._drawn: dict[str, dict[type[_RenderPrimitive], _DrawnItem]] = {}
        self._draw_order = count()
        self._handlers: dict[type[_RenderPrimitive], _RenderHandler] = {
            SeriesRender: _RenderHandler(self._draw_series, _reference_legend),
            HorizontalSegmentRender: _render_handler(
                self.update_horizontal_segment, _reference_legend,
            ),
            VerticalLineRender: _render_handler(
                self.update_vertical_line, lambda line: (line.label, line.color),
            ),
            HorizontalLineRender: _render_handler(self.update_horizontal_line),
            PolylineRender: _render_handler(self.update_polyline, _reference_legend),
            AxisPriceLabelRender: _render_handler(self.update_axis_price_label),
            MarkerRender: _render_handler(self.update_marker),
            FillBetweenRender: _RenderHandler(self._draw_fill),
        }

        self._last_price_visible = True
        self._last_price: tuple[int, float] | None = None
        self._last_price_x_start: float = 0.0
        self._last_price_line: pg.PlotDataItem | None = None
        self._last_price_label: _AxisPriceLabelHandle | None = None

        self._candle_plot: CandlestickItem | None = None
        self._volume_plot: VolumeItem | None = None

        # UTC nanosecond timestamps of the drawn bar series (1D int64 ndarray).
        # Daily and weekly bars sit at 12:00 UTC of their displayed date.
        self._bar_timestamps_ns: np.ndarray | None = None
        self._yscale_wired: set[int] = set()

    @property
    def _bar_index(self) -> np.ndarray | None:
        """UTC nanosecond timestamps for each drawn bar (alias kept for internal callers)."""
        return self._bar_timestamps_ns

    # ------------------------------------------------------------------
    # Price and volume
    # ------------------------------------------------------------------

    def _ensure_yscale_listener(self, ax: Any) -> None:
        vb = getattr(ax, "vb", None)
        if not isinstance(vb, ChartViewBox):
            return
        vb_id = id(vb)
        if vb_id in self._yscale_wired:
            return
        self._yscale_wired.add(vb_id)
        vb.add_yscale_listener(partial(self._on_panel_yscale_changed, ax))

    def _on_panel_yscale_changed(self, ax: Any) -> None:
        if ax is self._price_panel.ax and self._candle_plot is not None:
            self._candle_plot.invalidate_cache()
        if ax is self._volume_panel.ax and self._volume_plot is not None:
            self._volume_plot.invalidate_cache()
        vb = cast(ChartViewBox, ax.vb)
        for items in self._drawn.values():
            drawn = items.get(SeriesRender)
            if drawn is not None and drawn.series_record is not None and drawn.series_record.ax is ax:
                rec = drawn.series_record
                xs = self._series_x_values(len(rec.raw_values), vb)
                rec.item.setData(xs, vb.yscale.invxform(rec.raw_values), connect="finite")

    def draw_candles(self, series: OHLCVSeries) -> None:
        """Draw or update the candlestick plot directly from numpy arrays."""
        arrays = series_arrays(series)
        timestamps_ms = _bar_timestamps_ms(series)
        self._bar_timestamps_ns = timestamps_ms * 1_000_000
        is_daily = series.timeframe in (Timeframe.DAILY, Timeframe.WEEKLY)

        for ax in self._all_axes():
            bottom = ax.axes.get("bottom", {}).get("item") if hasattr(ax, "axes") else None
            if isinstance(bottom, TimeAxisItem):
                bottom.set_timestamps(timestamps_ms, is_daily_or_weekly=is_daily)

        price_ax = self._price_panel.ax
        price_vb = cast(ChartViewBox, price_ax.vb)
        self._ensure_yscale_listener(price_ax)

        if arrays.high.size > 0 and price_vb.yscale.scalef == 1.0:
            finite_high = arrays.high[np.isfinite(arrays.high)]
            if finite_high.size > 0 and float(finite_high.max()) > _LARGE_PRICE_SCALE_THRESHOLD:
                price_vb.set_yscale(YScale(price_vb.yscale.scaletype, _LARGE_PRICE_SCALE_FACTOR))

        if self._candle_plot is not None:
            self._candle_plot.update_data(arrays.open, arrays.high, arrays.low, arrays.close)
        else:
            self._candle_plot = CandlestickItem(
                price_vb,
                arrays.open,
                arrays.high,
                arrays.low,
                arrays.close,
                colors=self._colors,
            )
            price_ax.addItem(self._candle_plot)

        price_vb.register_y_source(
            self._candle_plot,
            self._candle_plot.y_bounds,
            self._candle_plot.global_y_bounds,
        )
        price_vb.set_bar_count(len(series.bars))
        unlock_x_pan(price_ax)
        self._update_last_price(series)

    def set_last_price_visible(self, visible: bool) -> None:
        """Show or hide the last-price line and tag (an application setting)."""
        self._last_price_visible = visible
        self._draw_last_price()

    def _update_last_price(self, series: OHLCVSeries) -> None:
        self._last_price = (
            (len(series.bars) - 1, series.bars[-1].close) if series.bars else None
        )
        self._draw_last_price()

    def _draw_last_price(self) -> None:
        """
        A line from the newest bar's close to the view's right edge, and a
        small tag on the price axis, shown while the close is in view.
        """
        if not self._last_price_visible or self._last_price is None:
            self._remove_last_price()
            return
        index, close = self._last_price
        x_start = self._x_value_for_index(index)
        self._last_price_x_start = x_start

        ax = self._price_panel.ax
        viewbox = cast(ChartViewBox, ax.vb)
        view_y = viewbox.yscale.invxform(close, verify=True)

        if self._last_price_line is not None and self._last_price_label is not None:
            self._last_price_label.y_value = view_y
            self._last_price_label.text_item.setText(f"{close:.2f}")
            self._last_price_label.reposition()
            return

        self._remove_last_price()
        line = pg.PlotDataItem(
            [x_start, x_start],
            [view_y, view_y],
            pen=pg.mkPen(color=self._colors.last_price + LAST_PRICE_LINE_ALPHA, width=1),
        )
        ax.addItem(line, ignoreBounds=True)

        text_item = _RoundedTag(
            f"{close:.2f}",
            LAST_PRICE_TAG_TEXT,
            self._colors.last_price + LAST_PRICE_TAG_ALPHA,
        )
        text_item.textItem.document().setDocumentMargin(_LAST_PRICE_TAG_PADDING)
        font = text_item.textItem.font()
        font.setPointSizeF(QFontInfo(font).pointSizeF() - _LAST_PRICE_TAG_POINTS_SMALLER)
        text_item.setFont(font)

        def follow_view(tag: pg.TextItem, y_val: float) -> None:
            rect = viewbox.viewRect()
            x0 = self._last_price_x_start
            line.setData([x0, max(x0, float(rect.right()))], [y_val, y_val])
            tag.setVisible(float(rect.top()) <= y_val <= float(rect.bottom()))

        label = self._add_axis_price_label(viewbox, view_y, text_item, follow_view)
        text_item.setZValue(1)
        self._last_price_line = line
        self._last_price_label = label

    def _remove_last_price(self) -> None:
        if self._last_price_line is not None:
            self._price_panel.ax.removeItem(self._last_price_line)
            self._last_price_line = None
        if self._last_price_label is not None:
            self._discard_axis_price_label(self._last_price_label)
            self._last_price_label = None

    def draw_volume(self, series: OHLCVSeries) -> None:
        """Draw or update the volume bar plot directly from numpy arrays."""
        arrays = series_arrays(series)
        volume_ax = self._volume_panel.ax
        volume_vb = cast(ChartViewBox, volume_ax.vb)
        self._ensure_yscale_listener(volume_ax)

        if self._volume_plot is not None:
            self._volume_plot.update_data(arrays.open, arrays.close, arrays.volume)
        else:
            self._volume_plot = VolumeItem(
                volume_vb,
                arrays.open,
                arrays.close,
                arrays.volume,
                colors=self._colors,
            )
            volume_ax.addItem(self._volume_plot)

        volume_vb.register_y_source(
            self._volume_plot,
            self._volume_plot.y_bounds,
            self._volume_plot.global_y_bounds,
        )
        volume_vb.set_bar_count(len(series.bars))
        unlock_x_pan(volume_ax)
        apply_interaction_modes(self._price_panel.ax, volume_ax)

    # ------------------------------------------------------------------
    # Extensions
    # ------------------------------------------------------------------

    def draw_primitive(
        self,
        primitive: _RenderPrimitive,
        *,
        state_visible: bool | None = None,
        update_legend: bool = False,
        extension_name: str | None = None,
    ) -> tuple[str, str, bool] | None:
        key, kind = self.render_address(primitive)
        if not isinstance(key, str):
            raise TypeError("A render key must be a string")
        handler = self._handlers[kind]
        previous = self._drawn.get(key, {}).get(kind)
        try:
            visible = handler.draw(primitive, state_visible)
        finally:
            drawn = self._drawn.get(key, {}).get(kind)
            if drawn is not None:
                drawn.extension_name = extension_name
                if previous is not None:
                    drawn.owns_legend = previous.owns_legend
        if not update_legend:
            return None
        entry = handler.legend(primitive) if handler.legend is not None else None
        if drawn is not None:
            drawn.owns_legend = entry is not None
        if entry is None:
            return None
        label, color = entry
        if label is not None and not isinstance(label, str):
            raise TypeError("A legend label must be a string")
        return label, color, visible

    def render_address(self, primitive: _RenderPrimitive) -> RenderAddress:
        kind = next(
            (kind for kind in type(primitive).__mro__ if kind in self._handlers), type(primitive),
        )
        return primitive.key, kind

    def drawn_renders(self, names: frozenset[str] | None = None) -> list[RenderAddress]:
        return [
            (key, kind)
            for key, items in self._drawn.items()
            for kind, handle in items.items()
            if names is None or handle.extension_name in names
        ]

    def has_legend_owner(self, key: str) -> bool:
        return any(handle.owns_legend for handle in self._drawn.get(key, {}).values())

    def remove_primitive(self, key: str, kind: type[_RenderPrimitive]) -> None:
        if kind is MarkerRender:
            self.remove_marker(key)
        else:
            self._remove_item(key, kind)

    def _draw_series(self, series: SeriesRender, state_visible: bool | None) -> bool:
        visible = series.visible
        if state_visible is not None:
            visible = state_visible if series.reference else state_visible and visible
        self.update_extension(
            series.key, series.values, series.color, series.line_width,
            series.line_style, series.render_target,
        )
        self.set_visible(series.key, visible)
        return visible

    def _draw_fill(self, fill: FillBetweenRender, state_visible: bool | None) -> bool:
        target_ax = cast(Any, self._resolve_ax(fill.render_target))
        times = self._bar_timestamps_ns
        drawn = self._drawn.get(fill.key, {}).get(FillBetweenRender)
        if drawn is None or drawn.owner is not target_ax:
            item = FillBetweenItem(target_ax.vb, fill, times)
            self._remove_item(fill.key, FillBetweenRender)

            def remove() -> None:
                item.disconnect_view()
                target_ax.removeItem(item)

            self._remember_item(fill.key, FillBetweenRender, item, target_ax, remove)
            target_ax.addItem(item, ignoreBounds=True)
            item.setZValue(-1)
        else:
            item = drawn.item
            item.set_fill(fill, times)
        item.setVisible(state_visible is not False)
        return item.isVisible()

    def _remember_item(
        self,
        key: str,
        kind: type[_RenderPrimitive],
        item: Any,
        owner: Any,
        remove: Callable[[], None] | None = None,
        *,
        axis_label: _AxisPriceLabelHandle | None = None,
        series_record: _SeriesRecord | None = None,
    ) -> None:
        self._drawn.setdefault(key, {})[kind] = _DrawnItem(
            item,
            owner,
            next(self._draw_order),
            remove or partial(owner.removeItem, item),
            axis_label=axis_label,
            series_record=series_record,
        )

    def _remove_item(self, key: str, kind: type[_RenderPrimitive]) -> None:
        items = self._drawn.get(key)
        if items is None:
            return
        handle = items.pop(kind, None)
        if not items:
            del self._drawn[key]
        if handle is not None:
            handle.remove()

    def _series_x_values(self, count_values: int, vb: ChartViewBox) -> np.ndarray:
        if not vb.x_indexed and self._bar_timestamps_ns is not None and len(self._bar_timestamps_ns) == count_values:
            return self._bar_timestamps_ns.astype(float)
        return np.arange(count_values, dtype=float)

    def update_extension(
        self,
        series_key: str,
        values: np.ndarray,
        color: str,
        width: float = LINE_WIDTH_INDICATOR,
        style: str = "solid",
        render_target: str = "chart",
    ) -> None:
        """Draw or update a single extension plot line directly from a numpy array."""
        expected_len = len(self._bar_timestamps_ns) if self._bar_timestamps_ns is not None else None
        _validate_series_values(values, expected_len)
        pen = _make_pen(color, width, style)

        raw = np.asarray(values, dtype=float)
        target_ax = cast(Any, self._resolve_ax(render_target))
        target_vb = cast(ChartViewBox, target_ax.vb)
        self._ensure_yscale_listener(target_ax)
        xs = self._series_x_values(len(raw), target_vb)
        ys = target_vb.yscale.invxform(raw)

        drawn = self._drawn.get(series_key, {}).get(SeriesRender)
        if drawn is not None and drawn.owner is target_ax and drawn.series_record is not None:
            handle = drawn.item
            handle.setPen(pen)
            handle.opts["handed_color"] = color
            handle.setData(xs, ys, connect="finite")
            drawn.series_record.raw_values = raw
            target_vb.register_y_source(
                handle,
                partial(_series_y_bounds, raw),
                partial(_series_global_bounds, raw),
            )
            if target_vb.bar_count < len(raw):
                target_vb.set_bar_count(len(raw))
            unlock_x_pan(target_ax)
            return

        handle = pg.PlotDataItem(xs, ys, pen=pen, connect="finite")
        handle.opts["handed_color"] = color
        handle.setZValue(10)
        record = _SeriesRecord(handle, target_ax, raw)
        self._remove_item(series_key, SeriesRender)
        target_ax.addItem(handle)
        target_vb.register_y_source(
            handle,
            partial(_series_y_bounds, raw),
            partial(_series_global_bounds, raw),
        )
        if target_vb.bar_count < len(raw):
            target_vb.set_bar_count(len(raw))
        self._remember_item(
            series_key,
            SeriesRender,
            handle,
            target_ax,
            partial(self._remove_series, handle, target_ax),
            series_record=record,
        )
        unlock_x_pan(target_ax)

    def _remove_series(self, item: Any, ax: Any) -> None:
        vb = getattr(ax, "vb", None)
        if isinstance(vb, ChartViewBox):
            vb.unregister_y_source(item)
        ax.removeItem(item)

    def update_horizontal_segment(self, segment: HorizontalSegmentRender) -> None:
        xs = [self._x_value_for_index(segment.x_start), self._x_value_for_index(segment.x_end)]
        self._update_path(HorizontalSegmentRender, segment, xs, [segment.y_value, segment.y_value])

    def update_polyline(self, polyline: PolylineRender) -> None:
        xs = [self._x_value_for_index(x) for x, _ in polyline.points]
        ys = [y for _, y in polyline.points]
        self._update_path(PolylineRender, polyline, xs, ys)

    def _update_path(
        self,
        kind: type[_RenderPrimitive],
        path: HorizontalSegmentRender | PolylineRender,
        xs: list[float],
        ys: list[float],
    ) -> None:
        values = np.asarray(ys)
        if values.ndim != 1 or values.dtype.kind not in "biuf":
            raise TypeError("Path values must be real numbers")
        target_ax = cast(Any, self._resolve_ax(path.render_target))
        pen = _make_pen(path.color, path.line_width, path.line_style)
        vb = getattr(target_ax, "vb", None)
        plot_y = vb.yscale.invxform(values) if isinstance(vb, ChartViewBox) else values
        drawn = self._drawn.get(path.key, {}).get(kind)
        if drawn is not None and drawn.owner is target_ax:
            drawn.item.setPen(pen)
            drawn.item.setData(xs, plot_y)
            drawn.item.setVisible(path.visible)
            return

        item = pg.PlotDataItem(xs, plot_y, pen=pen)
        item.setVisible(path.visible)
        self._remove_item(path.key, kind)
        self._remember_item(path.key, kind, item, target_ax)
        target_ax.addItem(item, ignoreBounds=True)

    def update_vertical_line(self, line: VerticalLineRender) -> None:
        self._update_infinite_line(VerticalLineRender, line, self._x_value_for_index(line.x_index), 90)

    def update_horizontal_line(self, line: HorizontalLineRender) -> None:
        target_ax = cast(Any, self._resolve_ax(line.render_target))
        vb = getattr(target_ax, "vb", None)
        pos = vb.yscale.invxform(line.y_value, verify=True) if isinstance(vb, ChartViewBox) else line.y_value
        self._update_infinite_line(HorizontalLineRender, line, pos, 0)

    def _update_infinite_line(
        self,
        kind: type[_RenderPrimitive],
        line: HorizontalLineRender | VerticalLineRender,
        position: float,
        angle: int,
    ) -> None:
        target_ax = cast(Any, self._resolve_ax(line.render_target))
        pen = _make_pen(line.color, line.line_width, line.line_style)
        drawn = self._drawn.get(line.key, {}).get(kind)
        if drawn is not None and drawn.owner is target_ax:
            drawn.item.setPen(pen)
            drawn.item.setValue(position)
            drawn.item.setVisible(line.visible)
            return

        item = pg.InfiniteLine(pos=position, angle=angle, movable=False, pen=pen)
        item.setVisible(line.visible)
        self._remove_item(line.key, kind)
        self._remember_item(line.key, kind, item, target_ax)
        target_ax.addItem(item, ignoreBounds=True)

    def update_axis_price_label(self, label: AxisPriceLabelRender) -> None:
        QPointF(0.0, label.y_value)
        target_ax = cast(Any, self._resolve_ax(label.render_target))
        viewbox = getattr(target_ax, "vb")
        view_y = (
            viewbox.yscale.invxform(label.y_value, verify=True)
            if isinstance(viewbox, ChartViewBox)
            else label.y_value
        )
        drawn = self._drawn.get(label.key, {}).get(AxisPriceLabelRender)
        if drawn is not None and drawn.axis_label is not None and drawn.axis_label.viewbox is viewbox:
            text_item = drawn.item
            text_item.setText(label.text, color=label.text_color)
            text_item.fill = pg.mkBrush(label.fill_color)
            text_item.border = pg.mkPen(label.fill_color)
            text_item.setVisible(label.visible)
            drawn.axis_label.y_value = view_y
            drawn.axis_label.reposition()
            text_item.update()
            return

        text_item = pg.TextItem(
            text=label.text,
            color=label.text_color,
            anchor=(0.0, 0.5),
            fill=pg.mkBrush(label.fill_color),
            border=pg.mkPen(label.fill_color),
        )
        text_item.setVisible(label.visible)
        handle = self._add_axis_price_label(viewbox, view_y, text_item)
        self._remove_item(label.key, AxisPriceLabelRender)
        self._remember_item(
            label.key,
            AxisPriceLabelRender,
            text_item,
            handle.scene,
            partial(self._discard_axis_price_label, handle),
            axis_label=handle,
        )

    def _add_axis_price_label(
        self,
        viewbox: Any,
        y_value: float,
        text_item: pg.TextItem,
        on_view_changed: Callable[[pg.TextItem, float], None] | None = None,
    ) -> _AxisPriceLabelHandle:
        QPointF(0.0, y_value)
        scene = viewbox.scene()
        handle = _AxisPriceLabelHandle(
            text_item=text_item,
            viewbox=viewbox,
            scene=scene,
            reposition=lambda *_args: None,
            y_value=y_value,
        )

        def reposition(*_args: object) -> None:
            scene_x = viewbox.sceneBoundingRect().right()
            scene_y = viewbox.mapViewToScene(QPointF(0.0, handle.y_value)).y()
            text_item.setPos(scene_x, scene_y)
            if on_view_changed is not None:
                on_view_changed(text_item, handle.y_value)

        handle.reposition = reposition
        reposition()
        scene.addItem(text_item)
        viewbox.sigRangeChanged.connect(reposition)
        viewbox.sigResized.connect(reposition)
        return handle

    @contextmanager
    def preserving_viewport(self, x_shift: float = 0.0) -> Iterator[None]:
        snapshot = snapshot_viewports(self._viewport_axes())
        try:
            yield
        finally:
            restore_viewports(shift_viewports(snapshot, x_shift))

    def refresh(self, *, preserve_view: bool = False) -> None:
        if not preserve_view:
            for ax in self._active_axes():
                vb = getattr(ax, "vb", None)
                if isinstance(vb, ChartViewBox) and (vb.bar_count > 0 or vb._y_sources):
                    vb.update_init_x()
                    vb.update_y_zoom(vb.init_x0, vb.init_x1)
            return

        snapshot = snapshot_viewports(self._viewport_axes())
        restore_viewports(snapshot)
        price_vb = getattr(self._price_panel.ax, "vb", None)
        volume_vb = getattr(self._volume_panel.ax, "vb", None)
        if isinstance(price_vb, ChartViewBox) and isinstance(volume_vb, ChartViewBox):
            tr = price_vb.targetRect()
            volume_vb.update_y_zoom(float(tr.left()), float(tr.right()))

    def _resolve_ax(self, render_target: str) -> object:
        """Return the PlotItem for the given render_target string."""
        if render_target == "chart":
            return self._price_panel.ax
        for slot in self._extension_slots:
            if slot.name == render_target:
                return slot.panel.ax
        raise KeyError(f"No extension panel slot assigned for target {render_target!r}")

    def remove_extension(self, series_key: str) -> None:
        for kind in self._handlers:
            self.remove_primitive(series_key, kind)

    def set_visible(self, series_key: str, visible: bool) -> None:
        items = self._drawn.get(series_key, {})
        for kind in self._handlers:
            if kind in items:
                items[kind].item.setVisible(visible)

    def clear_all(self) -> None:
        """Remove everything including candles and volume."""
        self._remove_last_price()
        self._last_price = None
        self._price_panel.ax.reset()
        self._volume_panel.ax.reset()

        for items in self._drawn.values():
            for handle in items.values():
                handle.remove()
        self._drawn.clear()
        self.scrub_orphan_markers(set())

        self._candle_plot = None
        self._volume_plot = None
        self._bar_timestamps_ns = None

    def active_series_keys(self) -> list[str]:
        return [
            key for kind in self._handlers if kind is not MarkerRender
            for key in self._active_keys(kind)
        ]

    def active_marker_keys(self) -> list[str]:
        return self._active_keys(MarkerRender)

    def _active_keys(self, kind: type[_RenderPrimitive]) -> list[str]:
        return [key for _, key in sorted(
            (items[kind].order, key) for key, items in self._drawn.items() if kind in items
        )]

    def price_viewbox(self) -> object:
        return self._price_panel.ax.vb

    def _all_axes(self) -> list[Any]:
        return [self._price_panel.ax, self._volume_panel.ax] + [
            slot.panel.ax for slot in self._extension_slots
        ]

    def _active_axes(self) -> list[Any]:
        return [self._price_panel.ax, self._volume_panel.ax] + [
            slot.panel.ax for slot in self._extension_slots if slot.name is not None
        ]

    def _viewport_axes(self) -> list[object]:
        axes: list[object] = [self._price_panel.ax]
        axes.extend(
            slot.panel.ax
            for slot in self._extension_slots
            if slot.name is not None
        )
        return axes

    def update_marker(self, marker: MarkerRender) -> None:
        """Draw or update a marker on the main price panel."""
        price_vb = getattr(self._price_panel.ax, "vb", None)
        x_indexed = bool(price_vb.x_indexed) if price_vb is not None else True
        x_value = _x_value_for_index(
            float(marker.x_index),
            self._bar_timestamps_ns,
            x_indexed,
        )
        y_value = (
            price_vb.yscale.invxform(marker.y_value, verify=True)
            if isinstance(price_vb, ChartViewBox)
            else marker.y_value
        )
        drawn = self._drawn.get(marker.key, {}).get(MarkerRender)
        if drawn is not None:
            drawn.extension_name = None
            item = drawn.item
            item.setText(marker.text, color=marker.color)
            if item.textItem.font().pointSize() != marker.font_size:
                font = QFont()
                font.setPointSize(marker.font_size)
                item.setFont(font)
            item.setPos(x_value, y_value)
            item.setZValue(marker.z)
            item.setVisible(marker.visible)
            return

        self._remove_marker_items(marker.key)
        item = pg.TextItem(
            text=marker.text,
            color=marker.color,
            anchor=marker.anchor,
        )
        font = QFont()
        font.setPointSize(marker.font_size)
        item.setFont(font)
        item.setPos(x_value, y_value)
        item.setZValue(marker.z)
        item.setVisible(marker.visible)
        item._simplechart_marker_key = marker.key
        self._price_panel.ax.addItem(item, ignoreBounds=True)
        self._remember_item(marker.key, MarkerRender, item, self._price_panel.ax)

    def _discard_axis_price_label(self, handle: _AxisPriceLabelHandle) -> None:
        try:
            handle.viewbox.sigRangeChanged.disconnect(handle.reposition)
        except (TypeError, RuntimeError):
            pass
        try:
            handle.viewbox.sigResized.disconnect(handle.reposition)
        except (TypeError, RuntimeError):
            pass
        handle.scene.removeItem(handle.text_item)

    def remove_marker(self, marker_key: str) -> None:
        self._remove_item(marker_key, MarkerRender)
        self._remove_marker_items(marker_key)

    def scrub_orphan_markers(self, active_marker_keys: set[str]) -> None:
        for marker_key in self.active_marker_keys():
            if marker_key not in active_marker_keys:
                self.remove_marker(marker_key)
        for item in list(self._price_panel.ax.items):
            item_marker_key = getattr(item, "_simplechart_marker_key", None)
            if isinstance(item_marker_key, str) and item_marker_key not in active_marker_keys:
                self._price_panel.ax.removeItem(item)

    def _remove_marker_items(self, marker_key: str, keep: object | None = None) -> None:
        for item in list(self._price_panel.ax.items):
            if item is keep:
                continue
            if getattr(item, "_simplechart_marker_key", None) == marker_key:
                self._price_panel.ax.removeItem(item)

    def _x_value_for_index(self, index: float) -> float:
        price_vb = getattr(self._price_panel.ax, "vb", None)
        x_indexed = bool(price_vb.x_indexed) if price_vb is not None else True
        return _x_value_for_index(index, self._bar_timestamps_ns, x_indexed)


# ------------------------------------------------------------------
# Private helpers — validation and bar coordinate conversion
# ------------------------------------------------------------------

def _validate_series_values(values: np.ndarray, bar_count: int | None) -> None:
    array = np.asarray(values)
    if array.ndim != 1 or (bar_count is not None and len(array) != bar_count):
        raise ValueError("Series must have one value per bar")
    if array.dtype.kind not in "biuf":
        raise TypeError("Series values must have a real numeric dtype")
    if array.dtype.kind == "f":
        largest = np.fmax.reduce(np.abs(array), initial=0.0)
        limit = min(float_info.max, float(np.finfo(array.dtype).max)) / 4
        if float(largest) > limit:
            raise ValueError("Series values exceed the range supported by the chart")


def _bar_timestamps_ms(series: OHLCVSeries) -> np.ndarray:
    """
    Return the UTC millisecond timestamps for each bar. Daily and weekly bars
    sit at 12:00 UTC of their displayed date.
    """
    timestamps_ms = series_arrays(series).timestamps_ms
    if series.timeframe in (Timeframe.DAILY, Timeframe.WEEKLY):
        dates = daily_bar_date(timestamps_ms, series.hours)
        return dates.astype("datetime64[ms]").view("int64") + _HALF_DAY_MS
    return timestamps_ms


def _x_value_for_index(
    index: float,
    bar_timestamps_ns: np.ndarray | None,
    x_indexed: bool,
) -> float:
    if x_indexed or bar_timestamps_ns is None:
        return float(index)
    n = len(bar_timestamps_ns)
    if n == 0:
        return float(index)

    lower_index = int(index)
    fraction = index - lower_index
    if 0 <= lower_index < n:
        base = float(bar_timestamps_ns[lower_index])
        if lower_index + 1 < n:
            step = float(bar_timestamps_ns[lower_index + 1]) - base
            return base + (step * fraction)
        if lower_index > 0:
            step = base - float(bar_timestamps_ns[lower_index - 1])
            return base + (step * fraction)
        return base

    if lower_index >= n and n > 1:
        last = float(bar_timestamps_ns[-1])
        step = last - float(bar_timestamps_ns[-2])
        return last + (step * (index - (n - 1)))

    if lower_index < 0 and n > 1:
        first = float(bar_timestamps_ns[0])
        step = float(bar_timestamps_ns[1]) - first
        return first + (step * index)

    return float(index)
