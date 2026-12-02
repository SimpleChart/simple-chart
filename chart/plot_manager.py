"""
chart/plot_manager.py

Owns all active finplot plot objects and is the only place in the app
where finplot draw calls are made.

Responsibilities:
  - Draw and update candlesticks and volume bars when a new symbol loads
  - Create, update, and remove extension render items
  - Show/hide extension render items (for legend toggles)
  - Clear everything when switching symbols

Why a dedicated manager?
    finplot and pyqtgraph return handles when drawing. Keeping one registry
    for line plots, horizontal segments, and markers lets updates replace the
    intended item instead of layering duplicates on the chart.

Note on pandas:
    finplot requires data formatted as a pandas DataFrame for candlesticks
    and volume. Pandas is already a transitive dependency of finplot, so
    this is not an additional dependency — we just use it here in the chart
    layer for the specific purpose of preparing data for finplot. It does
    not appear anywhere else in the codebase.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import count
from sys import float_info
from typing import Any, Callable, Protocol, cast
from weakref import ReferenceType, ref as weakref_ref

import finplot as fplt
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QFont, QFontInfo, QPainter

from chart._fill_between import FillBetweenItem
from chart.panel import ExtensionPanelSlot, Panel
from chart.styles import (
    ChartColors,
    LAST_PRICE_LINE_ALPHA,
    LAST_PRICE_TAG_ALPHA,
    LAST_PRICE_TAG_TEXT,
    LINE_WIDTH_INDICATOR,
)
from chart.viewport import (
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

type RenderAddress = tuple[str, type[_RenderPrimitive]]


def _make_pen(color: str, width: float, style: str) -> Any:
    return pg.mkPen(color=color, width=width, style=_LINE_STYLES.get(style, Qt.PenStyle.SolidLine))


@dataclass
class _DrawnItem:
    item: Any
    owner: Any
    order: int
    remove: Callable[[], None]
    extension_name: str | None = None
    owns_legend: bool = False
    axis_label: _AxisPriceLabelHandle | None = None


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


# The last-price tag is smaller than the horizontal-line tool's tags: a
# smaller font, less padding, and rounded corners.
_LAST_PRICE_TAG_POINTS_SMALLER = 3
_LAST_PRICE_TAG_PADDING = 1
_LAST_PRICE_TAG_CORNER_RADIUS = 3.0


class _RoundedTag(pg.TextItem):  # type: ignore[misc]
    """An axis tag with rounded corners; pg.TextItem fills a square box."""

    def __init__(self, text: str, text_color: str, fill_color: str) -> None:
        super().__init__(text=text, color=text_color, anchor=(0.0, 0.5))
        self._tag_brush = pg.mkBrush(fill_color)

    def paint(self, p: QPainter, *args: object) -> None:
        # The base class has no fill or border here; it only keeps the
        # item's transform current.
        super().paint(p, *args)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._tag_brush)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.drawRoundedRect(
            self.textItem.mapRectToParent(self.textItem.boundingRect()),
            _LAST_PRICE_TAG_CORNER_RADIUS,
            _LAST_PRICE_TAG_CORNER_RADIUS,
        )


class PlotManager:
    """
    Central registry of finplot plot handles.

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

        # Keep the newest bar's (index, close) while its chart-level marker
        # is turned off. The line and tag have their own lifetime.
        self._last_price_visible = True
        self._last_price: tuple[int, float] | None = None
        self._last_price_x_start: float = 0.0
        self._last_price_line: pg.PlotDataItem | None = None
        self._last_price_label: _AxisPriceLabelHandle | None = None

        # Candle and volume handles are separate — they are always present
        # and replaced entirely on symbol load rather than updated in place.
        self._candle_plot: object | None = None
        self._volume_plot: object | None = None

        # DatetimeIndex of the most recently drawn bar series. Stored so
        # extension plots and draw_volume reuse the same time axis as candles.
        self._bar_index: pd.DatetimeIndex | None = None
        self._bar_index_series_ref: ReferenceType[OHLCVSeries] | None = None

    # ------------------------------------------------------------------
    # Price and volume
    # ------------------------------------------------------------------

    def draw_candles(self, series: OHLCVSeries) -> None:
        """
        Draw or replace the candlestick plot for the loaded series.

        finplot's candlestick_ochl() expects a DataFrame with columns in
        the order: open, close, high, low, indexed by bar timestamps.
        The column order is OCHL (not OHLC) — finplot's convention.
        """
        index = _bar_datetime_index(series)
        df = _series_to_candle_df(series, index=index)
        self._bar_index = df.index  # save for volume and extension alignment
        self._bar_index_series_ref = weakref_ref(series)

        if self._candle_plot is not None:
            self._candle_plot.update_data(df)  # type: ignore[attr-defined]
        else:
            self._candle_plot = fplt.candlestick_ochl(
                df,
                ax=self._price_panel.ax,
                colorfunc=_hollow_candle_colorfilter,
            )
            colors = self._colors
            cast(Any, self._candle_plot).colors.update({
                "bull_body":   colors.hollow_body,
                "bull_frame":  colors.candle_up,
                "bull_shadow": colors.candle_up,
                "weak_bull_body":   colors.candle_up,
                "weak_bull_frame":  colors.candle_up,
                "weak_bull_shadow": colors.candle_up,
                "weak_bear_body":   colors.hollow_body,
                "weak_bear_frame":  colors.candle_down,
                "weak_bear_shadow": colors.candle_down,
                "bear_body":   colors.candle_down,
                "bear_frame":  colors.candle_down,
                "bear_shadow": colors.candle_down,
            })

        unlock_x_pan(self._price_panel.ax)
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

        if self._last_price_line is not None and self._last_price_label is not None:
            self._last_price_label.y_value = close
            self._last_price_label.text_item.setText(f"{close:.2f}")
            self._last_price_label.reposition()
            return

        self._remove_last_price()
        ax = self._price_panel.ax
        viewbox = ax.vb
        line = pg.PlotDataItem(
            [x_start, x_start],
            [close, close],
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
        # QFontInfo resolves pixel-sized fonts, whose pointSizeF() is -1.
        font.setPointSizeF(QFontInfo(font).pointSizeF() - _LAST_PRICE_TAG_POINTS_SMALLER)
        text_item.setFont(font)

        def follow_view(tag: pg.TextItem, y_val: float) -> None:
            rect = viewbox.viewRect()
            x0 = self._last_price_x_start
            line.setData([x0, max(x0, rect.right())], [y_val, y_val])
            tag.setVisible(rect.top() <= y_val <= rect.bottom())

        label = self._add_axis_price_label(viewbox, close, text_item, follow_view)
        # Above the horizontal-line tool's tags, so the stacking does not
        # change from one redraw to the next.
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
        """
        Draw or replace the volume bar plot.

        finplot's volume_ocv() expects a DataFrame with columns:
        open, close, volume, indexed by bar timestamps.
        """
        cached_index = (
            self._bar_index
            if self._bar_index_series_ref is not None and self._bar_index_series_ref() is series
            else None
        )
        df = _series_to_volume_df(series, index=cached_index)

        if self._volume_plot is not None:
            self._volume_plot.update_data(df)  # type: ignore[attr-defined]
        else:
            self._volume_plot = fplt.volume_ocv(
                df,
                ax=self._volume_panel.ax,
                colorfunc=fplt.volume_colorfilter,
            )
            colors = self._colors
            cast(Any, self._volume_plot).colors.update({
                "bull_frame": colors.volume_up,
                "bull_body":  colors.volume_up,
                "bear_frame": colors.volume_down,
                "bear_body":  colors.volume_down,
            })

        unlock_x_pan(self._volume_panel.ax)
        apply_interaction_modes(self._price_panel.ax, self._volume_panel.ax)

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
        # Series draws have always applied visibility to the whole key.
        self.set_visible(series.key, visible)
        return visible

    def _draw_fill(self, fill: FillBetweenRender, state_visible: bool | None) -> bool:
        target_ax = cast(Any, self._resolve_ax(fill.render_target))
        times = self._bar_index.asi8 if self._bar_index is not None else None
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
    ) -> None:
        self._drawn.setdefault(key, {})[kind] = _DrawnItem(
            item,
            owner,
            next(self._draw_order),
            remove or partial(owner.removeItem, item),
            axis_label=axis_label,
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

    def update_extension(
        self,
        series_key: str,
        values: np.ndarray,
        color: str,
        width: float = LINE_WIDTH_INDICATOR,
        style: str = "solid",
        render_target: str = "chart",
    ) -> None:
        """
        Draw or update a single extension plot line.

        render_target routes the draw to the correct axis:
          "chart"      → price panel (default, chart extensions)
          any other str → the extension panel slot assigned that name

        If a plot for series_key already exists, its data is updated in
        place. If it does not exist, a new line is created on the
        appropriate axis.

        values is a numpy array aligned to the current bar series. NaN
        values are not drawn — finplot skips them automatically.
        """
        _validate_series_values(values, len(self._bar_index) if self._bar_index is not None else None)
        # finplot attaches its data source before creating the plot's pen.
        # Resolve the pen first to keep invalid styles out of that data source.
        pen = _make_pen(color, width, style)

        # Wrap the numpy array in a pandas Series with the same DatetimeIndex
        # as the candles. Without this, finplot uses integer array positions
        # as x-coordinates, which causes extension lines to drift during
        # pan/zoom because finplot's x-indexed mode can't reconcile the two
        # datasrcs.
        if self._bar_index is not None:
            data: object = pd.Series(values, index=self._bar_index)
        else:
            data = values

        drawn = self._drawn.get(series_key, {}).get(SeriesRender)
        if drawn is not None:
            handle = drawn.item
            # Update pen BEFORE update_data. Internally, update_data calls
            # finplot's _start_visual_update → pg setData → updateItems with
            # styleUpdate=True, which reads opts['pen']. Setting the pen first
            # ensures the new color is in opts['pen'] when that re-render runs.
            handle.setPen(pen)
            handle.opts["handed_color"] = color
            handle.update_data(data)
            unlock_x_pan(handle.ax)
        else:
            target_ax = self._resolve_ax(render_target)
            handle = cast(Any, fplt.plot(
                data,
                ax=target_ax,
                color=color,
                width=width,
            ))
            self._remember_item(
                series_key, SeriesRender, handle, handle.ax, partial(self._remove_series, handle),
            )
            handle.setPen(pen)
            unlock_x_pan(handle.ax)

    def _remove_series(self, item: Any) -> None:
        # finplot merges the line into the axis data source. Keep the column
        # positions used by the other plots, and drop this line from autoscale.
        source = item.ax.vb.datasrc
        column = item.datasrc.col_data_offset
        if source is not None and column in source.scale_cols:
            source.scale_cols.remove(column)
            source.cache_hilo.clear()
        item.ax.removeItem(item)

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
        target_ax = self._resolve_ax(path.render_target)
        pen = _make_pen(path.color, path.line_width, path.line_style)
        drawn = self._drawn.get(path.key, {}).get(kind)
        if drawn is not None and drawn.owner is target_ax:
            drawn.item.setPen(pen)
            drawn.item.setData(xs, values)
            drawn.item.setVisible(path.visible)
            return

        item = pg.PlotDataItem(xs, values, pen=pen)
        item.setVisible(path.visible)
        self._remove_item(path.key, kind)
        self._remember_item(path.key, kind, item, target_ax)
        target_ax.addItem(item)  # type: ignore[attr-defined]

    def update_vertical_line(self, line: VerticalLineRender) -> None:
        self._update_infinite_line(VerticalLineRender, line, self._x_value_for_index(line.x_index), 90)

    def update_horizontal_line(self, line: HorizontalLineRender) -> None:
        self._update_infinite_line(HorizontalLineRender, line, line.y_value, 0)

    def _update_infinite_line(
        self,
        kind: type[_RenderPrimitive],
        line: HorizontalLineRender | VerticalLineRender,
        position: float,
        angle: int,
    ) -> None:
        target_ax = self._resolve_ax(line.render_target)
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
        target_ax.addItem(item)  # type: ignore[attr-defined]

    def update_axis_price_label(self, label: AxisPriceLabelRender) -> None:
        QPointF(0.0, label.y_value)
        target_ax = self._resolve_ax(label.render_target)
        viewbox = getattr(target_ax, "vb")
        drawn = self._drawn.get(label.key, {}).get(AxisPriceLabelRender)
        if drawn is not None and drawn.axis_label is not None and drawn.axis_label.viewbox is viewbox:
            text_item = drawn.item
            text_item.setText(label.text, color=label.text_color)
            text_item.fill = pg.mkBrush(label.fill_color)
            text_item.border = pg.mkPen(label.fill_color)
            text_item.setVisible(label.visible)
            drawn.axis_label.y_value = label.y_value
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
        handle = self._add_axis_price_label(viewbox, label.y_value, text_item)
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
        """
        Put text_item on the price axis at handle.y_value and keep it there as
        the view pans, zooms and resizes. on_view_changed runs after each
        reposition.
        """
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
            fplt.refresh()
            return

        snapshot = snapshot_viewports(self._viewport_axes())
        restore_viewports(snapshot)
        fplt.refresh()
        restore_viewports(snapshot)

    def _resolve_ax(self, render_target: str) -> object:
        """Return the finplot axis for the given render_target string."""
        if render_target == "chart":
            return self._price_panel.ax
        for slot in self._extension_slots:
            if slot.name == render_target:
                return slot.panel.ax
        raise KeyError(f"No extension panel slot assigned for target {render_target!r}")

    def remove_extension(self, series_key: str) -> None:
        """
        Remove an extension render item from the chart.

        Called when the user deletes an extension-owned render item or
        removes an extension entirely.
        """
        for kind in self._handlers:
            self.remove_primitive(series_key, kind)

    def set_visible(self, series_key: str, visible: bool) -> None:
        """Show or hide the whole key, keeping its handles alive.

        The legend can show a hidden item again without recomputing it.
        """
        items = self._drawn.get(series_key, {})
        for kind in self._handlers:
            if kind in items:
                items[kind].item.setVisible(visible)

    def clear_all(self) -> None:
        """Remove everything including candles and volume."""
        self._remove_last_price()
        self._last_price = None
        # ax.reset() (set up by finplot on each axis) removes all items from
        # the scene and calls vb.reset() — which clears standalones, rois, and
        # datasrc. This is more thorough than calling removeItem individually
        # and prevents extension plots from one symbol bleeding onto another.
        self._price_panel.ax.reset()
        self._volume_panel.ax.reset()

        # Scene-level items, including axis price labels, survive ax.reset().
        for items in self._drawn.values():
            for handle in items.values():
                handle.remove()
        self._drawn.clear()
        self.scrub_orphan_markers(set())

        self._candle_plot = None
        self._volume_plot = None
        self._bar_index   = None
        self._bar_index_series_ref = None

    def active_series_keys(self) -> list[str]:
        """Return the drawn non-marker keys in primitive order, including companions."""
        return [
            key for kind in self._handlers if kind is not MarkerRender
            for key in self._active_keys(kind)
        ]

    def active_marker_keys(self) -> list[str]:
        return self._active_keys(MarkerRender)

    def _active_keys(self, kind: type[_RenderPrimitive]) -> list[str]:
        # Preserve each type's insertion order even when another item already
        # owns the logical key or a handler replaces an existing item.
        return [key for _, key in sorted(
            (items[kind].order, key) for key, items in self._drawn.items() if kind in items
        )]

    def price_viewbox(self) -> object:
        return self._price_panel.ax.vb

    def _viewport_axes(self) -> list[object]:
        axes = [self._price_panel.ax]
        axes.extend(
            slot.panel.ax
            for slot in self._extension_slots
            if slot.name is not None
        )
        return axes

    def update_marker(self, marker: MarkerRender) -> None:
        """Draw or update a marker on the main price panel."""
        x_value = _x_value_for_index(
            float(marker.x_index),
            self._bar_index,
            bool(self._price_panel.ax.vb.x_indexed),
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
            item.setPos(x_value, marker.y_value)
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
        item.setPos(x_value, marker.y_value)
        item.setZValue(marker.z)
        item.setVisible(marker.visible)
        item._simplechart_marker_key = marker.key
        self._price_panel.ax.addItem(item)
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
        return _x_value_for_index(
            index,
            self._bar_index,
            bool(self._price_panel.ax.vb.x_indexed),
        )


# ------------------------------------------------------------------
# Private helpers — candle colors and data formatting for finplot
# ------------------------------------------------------------------

def _validate_series_values(values: np.ndarray, bar_count: int | None) -> None:
    array = np.asarray(values)
    if array.ndim != 1 or (bar_count is not None and len(array) != bar_count):
        raise ValueError("Series must have one value per bar")
    if array.dtype.kind not in "biuf":
        raise TypeError("Series values must have a real numeric dtype")
    # Autoscale pads the span between extrema and finplot's crosshair adds
    # that span to the magnitude of the low. A panel can keep the input dtype.
    if array.dtype.kind == "f":
        largest = np.fmax.reduce(np.abs(array), initial=0.0)
        limit = min(float_info.max, float(np.finfo(array.dtype).max)) / 4
        if float(largest) > limit:
            raise ValueError("Series values exceed the range supported by finplot")


def _hollow_candle_colorfilter(
    item: fplt.CandlestickItem,
    datasrc: fplt.PandasDataSource,
    df: pd.DataFrame,
) -> Iterator[tuple[str, str, str, pd.DataFrame]]:
    if df.empty:
        return

    open_col, close_col = df.columns[1:3]
    index = df.index
    # Finplot's hilo aggregation strides the candle source's RangeIndex.
    if isinstance(index, pd.RangeIndex) and index.step > 1:
        opens = df[open_col].to_numpy()
        closes = df[close_col].to_numpy()
        previous_closes = np.concatenate((opens[:1], closes[:-1]))
    else:
        raw: pd.DataFrame = datasrc.df
        labels = index.to_numpy()
        opens = raw.loc[index, open_col].to_numpy()
        closes = raw.loc[index, close_col].to_numpy()
        previous_closes = raw.loc[(labels - 1).clip(min=0), close_col].to_numpy()
        previous_closes = np.where(labels == 0, opens, previous_closes)

    green = closes >= previous_closes
    hollow = closes >= opens
    groups = (
        ("bull", green & hollow),
        ("weak_bull", green & ~hollow),
        ("weak_bear", ~green & hollow),
        ("bear", ~green & ~hollow),
    )
    for group, mask in groups:
        shadow, frame, body = item.rowcolors(group)
        yield shadow, frame, body, df.loc[mask]


_HALF_DAY_MS = 43_200_000


def _bar_datetime_index(series: OHLCVSeries) -> pd.Index:
    """
    Return the UTC DatetimeIndex finplot uses as the source x-axis. Daily
    and weekly bars sit at 12:00 UTC of their displayed date.
    """
    timestamps_ms = series_arrays(series).timestamps_ms
    if series.timeframe in (Timeframe.DAILY, Timeframe.WEEKLY):
        dates = daily_bar_date(timestamps_ms, series.hours)
        timestamps_ms = dates.astype("datetime64[ms]").view("int64") + _HALF_DAY_MS
    return pd.DatetimeIndex(
        pd.to_datetime(timestamps_ms, unit="ms", utc=True),
        dtype="datetime64[ns, UTC]",
    )


def _series_to_candle_df(
    series: OHLCVSeries,
    *,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Build the DataFrame finplot expects for candlestick_ochl().
    Column order is OCHL — finplot's required convention.
    """
    arrays = series_arrays(series)
    return pd.DataFrame(
        {
            "open": arrays.open,
            "close": arrays.close,
            "high": arrays.high,
            "low": arrays.low,
        },
        index=_bar_datetime_index(series) if index is None else index,
    )


def _series_to_volume_df(
    series: OHLCVSeries,
    *,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Build the DataFrame finplot expects for volume_ocv().
    """
    arrays = series_arrays(series)
    return pd.DataFrame(
        {
            "open": arrays.open,
            "close": arrays.close,
            "volume": arrays.volume.astype(np.int64),
        },
        index=_bar_datetime_index(series) if index is None else index,
    )


def _x_value_for_index(
    index: float,
    bar_index: pd.DatetimeIndex | None,
    x_indexed: bool,
) -> float:
    if x_indexed or bar_index is None:
        return float(index)
    if len(bar_index) == 0:
        return float(index)

    lower_index = int(index)
    fraction = index - lower_index
    if 0 <= lower_index < len(bar_index):
        base = float(bar_index[lower_index].value)
        if lower_index + 1 < len(bar_index):
            step = float(bar_index[lower_index + 1].value) - base
            return base + (step * fraction)
        if lower_index > 0:
            step = base - float(bar_index[lower_index - 1].value)
            return base + (step * fraction)
        return base

    if lower_index >= len(bar_index) and len(bar_index) > 1:
        last = float(bar_index[-1].value)
        step = last - float(bar_index[-2].value)
        return last + (step * (index - (len(bar_index) - 1)))

    if lower_index < 0 and len(bar_index) > 1:
        first = float(bar_index[0].value)
        step = float(bar_index[1].value) - first
        return first + (step * index)

    return float(index)
