"""
chart/viewport.py

Native pyqtgraph ViewBox subclass (`ChartViewBox`) and viewport snapshot /
restore / reset helpers.

A cleanly typed `pg.ViewBox` subclass that natively handles:
  - Free axis-locked x+y panning on the price panel and x-only panning on
    volume and extension panels
  - Smooth vertical price-axis drag scaling
  - Unclamped mouse-wheel horizontal zoom and Ctrl+wheel vertical zoom
  - Trackpad pinch-zoom and two-finger pan via `chart/gestures.py`
  - Interactive tool drag interception via `set_drag_delegate`
  - Linear and logarithmic Y auto-zoom with linked panel synchronization
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, cast
from weakref import WeakKeyDictionary

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt

from chart._items import YScale
from chart.axis_format import (
    axis_min_decimals,
    fmt_volume,
    refresh_price_axis_precision,
)
from chart.gestures import install_native_gesture_handler

__all__ = [
    "ChartViewBox",
    "ViewportSnapshot",
    "ViewportState",
    "YScale",
    "apply_interaction_modes",
    "fmt_volume",
    "install_extension_panel_behavior",
    "install_viewport_behavior",
    "reset_viewports",
    "restore_viewports",
    "set_drag_delegate",
    "set_y_scale",
    "shift_viewports",
    "snapshot_viewports",
    "sync_x_axis_labels",
    "unlock_x_pan",
]

_SIDE_MARGIN = 0.5
_RIGHT_MARGIN_BARS = 5.0
_Y_PAD = 0.2
_MIN_ZOOM_POINTS = 10
_AXIS_ZOOM_SENSITIVITY = 1.003
_MAX_Y_OVERSHOOT_RATIO = 0.25
_PAN_AXIS_LOCK_PIXELS = 4.0
_FREE_X_PAN_BARS = 1_000_000.0
_DEFAULT_WHEEL_SCALE_FACTOR = -1.0 / 8.0


class _PointLike(Protocol):
    def x(self) -> float: ...
    def y(self) -> float: ...


class _DragEventLike(Protocol):
    def accept(self) -> None: ...
    def button(self) -> Qt.MouseButton: ...
    def buttonDownPos(self, button: Qt.MouseButton | None = None) -> _PointLike: ...
    def isFinish(self) -> bool: ...
    def lastPos(self) -> _PointLike: ...
    def modifiers(self) -> Qt.KeyboardModifier: ...
    def pos(self) -> _PointLike: ...
    def scenePos(self) -> _PointLike: ...
    def screenPos(self) -> _PointLike: ...


type DragDelegate = Callable[[object, int | None], bool]
type YBoundsFn = Callable[[float, float], tuple[float, float, int]]
type GlobalYBoundsFn = Callable[[], tuple[float, float] | None]


@dataclass(frozen=True, slots=True)
class _AxisZoomState:
    baseline: float
    min_decimals: int
    start_screen_y: float
    start_low: float
    start_high: float


@dataclass(frozen=True, slots=True)
class _DragDelta:
    _x: float
    _y: float

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y


@dataclass(frozen=True)
class ViewportState:
    viewbox: object
    left: float
    right: float
    top: float
    bottom: float
    v_autozoom: bool
    init_x0: float | None
    init_x1: float | None


@dataclass(frozen=True)
class ViewportSnapshot:
    states: list[ViewportState]


_AXIS_ZOOM_STATES: WeakKeyDictionary[object, _AxisZoomState] = WeakKeyDictionary()
_PAN_AXIS_STATES: WeakKeyDictionary[object, int] = WeakKeyDictionary()
_DRAG_DELEGATES: WeakKeyDictionary[object, DragDelegate] = WeakKeyDictionary()


def set_drag_delegate(viewbox: object, delegate: DragDelegate | None) -> None:
    """Register or clear an interactive drag handler consulted before viewport pan."""
    if delegate is None:
        _DRAG_DELEGATES.pop(viewbox, None)
    else:
        _DRAG_DELEGATES[viewbox] = delegate


class ChartViewBox(pg.ViewBox):  # type: ignore[misc]
    """Custom pyqtgraph ViewBox owning all chart pan, zoom, and y-scale behavior."""

    def __init__(
        self,
        win: Any,
        *,
        init_steps: int = 200,
        allow_vertical_pan: bool = True,
        y_pad: float = _Y_PAD,
    ) -> None:
        super().__init__(enableMenu=False)
        self.win = win
        self.init_steps = init_steps
        self.allow_vertical_pan = allow_vertical_pan
        self._default_y_pad = y_pad
        self.master_viewbox: ChartViewBox | None = None
        self.v_autozoom = True
        self.v_zoom_baseline = 0.5
        self.v_zoom_scale = 1.0 - y_pad
        self.yscale: YScale = YScale()
        self.x_indexed = True
        self.bar_count = 0
        self.init_x0: float = -_SIDE_MARGIN
        self.init_x1: float = float(init_steps) + _RIGHT_MARGIN_BARS - _SIDE_MARGIN
        self.y_min = math.nan
        self.y_max = math.nan
        self._updating_linked = False
        self._y_sources: dict[object, YBoundsFn] = {}
        self._global_y_sources: dict[object, GlobalYBoundsFn] = {}
        self._yscale_listeners: list[Callable[[], None]] = []
        self.state["wheelScaleFactor"] = _DEFAULT_WHEEL_SCALE_FACTOR
        self.setMouseEnabled(x=True, y=allow_vertical_pan)
        self.disableAutoRange()

    def suggestPadding(self, axis: int) -> float:
        return 0.0

    def add_yscale_listener(self, callback: Callable[[], None]) -> None:
        self._yscale_listeners.append(callback)

    def register_y_source(
        self,
        owner: object,
        window_bounds: YBoundsFn,
        global_bounds: GlobalYBoundsFn,
    ) -> None:
        self._y_sources[owner] = window_bounds
        self._global_y_sources[owner] = global_bounds
        self._recompute_global_y()

    def unregister_y_source(self, owner: object) -> None:
        self._y_sources.pop(owner, None)
        self._global_y_sources.pop(owner, None)
        self._recompute_global_y()

    def _recompute_global_y(self) -> None:
        low = math.inf
        high = -math.inf
        for fn in self._global_y_sources.values():
            bounds = fn()
            if bounds is None:
                continue
            lo, hi = bounds
            if math.isfinite(lo) and lo < low:
                low = lo
            if math.isfinite(hi) and hi > high:
                high = hi
        if math.isfinite(low) and math.isfinite(high):
            self.y_min = low
            self.y_max = high
        else:
            self.y_min = math.nan
            self.y_max = math.nan

    def set_bar_count(self, count: int) -> None:
        self.bar_count = max(0, int(count))
        self.update_init_x()
        _force_x_limits(self)

    def update_init_x(self, init_steps: int | None = None) -> None:
        steps = self.init_steps if init_steps is None else init_steps
        x1 = float(self.bar_count) + _RIGHT_MARGIN_BARS - _SIDE_MARGIN
        x0 = max(-_SIDE_MARGIN, float(self.bar_count - steps) - _SIDE_MARGIN)
        self.init_x0 = x0
        self.init_x1 = x1

    def hilo(self, x0: float, x1: float) -> tuple[float, float, int]:
        low = math.inf
        high = -math.inf
        count = 0
        for fn in self._y_sources.values():
            lo, hi, n = fn(x0, x1)
            if n <= 0 or not (math.isfinite(lo) and math.isfinite(hi)):
                continue
            if lo < low:
                low = lo
            if hi > high:
                high = hi
            if n > count:
                count = n
        if count <= 0 or not (math.isfinite(low) and math.isfinite(high)):
            return math.nan, math.nan, 0
        return low, high, count

    def set_yscale(self, yscale: YScale) -> None:
        if yscale == self.yscale:
            return
        self.yscale = yscale
        parent = self.parent()
        if parent is not None:
            right_axis = parent.axes.get("right", {}).get("item")
            set_axis_scale = getattr(right_axis, "set_yscale", None)
            if callable(set_axis_scale):
                set_axis_scale(yscale)
        for listener in list(self._yscale_listeners):
            listener()

    def reset(self) -> None:
        _AXIS_ZOOM_STATES.pop(self, None)
        _PAN_AXIS_STATES.pop(self, None)
        self._y_sources.clear()
        self._global_y_sources.clear()
        self.bar_count = 0
        self.y_min = math.nan
        self.y_max = math.nan
        self.v_autozoom = True
        self.v_zoom_baseline = 0.5
        self.v_zoom_scale = 1.0 - self._default_y_pad
        self.x_indexed = True
        self.set_yscale(YScale())
        self.update_init_x()

    def set_range(
        self,
        x0: float | None,
        y0: float,
        x1: float | None,
        y1: float,
    ) -> bool | None:
        if x0 is None or x1 is None:
            tr = self.targetRect()
            x0 = float(tr.left())
            x1 = float(tr.right())
        if not (math.isfinite(y0) and math.isfinite(y1)):
            return None
        _y0 = self.yscale.invxform(y0, verify=True)
        _y1 = self.yscale.invxform(y1, verify=True)
        if not (math.isfinite(_y0) and math.isfinite(_y1)):
            return None
        _force_x_limits(self)
        self.setRange(QRectF(QPointF(x0, _y0), QPointF(x1, _y1)), padding=0)
        return True

    def update_y_zoom(
        self,
        x0: float | None = None,
        x1: float | None = None,
    ) -> bool | None:
        if self.bar_count <= 0 and not self._y_sources:
            return None

        target_rect = self.targetRect()
        left = float(target_rect.left()) if x0 is None else x0
        right = float(target_rect.right()) if x1 is None else x1
        if right - left <= 1.0:
            return None

        visible_left, visible_right = _visible_data_window(left, right, self.bar_count)
        view_rect = self.viewRect()

        lo = float(view_rect.top())
        hi = float(view_rect.bottom())
        count = 0

        if visible_right > visible_left:
            lo, hi, count = self.hilo(visible_left, visible_right)
            if not _is_finite_range(hi, lo):
                lo = float(view_rect.top())
                hi = float(view_rect.bottom())
                count = 0

        if count > 0 and (right - left) < float(view_rect.width()) and count < _MIN_ZOOM_POINTS:
            return None

        if not self.v_autozoom or count == 0:
            hi = self.yscale.xform(float(view_rect.bottom()))
            lo = self.yscale.xform(float(view_rect.top()))

        if self.yscale.scaletype == "log":
            lo = 0.05 * self.yscale.scalef if lo <= 0 else max(1e-100, lo)
            hi = max(hi, lo * 1.0001)
            ratio = min((hi / lo) ** (1.0 / self.v_zoom_scale), 1e200)
            base = (hi * lo) ** self.v_zoom_baseline
            y0 = base / (ratio ** self.v_zoom_baseline)
            y1 = base * (ratio ** (1.0 - self.v_zoom_baseline))
        else:
            span = max((hi - lo) / self.v_zoom_scale, 2e-7)
            base = (hi + lo) * self.v_zoom_baseline
            y0 = base - span * self.v_zoom_baseline
            y1 = base + span * (1.0 - self.v_zoom_baseline)

        return self.set_range(left, y0, right, y1)

    def refresh_all_y_zoom(self) -> None:
        """Update Y zoom on this viewbox and all X-linked sibling panels."""
        self.update_y_zoom()
        tr = self.targetRect()
        left, right = float(tr.left()), float(tr.right())
        for sibling in _linked_x_viewboxes(self):
            if sibling is self:
                continue
            sibling.update_y_zoom(left, right)

    def zoom_rect(self, vr: QRectF, scale_fact: float, center: _PointLike) -> None:
        if self.bar_count <= 0:
            return
        x0 = center.x() + (float(vr.left()) - center.x()) * scale_fact
        x1 = center.x() + (float(vr.right()) - center.x()) * scale_fact
        self.update_y_zoom(x0, x1)

    def wheelEvent(self, ev: Any, axis: int | None = None) -> None:
        if self.master_viewbox is not None:
            self.master_viewbox.wheelEvent(ev, axis=axis)
            return
        if self.bar_count <= 0:
            ev.accept()
            return
        wheel_scale = float(self.state.get("wheelScaleFactor", _DEFAULT_WHEEL_SCALE_FACTOR))
        if ev.modifiers() == Qt.KeyboardModifier.ControlModifier:
            scale_fact = 1.0
            self.v_zoom_scale /= 1.02 ** (ev.delta() * wheel_scale)
            self.v_zoom_scale = min(max(self.v_zoom_scale, 0.05), 10.0)
        else:
            scale_fact = 1.02 ** (ev.delta() * wheel_scale)
        vr = self.targetRect()
        center = self.mapSceneToView(ev.scenePos())
        width = float(vr.width())
        if width > 0:
            pct_x = (float(center.x()) - float(vr.left())) / width
            if pct_x < 0.05:
                center = QPointF(float(vr.left()), float(center.y()))
            elif pct_x > 0.95:
                center = QPointF(float(vr.right()), float(center.y()))
        self.zoom_rect(vr, scale_fact, center)
        ev.accept()

    def mouseDragEvent(self, ev: Any, axis: int | None = None) -> None:
        event = cast(_DragEventLike, ev)
        if self.master_viewbox is not None:
            forwarded_axis = 0 if not self.allow_vertical_pan else axis
            self.master_viewbox.mouseDragEvent(event, forwarded_axis)
            return

        delegate = _DRAG_DELEGATES.get(self)
        if delegate is not None and delegate(event, axis):
            return

        if self.bar_count <= 0:
            return

        no_modifier_drag = event.modifiers() == Qt.KeyboardModifier.NoModifier
        is_left_drag = event.button() == Qt.MouseButton.LeftButton

        if is_left_drag:
            if no_modifier_drag and axis == 1 and self.allow_vertical_pan:
                _scale_from_price_axis_drag(self, event)
                return

            if no_modifier_drag:
                if self.allow_vertical_pan:
                    drag_axis = _pan_drag_axis(self, event, axis)
                    _translate_drag(self, event, axis=drag_axis)
                    if event.isFinish():
                        locked_axis = _PAN_AXIS_STATES.pop(self, None)
                        _persist_current_x_range(self)
                        self.win._isMouseLeftDrag = False
                        finished_axis = locked_axis if locked_axis is not None else drag_axis
                        if finished_axis != 1:
                            self.refresh_all_y_zoom()
                        else:
                            self.v_autozoom = False
                    else:
                        self.win._isMouseLeftDrag = True
                    event.accept()
                    return

                _translate_drag(self, event, axis=0)
                if event.isFinish():
                    _persist_current_x_range(self)
                    self.win._isMouseLeftDrag = False
                else:
                    self.win._isMouseLeftDrag = True
                event.accept()
                return

            if event.isFinish():
                _PAN_AXIS_STATES.pop(self, None)
                self.win._isMouseLeftDrag = False
            event.accept()
            return

        super().mouseDragEvent(ev, axis=axis)

    def linkedViewChanged(self, view: Any, axis: int) -> None:
        super().linkedViewChanged(view, axis)
        if axis != 0 or self._updating_linked or not isinstance(view, ChartViewBox):
            return
        if self.bar_count <= 0 and not self._y_sources:
            return
        self._updating_linked = True
        try:
            vr = view.targetRect()
            self.update_y_zoom(float(vr.left()), float(vr.right()))
        finally:
            self._updating_linked = False


def set_y_scale(scaletype: Literal["linear", "log"], ax: object) -> None:
    """Switch an axis between linear and logarithmic y-scaling."""
    vb = cast(ChartViewBox, getattr(ax, "vb"))
    vb.set_yscale(YScale(scaletype, vb.yscale.scalef))
    vb.update_y_zoom()


def snapshot_viewports(axes: list[object]) -> ViewportSnapshot:
    states: list[ViewportState] = []
    for axis in axes:
        viewbox = cast(ChartViewBox, getattr(axis, "vb"))
        target_rect = viewbox.targetRect()
        states.append(
            ViewportState(
                viewbox=viewbox,
                left=float(target_rect.left()),
                right=float(target_rect.right()),
                top=float(target_rect.top()),
                bottom=float(target_rect.bottom()),
                v_autozoom=bool(viewbox.v_autozoom),
                init_x0=float(viewbox.init_x0) if viewbox.bar_count > 0 else None,
                init_x1=float(viewbox.init_x1) if viewbox.bar_count > 0 else None,
            )
        )
    return ViewportSnapshot(states=states)


def shift_viewports(snapshot: ViewportSnapshot, x_shift: float) -> ViewportSnapshot:
    """Move a snapshot right by x_shift bars, e.g. after older bars are prepended."""
    return ViewportSnapshot(
        states=[
            replace(
                state,
                left=state.left + x_shift,
                right=state.right + x_shift,
                init_x0=None if state.init_x0 is None else state.init_x0 + x_shift,
                init_x1=None if state.init_x1 is None else state.init_x1 + x_shift,
            )
            for state in snapshot.states
        ]
    )


def restore_viewports(snapshot: ViewportSnapshot) -> None:
    for state in snapshot.states:
        viewbox = cast(ChartViewBox, state.viewbox)
        if state.init_x0 is not None and state.init_x1 is not None:
            viewbox.init_x0 = state.init_x0
            viewbox.init_x1 = state.init_x1
        _force_x_limits(viewbox)
        viewbox.setRange(
            QRectF(QPointF(state.left, state.top), QPointF(state.right, state.bottom)),
            padding=0,
        )
        viewbox.v_autozoom = state.v_autozoom


def sync_x_axis_labels(axes: list[object]) -> None:
    """Enable x-axis labels on the bottommost visible panel; hide on all others."""
    bottom_ax: object | None = None
    for ax in reversed(axes):
        if getattr(ax, "isVisible", lambda: False)():
            bottom_ax = ax
            break
    for ax in axes:
        set_visible_fn = getattr(ax, "set_visible", None)
        if callable(set_visible_fn):
            set_visible_fn(xaxis=(ax is bottom_ax))


def install_extension_panel_behavior(panel_ax: object, price_ax: object) -> None:
    """Link an extension panel viewbox to the price panel's x-range."""
    panel_vb = cast(ChartViewBox, getattr(panel_ax, "vb"))
    price_vb = cast(ChartViewBox, getattr(price_ax, "vb"))
    panel_vb.master_viewbox = price_vb
    panel_vb.allow_vertical_pan = False
    panel_vb.setMouseEnabled(x=True, y=False)
    panel_vb.setXLink(price_vb)


def install_viewport_behavior(price_ax: object, volume_ax: object) -> None:
    """Link volume to price and install native trackpad gestures on the price panel."""
    price_vb = cast(ChartViewBox, getattr(price_ax, "vb"))
    volume_vb = cast(ChartViewBox, getattr(volume_ax, "vb"))

    apply_interaction_modes(price_ax, volume_ax)
    volume_vb.master_viewbox = price_vb
    volume_vb.setXLink(price_vb)

    install_native_gesture_handler(
        price_vb,
        pan_axis_lock_pixels=_PAN_AXIS_LOCK_PIXELS,
        translate_by_pixels=lambda dx, dy, axis: _translate_by_pixels(price_vb, dx, dy, axis=axis),
        force_x_limits=lambda: _force_x_limits(price_vb),
        persist_x_range=lambda: _persist_current_x_range(price_vb),
    )


def apply_interaction_modes(price_ax: object, volume_ax: object) -> None:
    """Ensure mouse interaction modes on price (x+y) and volume (x-only)."""
    price_vb = cast(ChartViewBox, getattr(price_ax, "vb"))
    volume_vb = cast(ChartViewBox, getattr(volume_ax, "vb"))
    price_vb.setMouseEnabled(x=True, y=True)
    volume_vb.setMouseEnabled(x=True, y=False)


def reset_viewports(price_ax: object, volume_ax: object) -> None:
    """Restore the chart to its default x/y viewport."""
    price_vb = cast(ChartViewBox, getattr(price_ax, "vb"))
    volume_vb = cast(ChartViewBox, getattr(volume_ax, "vb"))
    _reset_viewbox(price_vb)
    _reset_viewbox(volume_vb)
    for sibling in _linked_x_viewboxes(price_vb):
        if sibling not in (price_vb, volume_vb):
            _reset_viewbox(sibling)


def unlock_x_pan(ax: object) -> None:
    """Widen the axis x-limits so the viewport can pan and zoom freely past the data."""
    viewbox = cast(ChartViewBox, getattr(ax, "vb"))
    x_min = -_FREE_X_PAN_BARS
    x_max = float(viewbox.bar_count) + _FREE_X_PAN_BARS
    ax.setLimits(xMin=x_min, xMax=x_max)  # type: ignore[attr-defined]
    _force_x_limits(viewbox, x_min=x_min, x_max=x_max)


def _translate_by_pixels(
    viewbox: ChartViewBox,
    pixel_x: float,
    pixel_y: float,
    *,
    axis: int | None,
) -> None:
    delta = pg.Point(pixel_x, pixel_y) * -1
    transform = viewbox.childGroup.transform()
    inverse_transform = pg.functions.invertQTransform(transform)
    transformed_delta = inverse_transform.map(delta) - inverse_transform.map(pg.Point(0.0, 0.0))

    _force_x_limits(viewbox)
    viewbox._resetTarget()
    x_shift = float(transformed_delta.x()) if axis in (None, 0) else None
    y_shift = float(transformed_delta.y()) if axis in (None, 1) else None

    if x_shift is not None or y_shift is not None:
        viewbox.translateBy(x=x_shift, y=y_shift)
        viewbox.sigRangeChangedManually.emit(viewbox.state["mouseEnabled"])


def _translate_drag(
    viewbox: ChartViewBox,
    event: _DragEventLike,
    *,
    axis: int | None,
) -> None:
    pos = event.pos()
    last_pos = event.lastPos()
    _translate_by_pixels(viewbox, pos.x() - last_pos.x(), pos.y() - last_pos.y(), axis=axis)


def _pan_drag_axis(
    viewbox: ChartViewBox,
    event: _DragEventLike,
    axis: int | None,
) -> int | None:
    if axis is not None:
        return axis
    locked_axis = _PAN_AXIS_STATES.get(viewbox)
    if locked_axis is not None:
        return locked_axis

    drag = _drag_delta(event)
    dx = abs(drag.x())
    dy = abs(drag.y())
    if max(dx, dy) < _PAN_AXIS_LOCK_PIXELS:
        return 0

    locked_axis = 0 if dx >= dy else 1
    _PAN_AXIS_STATES[viewbox] = locked_axis
    return locked_axis


def _force_x_limits(
    viewbox: ChartViewBox,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> None:
    limits = viewbox.state.get("limits")
    if not isinstance(limits, dict):
        return
    if x_min is None:
        x_min = -_FREE_X_PAN_BARS
    if x_max is None:
        x_max = float(viewbox.bar_count) + _FREE_X_PAN_BARS
    limits["xLimits"] = [x_min, x_max]


def _scale_from_price_axis_drag(viewbox: ChartViewBox, event: _DragEventLike) -> None:
    current_rect = viewbox.viewRect()
    current_span = float(current_rect.bottom()) - float(current_rect.top())
    if current_span <= 0:
        event.accept()
        return

    state = _AXIS_ZOOM_STATES.get(viewbox)
    if state is None:
        anchor_view = viewbox.mapSceneToView(event.scenePos())
        baseline = (float(anchor_view.y()) - float(current_rect.top())) / current_span
        state = _AxisZoomState(
            baseline=min(max(baseline, 0.0), 1.0),
            min_decimals=axis_min_decimals(viewbox),
            start_screen_y=event.screenPos().y(),
            start_low=float(current_rect.top()),
            start_high=float(current_rect.bottom()),
        )
        _AXIS_ZOOM_STATES[viewbox] = state

    dy_total = event.screenPos().y() - state.start_screen_y
    viewbox.v_autozoom = False
    zoom_factor = _AXIS_ZOOM_SENSITIVITY ** dy_total

    start_span = max(state.start_high - state.start_low, 2e-7)
    new_span = start_span / zoom_factor

    target_rect = viewbox.targetRect()
    left, right = float(target_rect.left()), float(target_rect.right())
    data_low, data_high = _data_y_bounds_for_window(viewbox, left, right)

    min_visible_low: float | None = None
    max_visible_high: float | None = None
    if data_high is not None and data_low is not None:
        span = data_high - data_low
        upper_padding = max(abs(data_high) * _MAX_Y_OVERSHOOT_RATIO, span * _MAX_Y_OVERSHOOT_RATIO)
        lower_padding = max(abs(data_low) * _MAX_Y_OVERSHOOT_RATIO, span * _MAX_Y_OVERSHOOT_RATIO)
        min_visible_low = data_low - lower_padding
        max_visible_high = data_high + upper_padding
        max_span = max(span, max_visible_high - min_visible_low)
        new_span = min(max(new_span, 2e-7), max_span)

    anchor_value = state.start_low + state.baseline * start_span
    new_low = anchor_value - state.baseline * new_span
    new_high = anchor_value + (1.0 - state.baseline) * new_span

    if min_visible_low is not None and max_visible_high is not None:
        new_low = max(new_low, min_visible_low)
        new_high = min(new_high, max_visible_high)
        if new_high <= new_low:
            new_low = min_visible_low
            new_high = max_visible_high

    yscale = viewbox.yscale
    viewbox.set_range(left, yscale.xform(new_low), right, yscale.xform(new_high))
    refresh_price_axis_precision(viewbox, zooming_in=(dy_total > 0), min_decimals=state.min_decimals)

    if event.isFinish():
        _AXIS_ZOOM_STATES.pop(viewbox, None)
        viewbox.win._isMouseLeftDrag = False
    else:
        viewbox.win._isMouseLeftDrag = True

    event.accept()


def _reset_viewbox(viewbox: ChartViewBox) -> None:
    if viewbox.bar_count <= 0 and not viewbox._y_sources:
        return
    _AXIS_ZOOM_STATES.pop(viewbox, None)
    viewbox.update_init_x()
    viewbox.v_autozoom = True
    viewbox.v_zoom_baseline = 0.5
    viewbox.v_zoom_scale = 1.0 - viewbox._default_y_pad
    viewbox.update_y_zoom(viewbox.init_x0, viewbox.init_x1)


def _persist_current_x_range(viewbox: ChartViewBox) -> None:
    left, right = _current_target_x_range(viewbox)
    for target in _linked_x_viewboxes(viewbox):
        target.init_x0 = left
        target.init_x1 = right


def _current_target_x_range(viewbox: ChartViewBox) -> tuple[float, float]:
    target_range = viewbox.state.get("targetRange")
    if isinstance(target_range, list) and len(target_range) >= 1:
        x_range = target_range[0]
        if isinstance(x_range, list) and len(x_range) == 2:
            left, right = x_range[0], x_range[1]
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return float(left), float(right)

    rect = viewbox.targetRect()
    return float(rect.left()), float(rect.right())


def _linked_x_viewboxes(viewbox: ChartViewBox) -> list[ChartViewBox]:
    linked: list[ChartViewBox] = [viewbox]
    window_axes = getattr(viewbox.win, "axs", [])
    for axis in window_axes:
        candidate = getattr(axis, "vb", None)
        if not isinstance(candidate, ChartViewBox) or candidate is viewbox:
            continue
        if candidate.linkedView(0) is viewbox or viewbox.linkedView(0) is candidate:
            linked.append(candidate)
    return linked


def _data_y_bounds_for_window(
    viewbox: ChartViewBox,
    left: float,
    right: float,
) -> tuple[float | None, float | None]:
    """Return visible data bounds in view coordinates for the axis drag."""
    visible_left, visible_right = _visible_data_window(left, right, viewbox.bar_count)
    if visible_right <= visible_left:
        return None, None

    low, high, count = viewbox.hilo(visible_left, visible_right)
    if count <= 0 or not _is_finite_range(high, low):
        return None, None
    yscale = viewbox.yscale
    return yscale.invxform(low, verify=True), yscale.invxform(high, verify=True)


def _visible_data_window(left: float, right: float, xlen: int) -> tuple[float, float]:
    min_x = -_SIDE_MARGIN
    max_x = float(xlen) + _RIGHT_MARGIN_BARS - _SIDE_MARGIN
    return max(left, min_x), min(right, max_x)


def _is_finite_range(high: float, low: float) -> bool:
    return math.isfinite(high) and math.isfinite(low) and high > low


def _drag_delta(event: _DragEventLike) -> _PointLike:
    return _DragDelta(
        _x=event.pos().x() - event.buttonDownPos().x(),
        _y=event.pos().y() - event.buttonDownPos().y(),
    )
