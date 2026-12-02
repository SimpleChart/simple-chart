"""
chart/viewport.py

Viewport interaction patches for finplot.

finplot gives us most of what we need, but two parts of its default
behavior conflict with the desired chart UX:

1. FinViewBox.update_y_zoom() clamps the x-range to the loaded data plus
   a small right margin. That makes horizontal panning feel capped.
2. FinViewBox.mouseDragEvent() hard-codes x-only left-drag behavior and
   AxisItem forwards right-axis drags as plain y-pan instead of a price
   scale adjustment.

This module installs instance-level patches on the chart's viewboxes so
the price panel can pan freely in both axes, the volume and extension
panels stay x-only, dragging the price axis vertically rescales the
visible price range smoothly, and interactive chart tools can intercept
drags through a single drag-delegate hook.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, cast
from weakref import WeakKeyDictionary

import finplot as fplt
import pyqtgraph as pg
from PyQt6.QtCore import Qt

from chart.axis_format import (
    _x2local_t,
    axis_min_decimals,
    fmt_volume,
    install_time_label_conversion,
    patch_extension_axis_format,
    patch_price_axis_format,
    patch_volume_axis_format,
    patch_x_axis_format,
    refresh_price_axis_precision,
)
from chart.gestures import install_native_gesture_handler

__all__ = [
    "ViewportSnapshot",
    "ViewportState",
    "_x2local_t",
    "apply_interaction_modes",
    "fmt_volume",
    "install_extension_panel_behavior",
    "install_time_label_conversion",
    "install_viewport_behavior",
    "reset_viewports",
    "restore_viewports",
    "set_drag_delegate",
    "shift_viewports",
    "snapshot_viewports",
    "sync_x_axis_labels",
    "unlock_x_pan",
]

_AXIS_ZOOM_SENSITIVITY = 1.003
_MAX_Y_OVERSHOOT_RATIO = 0.25
_PAN_AXIS_LOCK_PIXELS = 4.0
_FREE_X_PAN_BARS = 1_000_000.0


class _PointLike(Protocol):
    def x(self) -> float: ...
    def y(self) -> float: ...


class _RectLike(Protocol):
    def left(self) -> float: ...
    def right(self) -> float: ...
    def top(self) -> float: ...
    def bottom(self) -> float: ...
    def width(self) -> float: ...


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


class _DataSourceLike(Protocol):
    init_x0: float
    init_x1: float
    xlen: int

    def hilo(self, x0: float, x1: float) -> tuple[object, object, float, float, int]: ...
    def update_init_x(self, init_steps: int) -> None: ...


class _YScaleLike(Protocol):
    scalef: float
    scaletype: str

    def xform(self, y: float) -> float: ...
    def invxform(self, y: float, verify: bool = False) -> float: ...


class _WindowStateLike(Protocol):
    _isMouseLeftDrag: bool


class _ViewBoxLike(Protocol):
    childGroup: object
    datasrc: _DataSourceLike | None
    datasrc_or_standalone: _DataSourceLike | None
    init_steps: int
    master_viewbox: object | None
    max_zoom_points_f: float
    state: dict[str, object]
    v_autozoom: bool
    v_zoom_baseline: float
    v_zoom_scale: float
    win: _WindowStateLike
    x_indexed: bool
    yscale: _YScaleLike

    def mapToView(self, _point: _PointLike) -> _PointLike: ...
    def mapSceneToView(self, _point: object) -> _PointLike: ...
    def linkedView(self, axis: int) -> object | None: ...
    def mouseDragEvent(self, event: _DragEventLike, axis: int | None = None) -> None: ...
    def translateBy(self, t: object | None = None, x: float | None = None, y: float | None = None) -> None: ...
    def _resetTarget(self) -> None: ...
    def setMouseEnabled(self, x: bool | None = None, y: bool | None = None) -> None: ...
    def set_range(self, x0: float | None, y0: float, x1: float | None, y1: float) -> bool | None: ...
    def targetRect(self) -> _RectLike: ...
    def update_y_zoom(self, x0: float | None = None, x1: float | None = None) -> bool | None: ...
    def viewRect(self) -> _RectLike: ...


type DragDelegate = Callable[[object, int | None], bool]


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


def snapshot_viewports(axes: list[object]) -> ViewportSnapshot:
    states: list[ViewportState] = []
    for axis in axes:
        viewbox = cast(_ViewBoxLike, getattr(axis, "vb"))
        target_rect = viewbox.targetRect()
        datasrc = viewbox.datasrc_or_standalone
        init_x0 = float(datasrc.init_x0) if datasrc is not None else None
        init_x1 = float(datasrc.init_x1) if datasrc is not None else None
        states.append(
            ViewportState(
                viewbox=viewbox,
                left=float(target_rect.left()),
                right=float(target_rect.right()),
                top=float(target_rect.top()),
                bottom=float(target_rect.bottom()),
                v_autozoom=bool(viewbox.v_autozoom),
                init_x0=init_x0,
                init_x1=init_x1,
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
        viewbox = cast(_ViewBoxLike, state.viewbox)
        datasrc = viewbox.datasrc_or_standalone
        if (
            datasrc is not None
            and state.init_x0 is not None
            and state.init_x1 is not None
        ):
            datasrc.init_x0 = state.init_x0
            datasrc.init_x1 = state.init_x1
        # Re-widen xLimits before restoring: finplot tightens xLimits back to
        # the data extent whenever a panel datasrc refreshes, which would
        # clamp a panned view with right-side whitespace.
        _force_x_limits(viewbox)
        viewbox.set_range(state.left, state.top, state.right, state.bottom)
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
    """
    Patch an extension panel viewbox to follow the price panel's x-range
    and auto-scale its own y-range.
    """
    panel_vb = cast(_ViewBoxLike, getattr(panel_ax, "vb"))
    price_vb = cast(_ViewBoxLike, getattr(price_ax, "vb"))

    panel_vb.master_viewbox = price_vb
    panel_vb.setMouseEnabled(x=True, y=False)
    panel_vb.setXLink(price_vb)  # type: ignore[attr-defined]
    _patch_update_y_zoom(panel_vb)
    _patch_mouse_drag(panel_vb, allow_vertical_pan=False)
    patch_x_axis_format(panel_ax)
    patch_extension_axis_format(panel_ax)


def install_viewport_behavior(price_ax: object, volume_ax: object) -> None:
    """
    Patch the chart viewboxes for free x+y panning on price, x-only panning
    on volume, and smooth right-axis vertical price-scale dragging.
    """
    price_vb = cast(_ViewBoxLike, getattr(price_ax, "vb"))
    volume_vb = cast(_ViewBoxLike, getattr(volume_ax, "vb"))

    apply_interaction_modes(price_ax, volume_ax)
    volume_vb.master_viewbox = price_vb
    patch_x_axis_format(price_ax)
    patch_x_axis_format(volume_ax)
    patch_price_axis_format(price_ax)
    patch_volume_axis_format(volume_ax)

    _patch_update_y_zoom(price_vb)
    _patch_update_y_zoom(volume_vb)

    install_native_gesture_handler(
        price_vb,
        pan_axis_lock_pixels=_PAN_AXIS_LOCK_PIXELS,
        translate_by_pixels=lambda dx, dy, axis: _translate_by_pixels(price_vb, dx, dy, axis=axis),
        force_x_limits=lambda: _force_x_limits(price_vb),
        persist_x_range=lambda: _persist_current_x_range(price_vb),
    )
    _patch_mouse_drag(price_vb, allow_vertical_pan=True)
    _patch_mouse_drag(volume_vb, allow_vertical_pan=False)


def apply_interaction_modes(price_ax: object, volume_ax: object) -> None:
    """Reapply the intended mouse interaction modes after finplot resets."""
    price_vb = cast(_ViewBoxLike, getattr(price_ax, "vb"))
    volume_vb = cast(_ViewBoxLike, getattr(volume_ax, "vb"))
    price_vb.setMouseEnabled(x=True, y=True)
    volume_vb.setMouseEnabled(x=True, y=False)


def reset_viewports(price_ax: object, volume_ax: object) -> None:
    """Restore the chart to its default x/y viewport."""
    _reset_viewbox(cast(_ViewBoxLike, getattr(price_ax, "vb")))
    _reset_viewbox(cast(_ViewBoxLike, getattr(volume_ax, "vb")))


def unlock_x_pan(ax: object) -> None:
    """Widen the axis x-limits so the viewport can pan freely past the data."""
    viewbox = cast(_ViewBoxLike, getattr(ax, "vb"))
    datasrc = viewbox.datasrc_or_standalone
    if datasrc is None:
        return
    x_min = -_FREE_X_PAN_BARS
    x_max = datasrc.xlen + _FREE_X_PAN_BARS
    ax.setLimits(xMin=x_min, xMax=x_max)  # type: ignore[attr-defined]
    _force_x_limits(viewbox, x_min=x_min, x_max=x_max)


def _translate_by_pixels(
    viewbox: _ViewBoxLike,
    pixel_x: float,
    pixel_y: float,
    *,
    axis: int | None,
) -> None:
    delta = pg.Point(pixel_x, pixel_y) * -1
    transform = getattr(viewbox.childGroup, "transform")()
    inverse_transform = pg.functions.invertQTransform(transform)
    transformed_delta = inverse_transform.map(delta) - inverse_transform.map(pg.Point(0.0, 0.0))

    _force_x_limits(viewbox)
    viewbox._resetTarget()
    x_shift = transformed_delta.x() if axis in (None, 0) else None
    y_shift = transformed_delta.y() if axis in (None, 1) else None

    if x_shift is not None or y_shift is not None:
        viewbox.translateBy(x=x_shift, y=y_shift)
        viewbox.sigRangeChangedManually.emit(viewbox.state["mouseEnabled"])  # type: ignore[attr-defined]


def _translate_drag(
    viewbox: _ViewBoxLike,
    event: _DragEventLike,
    *,
    axis: int | None,
) -> None:
    pos = event.pos()
    last_pos = event.lastPos()
    _translate_by_pixels(viewbox, pos.x() - last_pos.x(), pos.y() - last_pos.y(), axis=axis)


def _patch_mouse_drag(viewbox: _ViewBoxLike, *, allow_vertical_pan: bool) -> None:
    original_mouse_drag = cast(Callable[[_DragEventLike, int | None], None], viewbox.mouseDragEvent)

    def _mouse_drag_event(
        self: _ViewBoxLike,
        event: _DragEventLike,
        axis: int | None = None,
    ) -> None:
        if self.master_viewbox is not None:
            master = cast(_ViewBoxLike, self.master_viewbox)
            forwarded_axis = 0 if not allow_vertical_pan else axis
            master.mouseDragEvent(event, forwarded_axis)
            return

        delegate = _DRAG_DELEGATES.get(self)
        if delegate is not None and delegate(event, axis):
            return

        if self.datasrc is None:
            return

        no_modifier_drag = event.modifiers() == Qt.KeyboardModifier.NoModifier
        is_left_drag = event.button() == Qt.MouseButton.LeftButton

        if is_left_drag and no_modifier_drag and axis == 1 and allow_vertical_pan:
            _scale_from_price_axis_drag(self, event)
            return

        if is_left_drag and no_modifier_drag:
            if allow_vertical_pan:
                drag_axis = _pan_drag_axis(self, event, axis)
                _translate_drag(self, event, axis=drag_axis)
                if event.isFinish():
                    locked_axis = _PAN_AXIS_STATES.pop(self, None)
                    _persist_current_x_range(self)
                    self.win._isMouseLeftDrag = False
                    finished_axis = locked_axis if locked_axis is not None else drag_axis
                    if finished_axis != 1:
                        self.refresh_all_y_zoom()  # type: ignore[attr-defined]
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

        original_mouse_drag(event, axis)

    viewbox.mouseDragEvent = types.MethodType(_mouse_drag_event, viewbox)  # type: ignore[method-assign]


def _pan_drag_axis(
    viewbox: _ViewBoxLike,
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


def _patch_update_y_zoom(viewbox: _ViewBoxLike) -> None:
    def _update_y_zoom(
        self: _ViewBoxLike,
        x0: float | None = None,
        x1: float | None = None,
    ) -> bool | None:
        datasrc = self.datasrc_or_standalone
        if datasrc is None:
            return None

        target_rect = self.targetRect()
        left = target_rect.left() if x0 is None else x0
        right = target_rect.right() if x1 is None else x1
        if right - left <= 1:
            return None

        visible_left, visible_right = _visible_data_window(left, right, datasrc.xlen)
        view_rect = self.viewRect()

        hi = view_rect.bottom()
        lo = view_rect.top()
        count = 0

        if visible_right > visible_left:
            _, _, hi, lo, count = datasrc.hilo(visible_left, visible_right)
            if not _is_finite_range(hi, lo):
                hi = view_rect.bottom()
                lo = view_rect.top()
                count = 0

        min_len = int((fplt.max_zoom_points - 0.5) * self.max_zoom_points_f + 0.51)
        if count > 0 and (right - left) < view_rect.width() and count < min_len:
            return None

        if not self.v_autozoom or count == 0:
            hi = self.yscale.xform(view_rect.bottom())
            lo = self.yscale.xform(view_rect.top())

        if self.yscale.scaletype == "log":
            lo = 0.05 * self.yscale.scalef if lo < 0 else max(1e-100, lo)
            ratio = min((hi / lo) ** (1.0 / self.v_zoom_scale), 1e200)
            base = (hi * lo) ** self.v_zoom_baseline
            y0 = base / (ratio ** self.v_zoom_baseline)
            y1 = base * (ratio ** (1.0 - self.v_zoom_baseline))
        else:
            span = max((hi - lo) / self.v_zoom_scale, 2e-7)
            base = (hi + lo) * self.v_zoom_baseline
            y0 = base - span * self.v_zoom_baseline
            y1 = base + span * (1.0 - self.v_zoom_baseline)

        if not self.x_indexed:
            left, right = cast(tuple[float, float], fplt._xminmax(datasrc, x_indexed=False, extra_margin=0))

        _force_x_limits(self)
        return self.set_range(left, y0, right, y1)

    viewbox.update_y_zoom = types.MethodType(_update_y_zoom, viewbox)  # type: ignore[method-assign]


def _force_x_limits(
    viewbox: _ViewBoxLike,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
) -> None:
    datasrc = viewbox.datasrc_or_standalone
    if datasrc is None:
        return

    limits = viewbox.state.get("limits")
    if not isinstance(limits, dict):
        return

    if x_min is None:
        x_min = -_FREE_X_PAN_BARS
    if x_max is None:
        x_max = datasrc.xlen + _FREE_X_PAN_BARS

    limits["xLimits"] = [x_min, x_max]


def _scale_from_price_axis_drag(viewbox: _ViewBoxLike, event: _DragEventLike) -> None:
    current_rect = viewbox.viewRect()
    current_span = current_rect.bottom() - current_rect.top()
    if current_span <= 0:
        event.accept()
        return

    state = _AXIS_ZOOM_STATES.get(viewbox)
    if state is None:
        anchor_view = viewbox.mapSceneToView(event.scenePos())
        baseline = (anchor_view.y() - current_rect.top()) / current_span
        state = _AxisZoomState(
            baseline=min(max(baseline, 0.0), 1.0),
            min_decimals=axis_min_decimals(viewbox),
            start_screen_y=event.screenPos().y(),
            start_low=current_rect.top(),
            start_high=current_rect.bottom(),
        )
        _AXIS_ZOOM_STATES[viewbox] = state

    dy_total = event.screenPos().y() - state.start_screen_y
    viewbox.v_autozoom = False
    zoom_factor = _AXIS_ZOOM_SENSITIVITY ** dy_total

    start_span = max(state.start_high - state.start_low, 2e-7)
    new_span = start_span / zoom_factor

    target_rect = viewbox.targetRect()
    left, right = target_rect.left(), target_rect.right()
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


def _reset_viewbox(viewbox: _ViewBoxLike) -> None:
    datasrc = viewbox.datasrc_or_standalone
    if datasrc is None:
        return

    _AXIS_ZOOM_STATES.pop(viewbox, None)
    datasrc.update_init_x(viewbox.init_steps)
    viewbox.v_autozoom = True
    viewbox.v_zoom_baseline = 0.5
    viewbox.v_zoom_scale = 1.0 - fplt.y_pad
    viewbox.update_y_zoom(datasrc.init_x0, datasrc.init_x1)


def _persist_current_x_range(viewbox: _ViewBoxLike) -> None:
    left, right = _current_target_x_range(viewbox)
    for target in _linked_x_viewboxes(viewbox):
        datasrc = target.datasrc_or_standalone
        if datasrc is None:
            continue
        datasrc.init_x0 = left
        datasrc.init_x1 = right


def _current_target_x_range(viewbox: _ViewBoxLike) -> tuple[float, float]:
    target_range = viewbox.state.get("targetRange")
    if isinstance(target_range, list) and len(target_range) >= 1:
        x_range = target_range[0]
        if isinstance(x_range, list) and len(x_range) == 2:
            left, right = x_range[0], x_range[1]
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return float(left), float(right)

    rect = viewbox.targetRect()
    return rect.left(), rect.right()


def _linked_x_viewboxes(viewbox: _ViewBoxLike) -> list[_ViewBoxLike]:
    linked: list[_ViewBoxLike] = [viewbox]
    window_axes = getattr(viewbox.win, "axs", [])
    for axis in window_axes:
        candidate = cast(_ViewBoxLike, getattr(axis, "vb"))
        if candidate is viewbox:
            continue
        if candidate.linkedView(0) is viewbox or viewbox.linkedView(0) is candidate:
            linked.append(candidate)
    return linked


def _data_y_bounds_for_window(viewbox: _ViewBoxLike, left: float, right: float) -> tuple[float | None, float | None]:
    """Return visible data bounds in view coordinates for the axis drag."""
    datasrc = viewbox.datasrc_or_standalone
    if datasrc is None:
        return None, None

    visible_left, visible_right = _visible_data_window(left, right, datasrc.xlen)
    if visible_right <= visible_left:
        return None, None

    _, _, high, low, count = datasrc.hilo(visible_left, visible_right)
    if count <= 0 or not _is_finite_range(high, low):
        return None, None
    yscale = viewbox.yscale
    return yscale.invxform(low, verify=True), yscale.invxform(high, verify=True)


def _visible_data_window(left: float, right: float, xlen: int) -> tuple[float, float]:
    min_x = -fplt.side_margin
    max_x = xlen + fplt.right_margin_candles - fplt.side_margin
    return max(left, min_x), min(right, max_x)


def _is_finite_range(high: float, low: float) -> bool:
    return math.isfinite(high) and math.isfinite(low) and high > low


def _drag_delta(event: _DragEventLike) -> _PointLike:
    return _DragDelta(
        _x=event.pos().x() - event.buttonDownPos().x(),
        _y=event.pos().y() - event.buttonDownPos().y(),
    )
