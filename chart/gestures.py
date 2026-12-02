"""
chart/gestures.py

Native trackpad pan and pinch-zoom event filtering for the price viewbox.

Batches high-frequency OS gesture deltas into one viewport update per
~16ms frame and locks pan gestures to the dominant axis once past the
pixel threshold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from PyQt6.QtCore import QEvent, QObject, QTimer
from PyQt6.QtGui import QNativeGestureEvent


_NATIVE_GESTURE_FRAME_MS = 16
_NATIVE_ZOOM_SENSITIVITY = 0.8


class _PointLike(Protocol):
    def x(self) -> float: ...
    def y(self) -> float: ...


class _RectLike(Protocol):
    def left(self) -> float: ...
    def right(self) -> float: ...
    def top(self) -> float: ...
    def bottom(self) -> float: ...


class _WindowStateLike(Protocol):
    _isMouseLeftDrag: bool


class _GestureViewBoxLike(Protocol):
    v_autozoom: bool
    win: _WindowStateLike

    def mapSceneToView(self, _point: object) -> _PointLike: ...
    def set_range(self, x0: float | None, y0: float, x1: float | None, y1: float) -> bool | None: ...
    def targetRect(self) -> _RectLike: ...


@dataclass(frozen=True, slots=True)
class _Point2D:
    _x: float
    _y: float

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y


class _NativeGestureHandler(QObject):
    def __init__(
        self,
        master: QObject,
        viewbox: _GestureViewBoxLike,
        *,
        pan_axis_lock_pixels: float,
        translate_by_pixels: Callable[[float, float, int | None], None],
        force_x_limits: Callable[[], None],
        persist_x_range: Callable[[], None],
    ) -> None:
        super().__init__(master)
        self._master = master
        self._viewbox = viewbox
        self._pan_axis_lock_pixels = pan_axis_lock_pixels
        self._translate_by_pixels = translate_by_pixels
        self._force_x_limits = force_x_limits
        self._persist_x_range = persist_x_range
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._flush_pending)
        self._active = False
        self._pending_pan_x = 0.0
        self._pending_pan_y = 0.0
        self._pending_zoom = 0.0
        self._pending_center: _PointLike | None = None
        self._total_pan_x = 0.0
        self._total_pan_y = 0.0
        self._pan_axis: int | None = None

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        if event is None or event.type() != QEvent.Type.NativeGesture:
            return super().eventFilter(watched, event)
        if not isinstance(event, QNativeGestureEvent):
            return super().eventFilter(watched, event)

        gesture_name = _enum_name(event.gestureType())
        if gesture_name == "BeginNativeGesture":
            self._begin()
            event.accept()
            return True
        if gesture_name == "EndNativeGesture":
            self._finish()
            event.accept()
            return True
        if gesture_name == "PanNativeGesture":
            delta = event.delta()
            self._pending_pan_x += delta.x()
            self._pending_pan_y += delta.y()
            self._total_pan_x += delta.x()
            self._total_pan_y += delta.y()
            self._pending_center = self._event_center(event)
            self._schedule_flush()
            event.accept()
            return True
        if gesture_name == "ZoomNativeGesture":
            self._pending_zoom += event.value()
            self._pending_center = self._event_center(event)
            self._schedule_flush()
            event.accept()
            return True
        if gesture_name == "RotateNativeGesture":
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _begin(self) -> None:
        self._active = True
        self._pending_pan_x = 0.0
        self._pending_pan_y = 0.0
        self._pending_zoom = 0.0
        self._pending_center = None
        self._total_pan_x = 0.0
        self._total_pan_y = 0.0
        self._pan_axis = None
        self._viewbox.win._isMouseLeftDrag = True

    def _finish(self) -> None:
        self._flush_pending()
        self._persist_x_range()
        if self._pan_axis == 1:
            self._viewbox.v_autozoom = False
        self._viewbox.win._isMouseLeftDrag = False
        self._active = False

    def _schedule_flush(self) -> None:
        if not self._active:
            self._begin()
        if not self._timer.isActive():
            self._timer.start(_NATIVE_GESTURE_FRAME_MS)

    def _flush_pending(self) -> None:
        pan_x = self._pending_pan_x
        pan_y = self._pending_pan_y
        zoom = self._pending_zoom
        center = self._pending_center
        self._pending_pan_x = 0.0
        self._pending_pan_y = 0.0
        self._pending_zoom = 0.0
        self._pending_center = None

        if pan_x != 0.0 or pan_y != 0.0:
            axis = self._native_pan_axis()
            if axis is not None:
                self._translate_by_pixels(pan_x, pan_y, axis)
        if zoom != 0.0:
            self._zoom_by_delta(zoom, center)

    def _zoom_by_delta(self, zoom_delta: float, center: _PointLike | None) -> None:
        scale = _native_zoom_scale(zoom_delta)
        target = self._viewbox.targetRect()
        if center is None:
            center = _Point2D(
                _x=(target.left() + target.right()) / 2.0,
                _y=(target.top() + target.bottom()) / 2.0,
            )
        x0 = center.x() + (target.left() - center.x()) * scale
        x1 = center.x() + (target.right() - center.x()) * scale
        if x1 - x0 <= 1:
            return
        self._force_x_limits()
        self._viewbox.set_range(x0, target.top(), x1, target.bottom())

    def _native_pan_axis(self) -> int | None:
        if self._pan_axis is not None:
            return self._pan_axis
        if max(abs(self._total_pan_x), abs(self._total_pan_y)) < self._pan_axis_lock_pixels:
            return None
        self._pan_axis = 0 if abs(self._total_pan_x) >= abs(self._total_pan_y) else 1
        return self._pan_axis

    def _event_center(self, event: QNativeGestureEvent) -> _PointLike:
        map_to_scene = getattr(self._master, "mapToScene", None)
        if callable(map_to_scene):
            position = event.position()
            to_point = getattr(position, "toPoint", None)
            scene_pos = map_to_scene(to_point() if callable(to_point) else position)
            return self._viewbox.mapSceneToView(scene_pos)

        target = self._viewbox.targetRect()
        return _Point2D(
            _x=(target.left() + target.right()) / 2.0,
            _y=(target.top() + target.bottom()) / 2.0,
        )


def install_native_gesture_handler(
    viewbox: _GestureViewBoxLike,
    *,
    pan_axis_lock_pixels: float,
    translate_by_pixels: Callable[[float, float, int | None], None],
    force_x_limits: Callable[[], None],
    persist_x_range: Callable[[], None],
) -> None:
    master = viewbox.win
    if not isinstance(master, QObject) or getattr(master, "_simplechart_native_gesture_handler", None) is not None:
        return
    handler = _NativeGestureHandler(
        master,
        viewbox,
        pan_axis_lock_pixels=pan_axis_lock_pixels,
        translate_by_pixels=translate_by_pixels,
        force_x_limits=force_x_limits,
        persist_x_range=persist_x_range,
    )
    master.installEventFilter(handler)
    master._simplechart_native_gesture_handler = handler  # type: ignore[attr-defined]


def _native_zoom_scale(zoom_delta: float) -> float:
    amount = abs(zoom_delta) * _NATIVE_ZOOM_SENSITIVITY
    if zoom_delta > 0:
        return max(0.2, 1.0 / (1.0 + amount))
    return min(5.0, 1.0 + amount)


def _enum_name(value: object) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)
