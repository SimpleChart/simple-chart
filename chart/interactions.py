"""
chart/interactions.py

Mouse event handling for the chart.

Translates raw pyqtgraph/Qt scene clicks, pointer moves, and extension-item
drags into chart-coordinate callbacks for the controller. The chart layer
never imports the controller.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import Qt

from chart.viewport import set_drag_delegate


type CoordCallback = Callable[[float, float, float, float], None]
type DragStartCallback = Callable[[float, float, float, float], bool]


class ChartInteractions:
    """
    Connects chart mouse events to application-level callbacks.

    Callbacks receive chart coordinates (bar index, price) and view pixel
    sizes (data units per pixel x/y). Extension drags plug into the price
    viewbox through viewport.set_drag_delegate.
    """

    def __init__(self, price_ax: Any, master: Any) -> None:
        self._price_ax: Any = price_ax
        self._master: Any = master
        self._bar_clicked_cb: CoordCallback | None = None
        self._bar_right_clicked_cb: CoordCallback | None = None
        self._drag_start_cb: DragStartCallback | None = None
        self._drag_move_cb: CoordCallback | None = None
        self._drag_finish_cb: CoordCallback | None = None
        self._drag_cancel_cb: Callable[[], None] | None = None
        self._mouse_move_cb: CoordCallback | None = None
        self._drag_active = False
        # Set when a drag is cancelled while the mouse is still held; the
        # rest of that gesture pans instead of grabbing an item again.
        self._gesture_cancelled = False
        self._connect()
        set_drag_delegate(self._price_ax.vb, self._handle_drag_event)

    def on_bar_clicked(self, callback: CoordCallback) -> None:
        """Register a handler for left-click on a bar."""
        self._bar_clicked_cb = callback

    def on_bar_right_clicked(self, callback: CoordCallback) -> None:
        """Register a handler for right-click on a bar."""
        self._bar_right_clicked_cb = callback

    def on_drag_start(self, callback: DragStartCallback) -> None:
        self._drag_start_cb = callback

    def on_drag_move(self, callback: CoordCallback) -> None:
        self._drag_move_cb = callback

    def on_drag_finish(self, callback: CoordCallback) -> None:
        self._drag_finish_cb = callback

    def on_drag_cancel(self, callback: Callable[[], None]) -> None:
        self._drag_cancel_cb = callback

    def on_mouse_move(self, callback: CoordCallback) -> None:
        self._mouse_move_cb = callback

    def cancel_drag(self) -> bool:
        if not self._drag_active:
            return False
        self._drag_active = False
        self._gesture_cancelled = True
        if self._drag_cancel_cb is not None:
            self._drag_cancel_cb()
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """
        Attach to master.scene() signals; unlike ax.vb.scene(), the
        GraphicsLayoutWidget's scene exists immediately at construction.
        """
        scene = self._master.scene()
        scene.sigMouseClicked.connect(self._on_scene_clicked)
        scene.sigMouseMoved.connect(self._on_scene_mouse_moved)

    def _handle_drag_event(self, event_obj: object, _axis: int | None) -> bool:
        """Return True if this event was consumed by an extension drag."""
        event: Any = event_obj
        viewbox = self._price_ax.vb

        # Before the button check: the release may carry a modifier the
        # press did not, and it still ends the cancelled gesture.
        if self._gesture_cancelled:
            if event.isFinish():
                self._gesture_cancelled = False
            return False

        if event.button() != Qt.MouseButton.LeftButton:
            return False

        # An active drag owns every move and its release, whatever modifier
        # the user presses mid-gesture; the modifier gate applies only to
        # starting a drag.
        if self._drag_active:
            if event.isFinish():
                if self._scene_pos_in_price_panel(event) and self._drag_finish_cb is not None:
                    self._dispatch_view_pos(self._drag_finish_cb, event.pos())
                else:
                    self.cancel_drag()
                self._gesture_cancelled = False
                self._drag_active = False
                event.accept()
                return True

            if self._scene_pos_in_price_panel(event):
                if self._drag_move_cb is not None:
                    self._dispatch_view_pos(self._drag_move_cb, event.pos())
            else:
                self.cancel_drag()
            event.accept()
            return True

        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False

        if event.isFinish():
            return False

        if self._drag_start_cb is not None and self._button_down_in_price_panel(event):
            if self._try_start_extension_drag(viewbox, event):
                self._drag_active = True
                if self._drag_move_cb is not None:
                    self._dispatch_view_pos(self._drag_move_cb, event.pos())
                event.accept()
                return True

        return False

    def _dispatch_view_pos(self, callback: CoordCallback, local_pos: object) -> None:
        x, y = self._price_ax.vb.map_local_to_data(local_pos)
        px_x, px_y = self._view_pixel_size()
        callback(x, y, px_x, px_y)

    def _try_start_extension_drag(self, viewbox: Any, event: Any) -> bool:
        if self._drag_start_cb is None:
            return False
        px_x, px_y = self._view_pixel_size()
        start_x, start_y = viewbox.map_local_to_data(event.buttonDownPos())
        if self._drag_start_cb(start_x, start_y, px_x, px_y):
            return True
        curr_x, curr_y = viewbox.map_local_to_data(event.pos())
        return self._drag_start_cb(curr_x, curr_y, px_x, px_y)

    def _view_pixel_size(self) -> tuple[float, float]:
        """Return (data-units-per-pixel-x, data-units-per-pixel-y) from the price viewbox."""
        px_x, px_y = self._price_ax.vb.data_pixel_size()
        return float(px_x), float(px_y)

    def _scene_pos_in_price_panel(self, event: Any) -> bool:
        return bool(self._price_ax.vb.sceneBoundingRect().contains(event.scenePos()))

    def _button_down_in_price_panel(self, event: Any) -> bool:
        vb = self._price_ax.vb
        return bool(vb.sceneBoundingRect().contains(vb.mapToScene(event.buttonDownPos())))

    def _on_scene_clicked(self, event: Any) -> None:
        x, y = self._price_ax.vb.map_scene_to_data(event.scenePos())
        px_x, px_y = self._view_pixel_size()
        button = event.button()
        if button == Qt.MouseButton.LeftButton:
            if self._bar_clicked_cb is not None:
                self._bar_clicked_cb(x, y, px_x, px_y)
        elif button == Qt.MouseButton.RightButton:
            if self._bar_right_clicked_cb is not None:
                self._bar_right_clicked_cb(x, y, px_x, px_y)

    def _on_scene_mouse_moved(self, scene_pos: object) -> None:
        if self._mouse_move_cb is None:
            return
        vb = self._price_ax.vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        x, y = vb.map_scene_to_data(scene_pos)
        px_x, px_y = self._view_pixel_size()
        self._mouse_move_cb(x, y, px_x, px_y)
