from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu

import app.controller as controller_module
from data import bar_sync
import tools.trend_line  # noqa: F401
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.state import ChartExtensionState
from data.provider.registry import ProviderRegistry
from data.cache import Cache
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
from simplechart.extensions import _registry
from simplechart.api import (
    ChartEvent,
    ChartExtension,
    ChartExtensionAction,
    ChartExtensionAddMode,
    ChartExtensionMutation,
    ChartExtensionRender,
    DragSession,
    HitTestResult,
    HorizontalLineRender,
    MarkerRender,
    PolylineRender,
    register_extension,
)

_FIRST = datetime(2026, 6, 1, 13, 30, tzinfo=UTC)
_EVENTS: list[tuple[str, str]] = []
# For each applied action: did the event's bar index and timestamp name the
# same bar of the series the action received?
_ACTION_EVENT_MATCHES_SERIES: list[bool] = []


class _CrossLoadTool(ChartExtension):
    """Draggable line with one context action; records which series each
    host call resolved against."""

    def name(self) -> str:
        return "test_cross_load_tool"

    def label(self) -> str:
        return "Test Cross Load Tool"

    def default_params(self) -> dict[str, Any]:
        return {}

    def add_mode(self) -> ChartExtensionAddMode:
        return ChartExtensionAddMode.TOOLBAR

    def history_lookback_days(self, params: dict[str, Any]) -> int | None:
        return 0

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, Any]:
        return {}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        return ChartExtensionRender(
            horizontal_lines=[
                HorizontalLineRender(
                    key="test_cross_load_line", y_value=100.0, label="Test",
                    color="#ffffff", line_width=1.0,
                )
            ]
        )

    def hit_test(
        self, series: OHLCVSeries, params: dict[str, Any], event: ChartEvent,
        visible_keys: set[str],
    ) -> HitTestResult | None:
        if event.button == "right" or "test_cross_load_line" not in visible_keys:
            return None
        return HitTestResult(self.name(), "test_cross_load_line")

    def finish_drag(
        self, series: OHLCVSeries, session: DragSession, event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        _EVENTS.append(("finish_drag", series.symbol))
        return None

    def cancel_drag(self, session: DragSession) -> ChartExtensionMutation | None:
        _EVENTS.append(("cancel_drag", ""))
        return None

    def context_actions(
        self, series: OHLCVSeries, params: dict[str, Any], event: ChartEvent,
    ) -> list[ChartExtensionAction]:
        return [ChartExtensionAction(self.name(), "record", "Record")]

    def apply_action(
        self, series: OHLCVSeries, params: dict[str, Any], action_key: str,
        event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        _EVENTS.append(("apply_action", series.symbol))
        assert event.bar_index is not None
        bar_ms = int(series.bars[event.bar_index].timestamp.timestamp() * 1000)
        _ACTION_EVENT_MATCHES_SERIES.append(bar_ms == event.timestamp_ms)
        return None



@pytest.fixture(autouse=True)
def _isolated_state() -> Iterator[None]:
    # The test tool's context action would appear in other tests' menus;
    # register it only for these tests.
    saved = _registry.snapshot()
    register_extension(_CrossLoadTool)
    _EVENTS.clear()
    _ACTION_EVENT_MATCHES_SERIES.clear()
    yield
    _EVENTS.clear()
    _ACTION_EVENT_MATCHES_SERIES.clear()
    _registry.restore(saved)


class _DragEvent:
    """The parts of a pyqtgraph MouseDragEvent the chart's drag patch reads,
    positioned at the centre of the price panel."""

    def __init__(
        self,
        viewbox: Any,
        finish: bool,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
        scene_pos: QPointF | None = None,
    ) -> None:
        self._scene_pos: QPointF = (
            QPointF(viewbox.sceneBoundingRect().center()) if scene_pos is None else scene_pos
        )
        self._local_pos: QPointF = QPointF(viewbox.mapFromScene(self._scene_pos))
        self._finish = finish
        self._modifiers = modifiers

    def button(self) -> Qt.MouseButton:
        return Qt.MouseButton.LeftButton

    def modifiers(self) -> Qt.KeyboardModifier:
        return self._modifiers

    def isStart(self) -> bool:
        return not self._finish

    def isFinish(self) -> bool:
        return self._finish

    def pos(self) -> QPointF:
        return self._local_pos

    def lastPos(self) -> QPointF:
        return self._local_pos

    def buttonDownPos(self, _button: object = None) -> QPointF:
        return self._local_pos

    def scenePos(self) -> QPointF:
        return self._scene_pos

    def accept(self) -> None:
        pass

    def ignore(self) -> None:
        pass


def _record_action(menu: QMenu) -> QAction:
    return next(action for action in menu.actions() if action.text() == "Record")


def _window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test"),
    )
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    monkeypatch.setattr(controller_module, "show_warning", lambda *_args: None)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    window.resize(1200, 800)
    window.show()
    qtbot.waitExposed(window)
    return window


def _series(symbol: str, count: int, base: float, first: datetime = _FIRST) -> OHLCVSeries:
    return OHLCVSeries(
        symbol,
        Timeframe.MIN5,
        [
            Bar(first + timedelta(minutes=5 * i), base, base + 1, base - 1, base + 0.5, 1_000)
            for i in range(count)
        ],
    )


def _start_load(window: MainWindow, symbol: str, timeframe: Timeframe = Timeframe.MIN5) -> None:
    """Begin a production load without dispatching the fetch worker."""
    window._single_pane._state.symbol = symbol
    window._single_pane._state.timeframe = timeframe
    window._single_pane._load()
    window._single_pane._chart_load_timer.stop()


def _deliver(window: MainWindow, series: OHLCVSeries) -> None:
    request = window._single_pane._load_state.current_request
    assert request is not None
    window._single_pane._on_chart_fetch_done(request, series)


def _display(window: MainWindow, series: OHLCVSeries) -> None:
    _start_load(window, series.symbol, series.timeframe)
    _deliver(window, series)


def _with_tool(window: MainWindow) -> None:
    window._single_pane._state.extensions.append(ChartExtensionState(name="test_cross_load_tool", params={}))
    window._single_pane._reload_extensions(draw_bars=False)


def test_trend_line_started_on_one_symbol_cannot_finish_on_another(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    window._single_pane._extensions.on_drawing_tool_selected("trend_line")
    window._single_pane._extensions.on_bar_clicked(5.0, 100.0, 1.0, 1.0)
    assert window._single_pane._extensions.drawing_session is not None

    _start_load(window, "SPY")
    assert window._single_pane._extensions.drawing_session is None
    _deliver(window, _series("SPY", 50, 600.0))
    window._single_pane._extensions.on_bar_clicked(7.0, 600.0, 1.0, 1.0)

    with Cache(str(tmp_path / "test.db"), registry=provider_registry) as cache:
        assert cache.get_extension_records("trend_line.drawings", "SPY") == []
        assert cache.get_extension_records("trend_line.drawings", "XBI") == []
    # The tool stays selected; the click on SPY started a fresh line.
    assert window._single_pane._extensions.active_drawing_tool == "trend_line"
    assert window._single_pane._extensions.drawing_session is not None


def test_timeframe_change_cancels_a_drawing_in_progress(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    window._single_pane._extensions.on_drawing_tool_selected("trend_line")
    window._single_pane._extensions.on_bar_clicked(5.0, 100.0, 1.0, 1.0)

    _start_load(window, "XBI", Timeframe.MIN15)

    assert window._single_pane._extensions.drawing_session is None
    assert window._single_pane._extensions.active_drawing_tool == "trend_line"


def test_reload_during_a_drag_cancels_it_and_the_release_writes_nothing(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 300, 100.0))
    _with_tool(window)
    interactions = window._single_pane._chart.interactions
    viewbox = interactions._price_ax.vb
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    assert interactions._drag_active

    # A symbol refresh reloads the same symbol while the mouse is held.
    _start_load(window, "XBI")
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    _deliver(window, _series("XBI", 500, 100.0))
    # The held mouse keeps moving over the new bars before release.
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=True))

    assert _EVENTS == [("cancel_drag", "")]
    assert not interactions._drag_active
    assert window._single_pane._extension_runtime._drag_session is None


    # The next gesture grabs and drags normally.
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=True))
    assert _EVENTS == [("cancel_drag", ""), ("finish_drag", "XBI")]


def test_right_click_while_a_new_symbol_loads_does_nothing(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    _with_tool(window)
    menus: list[QMenu] = []

    def choose_first(menu: QMenu, *_args: object) -> QAction | None:
        menus.append(menu)
        return _record_action(menu)

    monkeypatch.setattr(QMenu, "exec", choose_first)

    _start_load(window, "SPY")
    window._single_pane._extensions.on_bar_right_clicked(5.0, 100.0, 1.0, 1.0)

    assert menus == []
    assert _EVENTS == []


def test_context_action_is_dropped_when_a_load_starts_while_its_menu_is_open(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    _with_tool(window)

    def reload_then_choose(menu: QMenu, *_args: object) -> QAction | None:
        # QMenu.exec runs a nested event loop: a symbol refresh reload and its
        # result can both arrive before it returns, replacing the series the
        # click was resolved against.
        _display(window, _series("XBI", 80, 100.0))
        return _record_action(menu)

    monkeypatch.setattr(QMenu, "exec", reload_then_choose)

    window._single_pane._extensions.on_bar_right_clicked(5.0, 100.0, 1.0, 1.0)

    assert _EVENTS == []


def test_context_action_still_applies_when_the_same_load_merges_history(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _start_load(window, "XBI")
    request = window._single_pane._load_state.current_request
    assert request is not None
    window._single_pane._on_chart_recent_ready(
        request, _series("XBI", 50, 100.0, _FIRST + timedelta(minutes=5 * 30)),
    )
    _with_tool(window)

    def merge_then_choose(menu: QMenu, *_args: object) -> QAction | None:
        # The same load's full history, 30 bars older, arrives while the
        # menu is open.
        window._single_pane._on_chart_fetch_done(request, _series("XBI", 80, 100.0))
        return _record_action(menu)

    monkeypatch.setattr(QMenu, "exec", merge_then_choose)

    window._single_pane._extensions.on_bar_right_clicked(5.0, 100.0, 1.0, 1.0)

    assert _EVENTS == [("apply_action", "XBI")]
    # The action receives the series its event was resolved against.
    assert _ACTION_EVENT_MATCHES_SERIES == [True]


def test_drag_released_with_a_modifier_still_finishes(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 300, 100.0))
    _with_tool(window)
    interactions = window._single_pane._chart.interactions
    viewbox = interactions._price_ax.vb
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))

    viewbox.mouseDragEvent(
        _DragEvent(viewbox, finish=True, modifiers=Qt.KeyboardModifier.ShiftModifier)
    )

    assert _EVENTS == [("finish_drag", "XBI")]
    assert not interactions._drag_active


def test_cancelled_drag_released_with_a_modifier_does_not_block_the_next_drag(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 300, 100.0))
    _with_tool(window)
    interactions = window._single_pane._chart.interactions
    viewbox = interactions._price_ax.vb
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    assert interactions.cancel_drag()  # Escape while the mouse is held

    viewbox.mouseDragEvent(
        _DragEvent(viewbox, finish=True, modifiers=Qt.KeyboardModifier.ShiftModifier)
    )
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=False))
    viewbox.mouseDragEvent(_DragEvent(viewbox, finish=True))

    assert _EVENTS == [("cancel_drag", ""), ("finish_drag", "XBI")]


# ------------------------------------------------------------------
# Trend line measurement box: shown while drawing or dragging, gone after
# ------------------------------------------------------------------

_PX = (0.1, 0.02)


def _measure_items(window: MainWindow) -> list[Any]:
    plot = window._single_pane._chart.plot_manager
    drawn = [
        items[MarkerRender].item for key, items in plot._drawn.items()
        if key.endswith("__measure") and MarkerRender in items
    ]
    on_axis = [
        item for item in plot._price_panel.ax.items
        if str(getattr(item, "_simplechart_marker_key", "")).endswith("__measure")
    ]
    assert drawn == on_axis
    return drawn


def _assert_gone(window: MainWindow, item: Any) -> None:
    assert _measure_items(window) == []
    assert item.scene() is None


def _draw_preview(window: MainWindow) -> Any:
    window._single_pane._extensions.on_drawing_tool_selected("trend_line")
    window._single_pane._extensions.on_bar_clicked(5.0, 100.0, *_PX)
    window._single_pane._extensions.on_mouse_move(9.0, 102.0, *_PX)
    window._single_pane._extensions.flush_drawing_preview()
    [item] = _measure_items(window)
    return item


def test_measurement_box_shows_while_drawing_and_goes_on_commit(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))

    item = _draw_preview(window)

    assert item.textItem.toPlainText() == "0 days\n4 bars\n+2.00\n+2.00%\n∠68.20°"
    assert item.fill.color().name() == "#3b3e45"
    window._single_pane._extensions.on_bar_clicked(9.0, 102.0, *_PX)
    assert window._single_pane._extensions.drawing_session is None
    _assert_gone(window, item)


def test_escape_while_drawing_removes_the_measurement_box(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    item = _draw_preview(window)
    window._single_pane._extensions.on_mouse_move(11.0, 103.0, *_PX)  # queued, not yet drawn

    window._single_pane._extensions.on_cancel_shortcut()
    window._single_pane._extensions.flush_drawing_preview()

    _assert_gone(window, item)


@pytest.mark.parametrize("switch", ["symbol", "timeframe"])
def test_switching_chart_while_drawing_removes_the_measurement_box(
    switch: str, provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    item = _draw_preview(window)

    if switch == "symbol":
        _start_load(window, "SPY")
    else:
        _start_load(window, "XBI", Timeframe.MIN15)

    _assert_gone(window, item)


def _scene_at(window: MainWindow, x: float, y: float) -> QPointF:
    vb = window._single_pane._chart.interactions._price_ax.vb
    return QPointF(vb.mapViewToScene(QPointF(x, vb.yscale.invxform(y))))


@pytest.mark.parametrize("ending", ["finish", "escape"])
def test_measurement_box_shows_while_dragging_and_goes_after(
    ending: str, provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    window._single_pane._extensions.on_drawing_tool_selected("trend_line")
    window._single_pane._extensions.on_bar_clicked(5.0, 99.5, *_PX)
    window._single_pane._extensions.on_bar_clicked(9.0, 100.5, *_PX)
    [line_key] = [
        key for key, items in window._single_pane._chart.plot_manager._drawn.items()
        if PolylineRender in items
    ]
    vb = window._single_pane._chart.interactions._price_ax.vb

    # A real drag gesture: press on the end vertex, then move to bar 12.
    vb.mouseDragEvent(_DragEvent(vb, finish=False, scene_pos=_scene_at(window, 9.0, 100.5)))
    vb.mouseDragEvent(_DragEvent(vb, finish=False, scene_pos=_scene_at(window, 12.0, 100.8)))
    [item] = _measure_items(window)
    assert item.textItem.toPlainText().startswith("0 days\n7 bars\n")

    if ending == "finish":
        vb.mouseDragEvent(_DragEvent(vb, finish=True, scene_pos=_scene_at(window, 12.0, 100.8)))
        expected_x = [5.0, 12.0]
    else:
        window._single_pane._chart._cancel_drag()  # the chart's Esc handler
        vb.mouseDragEvent(_DragEvent(vb, finish=True, scene_pos=_scene_at(window, 12.0, 100.8)))
        expected_x = [5.0, 9.0]

    _assert_gone(window, item)
    assert not window._single_pane._chart.interactions._drag_active
    line = window._single_pane._chart.plot_manager._drawn[line_key][PolylineRender].item
    xs, _ys = line.getData()
    assert list(xs) == expected_x


def test_older_history_running_out_waits_for_the_drawing_to_end(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    request = window._single_pane._load_state.current_request
    assert request is not None
    item = _draw_preview(window)
    reloads: list[bool] = []
    production_reload = window._single_pane._reload_extensions

    def counting_reload(*args: Any, **kwargs: Any) -> None:
        reloads.append(True)
        production_reload(*args, **kwargs)

    monkeypatch.setattr(window._single_pane, "_reload_extensions", counting_reload)

    window._single_pane._on_older_history_done(request, None, bar_sync.OLDER_EXHAUSTED)

    # The preview survives: nothing reloads while the user is drawing.
    assert reloads == []
    assert _measure_items(window) == [item]
    # Ending the drawing runs the reload that was held back.
    window._single_pane._extensions.on_cancel_shortcut()
    assert reloads == [True]
    _assert_gone(window, item)


def test_older_history_running_out_reloads_at_once_when_idle(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    _display(window, _series("XBI", 50, 100.0))
    request = window._single_pane._load_state.current_request
    assert request is not None
    reloads: list[bool] = []
    monkeypatch.setattr(window._single_pane, "_reload_extensions", lambda *_a, **_k: reloads.append(True))

    window._single_pane._on_older_history_done(request, None, bar_sync.OLDER_EXHAUSTED)

    assert reloads == [True]
