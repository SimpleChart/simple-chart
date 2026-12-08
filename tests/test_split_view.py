from __future__ import annotations

import threading
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

import app.controller as controller_module
import app.provider_session as provider_session_module
import indicators.avwap  # noqa: F401
import indicators.five_day_marker  # noqa: F401
from indicators.rsi import RSIIndicator
from app.chart_load_state import ChartLoadPhase
from app.controller import MainWindow
from app.dialogs import GoToDateDialog
from app.state import ChartExtensionState
from app.symbol_bar import SymbolBar
from app.theme import app_stylesheet, load_themes
from app.timeframe_bar import TimeframeBar
from chart.window import ChartWidget
from data.aggregator import Aggregator
from data.models import Bar, Level1Quote, MarketSnapshot, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
from data.provider.registry import ProviderRegistry
from indicators.avwap.models import avwap_anchor_key
from providers.yahoo import PROVIDER as YAHOO
from simplechart.api import ChartExtensionMutation

_ET = ZoneInfo("America/New_York")


class _SplitTestProvider(DataProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[str, Timeframe]] = []
        self._lock = threading.Lock()
        self.gate_symbol: str | None = None
        self.gate = threading.Event()
        self.gated = threading.Event()

    def trading_hours(self, symbol: str) -> Any:
        return YAHOO.trading_hours(symbol)

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.calls.append((symbol, timeframe))
        if self.gate_symbol == symbol:
            self.gated.set()
            assert self.gate.wait(10)
        out: list[Bar] = []
        if timeframe == Timeframe.DAILY:
            day = (end - timedelta(days=1)).astimezone(UTC).date()
            days: list[date] = []
            while len(days) < 80:
                if day.weekday() < 5:
                    ts = datetime.combine(day, time(0, 0), tzinfo=UTC)
                    if start <= ts < end:
                        days.append(day)
                    elif ts < start:
                        break
                day -= timedelta(days=1)
            for i, d in enumerate(reversed(days)):
                price = 100.0 + (i % 20) * 0.5
                out.append(Bar(datetime.combine(d, time(0, 0), tzinfo=UTC), price, price + 1.5, price - 1.0, price + 0.4, 2_000))
            return out
        if timeframe == Timeframe.WEEKLY:
            day = end.astimezone(UTC).date()
            day -= timedelta(days=day.weekday())
            mondays: list[date] = []
            while len(mondays) < 60:
                ts = datetime.combine(day, time(0, 0), tzinfo=UTC)
                if start <= ts < end:
                    mondays.append(day)
                elif ts < start:
                    break
                day -= timedelta(days=7)
            for i, d in enumerate(reversed(mondays)):
                price = 100.0 + (i % 20) * 0.5
                out.append(Bar(datetime.combine(d, time(0, 0), tzinfo=UTC), price, price + 1.5, price - 1.0, price + 0.4, 2_000))
            return out
        minutes = timeframe.minutes or 5
        day = end.astimezone(_ET).date()
        sessions: list[date] = []
        while len(sessions) < 8:
            if day.weekday() < 5:
                sessions.append(day)
            day -= timedelta(days=1)
        idx = 0
        for d in reversed(sessions):
            cursor = datetime.combine(d, time(9, 30), tzinfo=_ET)
            close = datetime.combine(d, time(16, 0), tzinfo=_ET)
            while cursor < close:
                ts = cursor.astimezone(UTC)
                if start <= ts < end:
                    price = 100.0 + (idx % 20) * 0.5
                    out.append(Bar(ts, price, price + 1.5, price - 1.0, price + 0.4, 2_000))
                    idx += 1
                cursor += timedelta(minutes=minutes)
        return out

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def earliest_history_start(self, timeframe: Timeframe, end: datetime) -> datetime | None:
        return end - timedelta(days=55) if timeframe.is_intraday else None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]


def _make_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: _SplitTestProvider | None = None,
) -> tuple[MainWindow, _SplitTestProvider]:
    source = provider or _SplitTestProvider()
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test"),
    )
    monkeypatch.setattr(
        provider_session_module,
        "provider_availability_by_name",
        lambda connections, _access, _registry: {
            conn.provider_name: ProviderAvailability(True, None) for conn in connections
        },
    )
    monkeypatch.setattr(
        ProviderRegistry,
        "create_provider",
        staticmethod(lambda _conn, _store: source),
    )
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [])
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", lambda _self, _sym: None)
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, msg: (_ for _ in ()).throw(
            AssertionError(f"Unexpected warning dialog: {title}: {msg}")
        ),
    )
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    window = MainWindow(str(tmp_path / "split.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    _wait_settled(qtbot, window)
    return window, source


def _wait_settled(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(
        lambda: (
            not window._data_workers_busy()
            and all(
                pane._load_state.phase is ChartLoadPhase.SETTLED
                and pane._load_state.pending_request is None
                and not pane._chart_load_timer.isActive()
                for pane in window._active_panes()
            )
        ),
        timeout=10_000,
    )


def test_timeframe_bar_and_symbol_bar_toggle_button(qtbot: QtBot) -> None:
    full = TimeframeBar(compact=False)
    compact = TimeframeBar(compact=True)
    qtbot.addWidget(full)
    qtbot.addWidget(compact)

    assert full._tf_buttons[Timeframe.DAILY].objectName() == "timeframeButton"
    assert compact._tf_buttons[Timeframe.DAILY].objectName() == "timeframeButton"
    assert full._tf_buttons[Timeframe.DAILY].width() == 40
    assert compact._tf_buttons[Timeframe.DAILY].width() == 32

    emitted: list[Timeframe] = []
    compact.timeframe_changed.connect(emitted.append)
    # Re-clicking the active timeframe does nothing and keeps it checked.
    compact._tf_buttons[Timeframe.DAILY].click()
    assert emitted == []
    assert compact._tf_buttons[Timeframe.DAILY].isChecked()
    # Clicking a different timeframe emits once.
    compact._tf_buttons[Timeframe.MIN30].click()
    assert emitted == [Timeframe.MIN30]
    assert compact._tf_buttons[Timeframe.MIN30].isChecked()
    assert not compact._tf_buttons[Timeframe.DAILY].isChecked()
    # Programmatic set_timeframe updates without emitting.
    compact.set_timeframe(Timeframe.WEEKLY)
    assert emitted == [Timeframe.MIN30]
    assert compact._tf_buttons[Timeframe.WEEKLY].isChecked()
    # Stock-only timeframes toggle independently.
    compact.set_stock_timeframes_enabled(False)
    assert not compact._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not compact._tf_buttons[Timeframe.MIN65].isEnabled()
    assert compact._tf_buttons[Timeframe.MIN39].toolTip()

    # SymbolBar embeds full TimeframeBar and split-view toggle immediately left of Settings.
    bar = SymbolBar(Mock(spec=Aggregator))
    qtbot.addWidget(bar)
    bar.show()
    qtbot.waitExposed(bar)

    split_btn = bar.findChild(QToolButton, "splitViewButton")
    settings_btn = bar.findChild(QToolButton, "applicationSettingsButton")
    assert split_btn is not None and settings_btn is not None
    assert split_btn.isCheckable()
    assert not split_btn.isChecked()
    assert split_btn.size().width() == 24 and split_btn.size().height() == 24
    assert split_btn.iconSize().width() == 16 and split_btn.iconSize().height() == 16
    assert not split_btn.icon().isNull()
    assert split_btn.toolTip() == "Split view: off"
    assert split_btn.geometry().right() < settings_btn.geometry().left()

    toggled: list[bool] = []
    bar.split_view_toggled.connect(toggled.append)
    qtbot.mouseClick(split_btn, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    assert split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: on"
    assert toggled == [True]

    # set_split_view_checked updates state and tooltip without emitting.
    bar.set_split_view_checked(False)
    assert not split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: off"
    assert toggled == [True]

    # set_timeframes_visible hides/shows only the timeframe buttons.
    bar.set_timeframes_visible(False)
    assert not bar._tf_buttons[Timeframe.DAILY].isVisible()
    bar.set_timeframes_visible(True)
    assert bar._tf_buttons[Timeframe.DAILY].isVisible()

    bar.hide()
    QApplication.processEvents()


def test_toggle_split_view_lazy_creation_theme_settings_defaults_and_splitter(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window.resize(1400, 800)
    window.show()
    qtbot.waitExposed(window)

    split_btn = window._symbol_bar.findChild(QToolButton, "splitViewButton")
    assert split_btn is not None
    assert isinstance(window._chart_stack, QStackedWidget)
    assert window._chart_stack.currentIndex() == 0
    assert not split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: off"
    assert window._left_pane is None
    assert window._right_pane is None

    # Change theme, last-price, and chart-time BEFORE first split open.
    window._apply_theme(window._themes["Dark"])
    window._show_last_price_line = False
    window._chart_time = "Market"
    window._single_pane.apply_chart_settings(show_last_price=False, chart_time="Market")

    qtbot.mouseClick(split_btn, Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _wait_settled(qtbot, window)

    assert split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: on"
    assert window._chart_stack.currentIndex() == 1
    assert not window._symbol_bar._tf_buttons[Timeframe.DAILY].isVisible()
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_timeframe_bar is not None and window._right_timeframe_bar is not None

    # Lazy panes inherited theme, last-price, and chart-time settings.
    for pane in (window._left_pane, window._right_pane):
        assert pane._chart.plot_manager._colors.background == "#16181d"
        assert pane._chart.plot_manager._last_price_visible is False
        assert pane._chart.plot_manager._chart_time == "Market"

    # First open defaults: Daily on left, 30m on right, same symbol.
    assert window._left_pane.timeframe == Timeframe.DAILY
    assert window._right_pane.timeframe == Timeframe.MIN30
    assert window._left_pane.symbol == window._single_pane.symbol
    assert window._right_pane.symbol == window._single_pane.symbol
    assert window._left_timeframe_bar._tf_buttons[Timeframe.DAILY].isChecked()
    assert window._right_timeframe_bar._tf_buttons[Timeframe.MIN30].isChecked()

    # Splitter properties, 50/50 initial sizes, non-collapsible, minimum width ~300.
    splitter = window._split_splitter
    assert isinstance(splitter, QSplitter)
    assert splitter.orientation() == Qt.Orientation.Horizontal
    assert splitter.childrenCollapsible() is False
    left_w = splitter.widget(0)
    right_w = splitter.widget(1)
    assert left_w is not None and right_w is not None
    assert left_w.minimumWidth() >= 280 and right_w.minimumWidth() >= 280
    sizes = splitter.sizes()
    assert len(sizes) == 2 and sizes[0] > 0 and sizes[1] > 0
    assert abs(sizes[0] - sizes[1]) <= 4

    # Drag/resize divider -> neither collapses, and divider position survives toggle off/on.
    splitter.setSizes([350, sum(sizes) - 350])
    QApplication.processEvents()
    resized = splitter.sizes()
    assert resized[0] >= 300 and resized[1] >= 300
    assert resized[0] < resized[1]

    qtbot.mouseClick(split_btn, Qt.MouseButton.LeftButton)
    assert window._chart_stack.currentIndex() == 0
    assert not split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: off"
    assert window._symbol_bar._tf_buttons[Timeframe.DAILY].isVisible()

    qtbot.mouseClick(split_btn, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert window._chart_stack.currentIndex() == 1
    assert splitter.sizes() == resized


def test_split_timeframe_independence_viewport_preservation_and_symbol_change(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, source = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    single = window._single_pane

    # Put single on 15m and pan to a distinct viewport.
    window._symbol_bar._tf_buttons[Timeframe.MIN15].click()
    _wait_settled(qtbot, window)
    single_vb = single._chart.plot_manager.price_viewbox()
    single_vb.update_y_zoom(12.0, 34.0)
    single_rect_before = single_vb.viewRect()

    # Toggle to split view: left=Daily, right=30m.
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_timeframe_bar is not None and window._right_timeframe_bar is not None
    left, right = window._left_pane, window._right_pane

    # Change left to Weekly -> ONLY left changes (AC4).
    source.calls.clear()
    window._left_timeframe_bar._tf_buttons[Timeframe.WEEKLY].click()
    _wait_settled(qtbot, window)
    assert left.timeframe == Timeframe.WEEKLY
    assert right.timeframe == Timeframe.MIN30
    assert single.timeframe == Timeframe.MIN15
    assert left.dedupe_warnings is False
    assert all(tf == Timeframe.WEEKLY or tf == Timeframe.DAILY for _, tf in source.calls)

    # Change right to 5m -> ONLY right changes (AC4).
    window._right_timeframe_bar._tf_buttons[Timeframe.MIN5].click()
    _wait_settled(qtbot, window)
    assert left.timeframe == Timeframe.WEEKLY
    assert right.timeframe is Timeframe.MIN5  # type: ignore[comparison-overlap]
    assert single.timeframe == Timeframe.MIN15

    # Set distinct viewports on left and right, toggle off -> single keeps EXACT viewport!
    left_vb = left._chart.plot_manager.price_viewbox()
    right_vb = right._chart.plot_manager.price_viewbox()
    left_vb.update_y_zoom(5.0, 25.0)
    right_vb.update_y_zoom(18.0, 42.0)
    left_rect = left_vb.viewRect()
    right_rect = right_vb.viewRect()

    window.set_split_view(False)
    assert single.active is True
    assert single.timeframe == Timeframe.MIN15
    assert window._symbol_bar._tf_buttons[Timeframe.MIN15].isChecked()
    assert single_vb.viewRect().left() == pytest.approx(single_rect_before.left())
    assert single_vb.viewRect().right() == pytest.approx(single_rect_before.right())

    # Toggle back to split -> left and right keep exact viewports and Weekly/5m!
    window.set_split_view(True)
    assert left.timeframe == Timeframe.WEEKLY
    assert right.timeframe == Timeframe.MIN5
    assert left_vb.viewRect().left() == pytest.approx(left_rect.left())
    assert left_vb.viewRect().right() == pytest.approx(left_rect.right())
    assert right_vb.viewRect().left() == pytest.approx(right_rect.left())
    assert right_vb.viewRect().right() == pytest.approx(right_rect.right())

    # Symbol change while split -> Weekly and 5m kept; single stays inactive with wanted_symbol.
    window._on_symbol_changed("NVDA")
    _wait_settled(qtbot, window)
    assert left.symbol == "NVDA" and left.timeframe == Timeframe.WEEKLY
    assert right.symbol == "NVDA" and right.timeframe == Timeframe.MIN5
    assert single.active is False
    assert single.wanted_symbol == "NVDA"
    assert single.symbol == "SPY"
    assert single.timeframe == Timeframe.MIN15

    # Toggle back to single -> single loads NVDA fresh in its kept timeframe (15m)!
    window.set_split_view(False)
    _wait_settled(qtbot, window)
    assert single.symbol == "NVDA"
    assert single.timeframe == Timeframe.MIN15
    assert single._current_series is not None
    assert single._current_series.symbol == "NVDA"
    assert single._current_series.timeframe == Timeframe.MIN15
    assert window._symbol_bar._tf_buttons[Timeframe.MIN15].isChecked()

    # D3: stock-only timeframe (39m) on left falls back to 30m on futures symbol.
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    window._left_timeframe_bar._tf_buttons[Timeframe.MIN39].click()
    _wait_settled(qtbot, window)
    assert left.timeframe == Timeframe.MIN39
    window._on_symbol_changed("GC=F")
    _wait_settled(qtbot, window)
    assert left.timeframe == Timeframe.MIN30
    assert not window._left_timeframe_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._right_timeframe_bar._tf_buttons[Timeframe.MIN39].isEnabled()


def test_hidden_mid_load_restarts_fresh_on_toggle(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, source = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    single = window._single_pane

    # Start a gated fetch on single, then toggle to split view mid-load.
    source.gate_symbol = "AAPL"
    window._on_symbol_changed("AAPL")
    qtbot.waitUntil(source.gated.is_set, timeout=5_000)
    assert single._load_state.phase is ChartLoadPhase.LOADING

    source.gate_symbol = None
    window.set_split_view(True)
    assert single._pending_full_reload is True
    source.gate.set()
    _wait_settled(qtbot, window)

    # Toggle back to single -> single restarts AAPL load fresh and settles.
    window.set_split_view(False)
    _wait_settled(qtbot, window)
    assert single._load_state.phase is ChartLoadPhase.SETTLED  # type: ignore[comparison-overlap]
    assert single._current_series is not None
    assert single._current_series.symbol == "AAPL"


def test_indicator_independence_and_d1_legend_eye_per_chart(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    single = window._single_pane
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane

    # Adding RSI on left must not appear on right or single.
    left._state.extensions.append(ChartExtensionState("rsi", RSIIndicator().default_params()))
    left._reload_extensions(draw_bars=False)
    assert any(state.name == "rsi" for state in left._state.extensions)
    assert any(slot.name == "rsi" for slot in left._chart._extension_slots)
    assert not any(state.name == "rsi" for state in right._state.extensions)
    assert not any(slot.name == "rsi" for slot in right._chart._extension_slots)
    assert not any(state.name == "rsi" for state in single._state.extensions)

    # D1: AVWAP anchor legend-eye visibility is per chart (State.series_visibility).
    assert left._current_series is not None and right._current_series is not None
    anchor_ts = int(right._current_series.bars[10].timestamp.timestamp() * 1000)
    mutation = ChartExtensionMutation(
        "avwap",
        "add_anchor",
        {"anchor_ts": anchor_ts, "label": "AVWAP", "color": "#ff00ff"},
    )
    left._extension_store.apply(mutation)
    left._reload_extensions(draw_bars=False)
    right._extension_store.load_for_symbol("SPY")
    right._reload_extensions(draw_bars=False)

    anchors = left._extension_store.params_for("avwap", {})["anchors"]
    assert len(anchors) == 1
    avwap_key = avwap_anchor_key(anchors[0])
    right._extensions.on_extension_toggled(avwap_key)
    right_avwap = right._state.get_extension("avwap")
    left_avwap = left._state.get_extension("avwap")
    assert right_avwap is not None and left_avwap is not None
    assert right_avwap.series_visibility.get(avwap_key) is False
    assert left_avwap.series_visibility.get(avwap_key, left_avwap.visible) is True
    # Reloading store on right preserves its per-chart hidden eye while left stays visible.
    right._extension_store.load_for_symbol("SPY")
    right._reload_extensions(draw_bars=False)
    assert right_avwap.series_visibility.get(avwap_key) is False
    assert left_avwap.series_visibility.get(avwap_key, left_avwap.visible) is True

    # D1: 5-Day Marker legend-eye visibility is per chart (State.visible).
    left._extension_store.load_for_symbol("SPY")
    left._reload_extensions(draw_bars=False)
    right._extension_store.load_for_symbol("SPY")
    right._reload_extensions(draw_bars=False)
    right._extensions.on_extension_toggled("five_day_marker")
    right_marker = right._state.get_extension("five_day_marker")
    left_marker = left._state.get_extension("five_day_marker")
    assert right_marker is not None and left_marker is not None
    assert right_marker.visible is False
    assert left_marker.visible is True
    right._extension_store.load_for_symbol("SPY")
    right._reload_extensions(draw_bars=False)
    assert right_marker.visible is False
    assert left_marker.visible is True


def test_focus_tracking_accent_shortcuts_go_to_date_title_and_typing(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window.resize(1400, 800)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    qtbot.waitUntil(window.isActiveWindow)

    # Single view Go to Date title is plain "Go to Date".
    titles: list[tuple[str, str]] = []

    def capture_go_to_date(dialog: GoToDateDialog) -> int:
        label = dialog.findChild(QLabel, "dialogTitle")
        titles.append((dialog.windowTitle(), "" if label is None else label.text()))
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(GoToDateDialog, "exec", capture_go_to_date)
    qtbot.keyClick(window._watchlist, Qt.Key.Key_G, Qt.KeyboardModifier.ControlModifier)  # type: ignore[no-untyped-call]
    assert titles == [("Go to Date", "Go to Date")]

    # Open split view -> default focused pane is left; accent on left only.
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_timeframe_bar is not None and window._right_timeframe_bar is not None
    left, right = window._left_pane, window._right_pane
    assert window._target_pane() is left
    assert window._left_timeframe_bar.property("focusedPane") is True
    assert window._right_timeframe_bar.property("focusedPane") is False
    assert not window._symbol_bar._timeframe_bar.property("focusedPane")

    # Status text uses focused pane first; switching focus via Wheel over right focuses right!
    left._history_status_message = "Left notice"
    right._history_status_message = "Right notice"
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "Daily: Left notice"

    viewport = right._chart._master.viewport()
    assert viewport is not None
    wheel = QWheelEvent(
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, wheel)
    assert window._target_pane() is right
    assert window._right_timeframe_bar.property("focusedPane") is True
    assert window._left_timeframe_bar.property("focusedPane") is False
    assert window.statusBar().currentMessage() == "30m: Right notice"

    # MouseButtonPress on left focuses left.
    left_viewport = left._chart._master.viewport()
    assert left_viewport is not None
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(10.0, 10.0),
        QPointF(10.0, 10.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(left_viewport, press)
    assert window._target_pane() is left

    # QApplication.focusChanged into right focuses right.
    right._chart._master.setFocus()
    QApplication.processEvents()
    assert window._target_pane() is right

    # Typing a symbol from right begins symbol entry.
    qtbot.keyClick(right._chart._master, Qt.Key.Key_A)  # type: ignore[no-untyped-call]
    symbol_input = window._symbol_bar.findChild(QLineEdit, "symbolInput")
    assert symbol_input is not None
    assert symbol_input.text().upper() == "A"
    assert window._target_pane() is right

    # AC12: Ctrl+G with focus in the watchlist targets focused pane (right) and names its timeframe.
    window._watchlist.setFocus()
    QApplication.processEvents()
    assert window._target_pane() is right
    titles.clear()
    qtbot.keyClick(window._watchlist, Qt.Key.Key_G, Qt.KeyboardModifier.ControlModifier)  # type: ignore[no-untyped-call]
    assert len(titles) == 1
    assert "30m" in titles[0][0] and titles[0][0] == titles[0][1]

    # Ctrl+R and Esc with focus in watchlist also target right.
    routed: list[str] = []
    monkeypatch.setattr(right, "reset_viewport", lambda: routed.append("right:reset"))
    monkeypatch.setattr(right, "cancel_interaction", lambda: routed.append("right:cancel"))
    monkeypatch.setattr(left, "reset_viewport", lambda: routed.append("left:reset"))
    monkeypatch.setattr(left, "cancel_interaction", lambda: routed.append("left:cancel"))
    qtbot.keyClick(window._watchlist, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)  # type: ignore[no-untyped-call]
    qtbot.keyClick(window._watchlist, Qt.Key.Key_Escape)  # type: ignore[no-untyped-call]
    assert routed == ["right:reset", "right:cancel"]

    # Settings dialog receives the focused pane's symbol and timeframe.
    settings_args: list[tuple[Any, Any]] = []

    class _SpySettingsDialog:
        def __init__(self, *_a: Any, **kw: Any) -> None:
            settings_args.append((kw.get("current_symbol"), kw.get("current_timeframe")))

        def exec(self) -> int:
            return int(QDialog.DialogCode.Rejected)

        def configured_connections(self) -> frozenset[str]:
            return frozenset()

        def bars_changed(self) -> bool:
            return False

    monkeypatch.setattr(controller_module, "ApplicationSettingsDialog", _SpySettingsDialog)
    window._on_application_settings()
    assert settings_args == [("SPY", Timeframe.MIN30)]

    # Toggling back to single clears split accent.
    window.set_split_view(False)
    assert window._left_timeframe_bar.property("focusedPane") is False
    assert window._right_timeframe_bar.property("focusedPane") is False


def test_focus_changed_disconnected_and_event_filter_removed_after_close(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    focus_hits: list[MainWindow] = []
    filter_hits: list[MainWindow] = []
    orig_focus = MainWindow._on_app_focus_changed
    orig_filter = MainWindow.eventFilter

    def spy_focus(self: MainWindow, old: QWidget | None, new: QWidget | None) -> None:
        focus_hits.append(self)
        orig_focus(self, old, new)

    def spy_filter(self: MainWindow, watched: Any, event: Any) -> bool:
        filter_hits.append(self)
        return orig_filter(self, watched, event)

    monkeypatch.setattr(MainWindow, "_on_app_focus_changed", spy_focus)
    monkeypatch.setattr(MainWindow, "eventFilter", spy_filter)

    window, _ = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    assert window._right_pane is not None

    # Verify both spies fire while the window is open.
    focus_hits.clear()
    filter_hits.clear()
    window._right_pane._chart._master.setFocus()
    QApplication.processEvents()
    assert window in focus_hits
    assert window in filter_hits

    # Close window and wait for close to finalize.
    window.close()
    qtbot.waitUntil(lambda: window._close_finalized, timeout=5_000)

    # Focus changes and events in a following widget must never reach the closed window.
    focus_hits.clear()
    filter_hits.clear()
    other = QWidget()
    box_a = QLineEdit(other)
    box_b = QLineEdit(other)
    qtbot.addWidget(other)
    other.show()
    other.activateWindow()
    qtbot.waitExposed(other)
    box_a.setFocus()
    QApplication.processEvents()
    box_b.setFocus()
    QApplication.processEvents()
    wheel = QWheelEvent(
        QPointF(2.0, 2.0),
        QPointF(2.0, 2.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(box_b, wheel)

    assert window not in focus_hits
    assert window not in filter_hits


def test_split_view_qss_renders_cleanly_in_every_builtin_and_project_theme() -> None:
    project_themes = Path(__file__).resolve().parents[1] / "themes"
    themes, notices = load_themes(Path("/nonexistent-themes"), project_dir=project_themes)
    assert notices == []
    assert {"Light", "Dark", "Charcoal", "Frost", "Gray", "Slate"} <= set(themes)
    for name, theme in themes.items():
        sheet = app_stylesheet(theme)
        assert "$" not in sheet, name
        assert "#splitViewButton" in sheet, name
        assert "#splitViewButton:checked" in sheet, name
        assert "#splitViewButton:hover" in sheet, name
        assert "focusedPane" in sheet, name
        assert "QSplitter::handle" in sheet, name
