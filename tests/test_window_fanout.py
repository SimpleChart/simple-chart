from __future__ import annotations

import dataclasses
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QDialog
from pytestqt.qtbot import QtBot

import app.controller as controller_module
from app.chart_load_state import ChartLoadRequest
from app.chart_pane import ChartPane, PaneServices
from app.controller import MainWindow
from app.extension_presenter import ExtensionPresenter
from chart.window import ChartWidget
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.registry import ProviderRegistry
from data.trading_hours import US_EQUITY
from simplechart.extensions._guard import call_extension, queue_notice

_ET = ZoneInfo("America/New_York")


def _at_et(hour: int, minute: int) -> datetime:
    return datetime(2026, 10, 22, hour, minute, tzinfo=_ET).astimezone(UTC)


def _bars(symbol: str, tf: Timeframe, count: int = 10) -> OHLCVSeries:
    start = _at_et(9, 30)
    step = timedelta(days=1) if tf == Timeframe.DAILY else timedelta(minutes=30)
    return OHLCVSeries(
        symbol,
        tf,
        [Bar(start + i * step, 100.0, 101.0, 99.0, 100.5, 1_000) for i in range(count)],
        US_EQUITY,
    )


def _make_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    monkeypatch.setattr(ChartPane, "_load", lambda _self, *_args, **_kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", lambda _self, _sym: None)
    window = MainWindow(str(tmp_path / "fanout.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


def test_pane_services_has_no_temporary_chrome_fields() -> None:
    names = {f.name for f in dataclasses.fields(PaneServices)}
    removed = {
        "status_bar",
        "data_source_status",
        "app_header",
        "symbol_bar",
        "watchlist",
        "quotes",
        "symbol_details",
        "select_earnings_symbol",
    }
    assert names.isdisjoint(removed)
    required = {
        "status_changed",
        "show_transient",
        "warn",
        "series_drawn",
        "timeframe_shown",
        "request_level1_refresh",
        "resolve_basis",
        "end_refresh_reload",
        "drop_refresh_reload",
        "begin_chart_entry",
    }
    assert required <= names


def test_symbol_change_fans_out_with_single_level1_and_timeframe_click_keeps_header_quote(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_load = ChartPane._load
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    monkeypatch.setattr(window._single_pane._chart_load_timer, "start", lambda *_a: None)

    level1_calls: list[str | None] = []
    earnings_calls: list[str] = []
    monkeypatch.setattr(window, "_refresh_level1", lambda: level1_calls.append(window._target_pane().symbol))
    monkeypatch.setattr(window, "_select_earnings_symbol", earnings_calls.append)

    second = ChartPane(
        window._pane_services,
        cache_namespace=window._selected_route.cache_namespace,
        colors=window._single_pane._chart._colors,
        parent=window,
    )
    second._state.timeframe = Timeframe.MIN30
    monkeypatch.setattr(second._chart_load_timer, "start", lambda *_a: None)

    hidden = ChartPane(
        window._pane_services,
        cache_namespace=window._selected_route.cache_namespace,
        colors=window._single_pane._chart._colors,
        parent=window,
    )
    hidden._active = False
    monkeypatch.setattr(hidden._chart_load_timer, "start", lambda *_a: None)

    monkeypatch.setattr(window, "_panes", lambda: [window._single_pane, second, hidden])
    monkeypatch.setattr(window, "_target_pane", lambda: window._single_pane)

    window._quotes._level1_symbol = "SPY"
    window._on_symbol_changed("NVDA")

    assert level1_calls == ["NVDA"]
    assert earnings_calls == ["NVDA"]
    assert window._single_pane.symbol == "NVDA"
    assert second.symbol == "NVDA"
    assert hidden.wanted_symbol == "NVDA"
    assert hidden.symbol is None
    assert window._quotes._get_active_symbol() == "NVDA"

    # Both active panes were seeded with quote_refreshed=True -> first draw does not trigger Level-1 again.
    window._single_pane._draw_initial_series(
        _bars("NVDA", Timeframe.DAILY), history_complete=True, source_status="connected",
    )
    second._draw_initial_series(
        _bars("NVDA", Timeframe.MIN30), history_complete=True, source_status="connected",
    )
    assert level1_calls == ["NVDA"]
    assert window._symbol_bar._symbol_input.text() == "NVDA"

    # A timeframe switch on one pane requests Level-1 at first draw without clearing details quote.
    cleared: list[bool] = []

    def spy_clear() -> bool:
        cleared.append(True)
        return False

    monkeypatch.setattr(window._quotes, "clear_stale_details_quote", spy_clear)
    window._quotes._level1_symbol = "NVDA"
    second.set_timeframe(Timeframe.MIN15)
    assert cleared == []
    assert level1_calls == ["NVDA"]
    second._draw_initial_series(
        _bars("NVDA", Timeframe.MIN15), history_complete=True, source_status="connected",
    )
    assert level1_calls == ["NVDA", "NVDA"]


def test_settings_theme_provider_commit_and_earnings_fan_out_to_all_panes(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    events: list[tuple[str, str]] = []

    class _PaneStub:
        def __init__(self, name: str, active: bool) -> None:
            self.name = name
            self.active = active
            self.stopping = False
            self.symbol = "SPY"
            self.wanted_symbol = "SPY"
            self.timeframe = Timeframe.DAILY
            self._pending_bars_reload = False
            self._pending_events_refresh = False
            self._pending_full_reload = False

        def reload_bars(self) -> None:
            if not self.active:
                self._pending_bars_reload = True
            else:
                events.append((self.name, "reload_bars"))

        def apply_colors(self, _colors: Any) -> None:
            events.append((self.name, "apply_colors"))

        def apply_chart_settings(self, *, show_last_price: bool, chart_time: Any) -> None:
            events.append((self.name, f"settings:{show_last_price}:{chart_time}"))

        def refresh_event_markers(self) -> None:
            if not self.active:
                self._pending_events_refresh = True
            else:
                events.append((self.name, "refresh_events"))

        def on_route_committed(self, ns: str, *, quote_refreshed: bool = False) -> None:
            if not self.active:
                self._pending_full_reload = True
            else:
                events.append((self.name, f"route:{ns}:{quote_refreshed}"))

        def stop(self) -> None:
            self.stopping = True

    active_pane = _PaneStub("active", active=True)
    inactive_pane = _PaneStub("inactive", active=False)
    monkeypatch.setattr(window, "_panes", lambda: [active_pane, inactive_pane])
    monkeypatch.setattr(window, "_target_pane", lambda: active_pane)

    # Theme applies immediately to both active and inactive panes and stores on window.
    dark = window._themes["Dark"]
    window._apply_theme(dark)
    assert window._current_theme is dark
    assert ("active", "apply_colors") in events
    assert ("inactive", "apply_colors") in events

    # Earnings history_changed fans out: active refreshes, inactive flags.
    window._earnings.history_changed.emit()
    assert ("active", "refresh_events") in events
    assert inactive_pane._pending_events_refresh is True

    # Settings OK fans out bars_changed, chart settings, events.
    class _FakeSettingsDialog:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Accepted

        def bars_changed(self) -> bool:
            return True

        def configured_connections(self) -> frozenset[str]:
            return frozenset()

        def selected_connection_id(self) -> str:
            return window._selected_route.connection.connection_id

        def source_was_selected(self) -> bool:
            return False

    monkeypatch.setattr(controller_module, "ApplicationSettingsDialog", _FakeSettingsDialog)
    window._cache.set_show_last_price_line(False)
    window._cache.set_chart_time("Market")
    window._on_application_settings()
    assert ("active", "reload_bars") in events
    assert inactive_pane._pending_bars_reload is True
    assert window._show_last_price_line is False
    assert window._chart_time == "Market"
    assert ("active", "settings:False:Market") in events
    assert ("inactive", "settings:False:Market") in events

    # Provider commit fans out with quote_refreshed=True.
    window._commit_provider_route(window._selected_route)
    assert any(who == "active" and ev.endswith(":True") for who, ev in events)
    assert inactive_pane._pending_full_reload is True


def test_extension_fault_fans_out_to_all_panes_and_window_owns_notice_dialogs(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    assert not hasattr(ExtensionPresenter, "show_notices")
    assert not hasattr(ExtensionPresenter, "install_disable_handler")

    pane_a = window._single_pane
    pane_b = ChartPane(
        window._pane_services,
        cache_namespace=window._selected_route.cache_namespace,
        colors=pane_a._chart._colors,
        parent=window,
    )
    pane_b._active = False
    monkeypatch.setattr(window, "_panes", lambda: [pane_a, pane_b])

    pane_a_reloads: list[int] = []
    pane_b_reloads: list[int] = []
    pane_a._load_state.replace_displayed_series(_bars("SPY", Timeframe.DAILY))
    pane_b._load_state.replace_displayed_series(_bars("SPY", Timeframe.MIN30))
    pane_a._state.symbol = "SPY"
    pane_b._state.symbol = "SPY"
    monkeypatch.setattr(pane_a._extensions, "_reload_extensions", lambda **_kw: pane_a_reloads.append(1))
    monkeypatch.setattr(pane_b._extensions, "_reload_extensions", lambda **_kw: pane_b_reloads.append(1))

    # Trigger a real extension fault through the guard!
    def boom() -> None:
        raise ValueError("broken plugin")

    call_extension("faulty_probe", boom)
    qtbot.waitUntil(lambda: bool(window._notice_dialogs), timeout=2000)

    assert pane_a_reloads == [1]
    assert pane_b_reloads == []
    assert pane_b._pending_drawings_reload is True
    assert len(window._notice_dialogs) == 1
    assert window._notice_dialogs[0].parentWidget() is window

    # Active pane becoming inactive before finish_cleanup skips deferred redraw and sets flag.
    pane_a._pending_drawings_reload = False
    pane_a_reloads.clear()
    pane_a.handle_extensions_turned_off(frozenset({"another_probe"}))
    pane_a._active = False
    QApplication.processEvents()
    assert pane_a_reloads == []
    assert pane_a._pending_drawings_reload is True
    pane_a._active = True

    # Closing the window closes open notice dialogs immediately.
    dialog = window._notice_dialogs[0]
    window.close()
    assert not dialog.isVisible()
    assert window._notice_dialogs == []


def test_window_shortcuts_route_to_target_pane_even_from_watchlist(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    # Pane's ChartWidget has no window-level shortcuts of its own.
    assert not hasattr(window._single_pane._chart, "_reset_shortcut")
    assert not hasattr(window._single_pane._chart, "_go_to_date_shortcut")
    assert not hasattr(window._single_pane._chart, "_cancel_drag_shortcut")
    assert len(window._single_pane._chart._commit_shortcuts) == 2

    # Standalone ChartWidget still installs window shortcuts by default.
    standalone = ChartWidget(
        on_toggle=lambda _k: None,
        on_configure=lambda _k: None,
        on_remove=lambda _k: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _k: None,
        drawing_tools=[],
    )
    qtbot.addWidget(standalone)
    assert hasattr(standalone, "_reset_shortcut")
    assert hasattr(standalone, "_go_to_date_shortcut")
    assert hasattr(standalone, "_cancel_drag_shortcut")

    routed: list[str] = []

    class _TargetStub:
        active = True
        stopping = False
        symbol = "SPY"

        def reset_viewport(self) -> None:
            routed.append("reset")

        def go_to_date(self) -> None:
            routed.append("goto")

        def cancel_interaction(self) -> None:
            routed.append("cancel")

        def stop(self) -> None:
            self.stopping = True

    target = _TargetStub()
    monkeypatch.setattr(window, "_target_pane", lambda: target)

    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    qtbot.waitUntil(window.isActiveWindow)

    window._watchlist.setFocus()
    QApplication.processEvents()

    qtbot.keyClick(window._watchlist, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)  # type: ignore[no-untyped-call]
    qtbot.keyClick(window._watchlist, Qt.Key.Key_G, Qt.KeyboardModifier.ControlModifier)  # type: ignore[no-untyped-call]
    qtbot.keyClick(window._watchlist, Qt.Key.Key_Escape)  # type: ignore[no-untyped-call]

    assert routed == ["reset", "goto", "cancel"]


@pytest.mark.live_polling
def test_live_pump_refreshes_both_panes_clears_after_hours_and_drops_own_busy_tick(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_load = ChartPane._load
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window._live_refresh_timer.stop()

    clock_now = [_at_et(10, 30)]

    # Use a controlled clock via controller_module.datetime or services patch by recreating panes with custom clock.
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Self:
            moment = clock_now[0] if tz is not None else clock_now[0].replace(tzinfo=None)
            return cls.fromtimestamp(moment.timestamp(), tz=moment.tzinfo)

    monkeypatch.setattr(controller_module, "datetime", _FixedDatetime)

    pane_a = window._single_pane
    pane_b = ChartPane(
        window._pane_services,
        cache_namespace=window._selected_route.cache_namespace,
        colors=pane_a._chart._colors,
        parent=window,
    )
    route = window._route_for_symbol("SPY")
    for pane, tf in ((pane_a, Timeframe.DAILY), (pane_b, Timeframe.MIN30)):
        pane._state.symbol = "SPY"
        pane._state.timeframe = tf
        series = _bars("SPY", tf)
        req = ChartLoadRequest(
            window._task_pool.next_generation(), "SPY", tf, route.connection,
        )
        pane._load_state.requested(req)
        pane._load_state.display_fetched(series, history_complete=True)

    monkeypatch.setattr(window, "_panes", lambda: [pane_a, pane_b])
    monkeypatch.setattr(window, "_target_pane", lambda: pane_a)

    launched: list[tuple[object, Timeframe, int]] = []
    next_tid = [100]

    def fake_launch(
        owner: object,
        request: ChartLoadRequest,
        worker: Any,
        cancellation_event: threading.Event,
        *,
        older: bool = False,
    ) -> int:
        next_tid[0] += 1
        tid = next_tid[0]
        window._task_pool.tasks[tid] = SimpleNamespace(  # type: ignore[assignment]
            request=request,
            thread=SimpleNamespace(deleteLater=lambda: None),
            worker=worker,
            cancellation_event=cancellation_event,
            owner=owner,
            older=older,
        )
        launched.append((owner, request.timeframe, tid))
        return tid

    monkeypatch.setattr(window._task_pool, "launch", fake_launch)

    try:
        # 1. Tick during market hours: pane_a launches, pane_b stays due (blocked by pane_a's task).
        window._refresh_live_bars()
        assert [(o, tf) for o, tf, _ in launched] == [(pane_a, Timeframe.DAILY)]
        assert pane_a.live_refresh_due is False
        assert pane_b.live_refresh_due is True

        # 2. pane_a's task finishes -> task-finished hook pumps pane_b!
        window._task_pool._on_thread_finished(launched[0][2])
        assert [(o, tf) for o, tf, _ in launched] == [
            (pane_a, Timeframe.DAILY),
            (pane_b, Timeframe.MIN30),
        ]
        assert pane_b.live_refresh_due is False

        # 3. Clear pane_b's task; after hours, tick clears due flags on both panes.
        window._task_pool.tasks.clear()
        clock_now[0] = _at_et(18, 0)
        window._refresh_live_bars()
        assert len(launched) == 2
        assert pane_a.live_refresh_due is False
        assert pane_b.live_refresh_due is False

        # 4. Back in market hours: a pane blocked by its OWN task drops the tick (A11).
        clock_now[0] = _at_et(10, 35)
        own_req = pane_a._load_state.current_request
        assert own_req is not None
        window._task_pool.tasks[999] = SimpleNamespace(
            request=own_req,
            thread=SimpleNamespace(deleteLater=lambda: None),
            worker=object(),
            cancellation_event=threading.Event(),
            owner=pane_a,
            older=True,
        )
        pane_a.mark_live_refresh_due()
        pane_a.refresh_live_bars()
        assert pane_a.live_refresh_due is False
        window._task_pool.tasks.clear()

        # 5. Live refresh is NOT cap-gated (A11): launches even when pool is at capacity on other symbols.
        for i in range(window._task_pool._max_active):
            other_req = ChartLoadRequest(500 + i, f"OTH{i}", Timeframe.DAILY, route.connection)
            window._task_pool.tasks[500 + i] = SimpleNamespace(
                request=other_req,
                thread=SimpleNamespace(deleteLater=lambda: None),
                worker=object(),
                cancellation_event=threading.Event(),
                owner=object(),
                older=False,
            )
        assert window._task_pool.at_capacity is True
        pane_a.mark_live_refresh_due()
        pane_a.refresh_live_bars()
        assert len(launched) == 3
        assert launched[-1][0] is pane_a
        window._task_pool.tasks.clear()

        # 6. ChartPane._load() clears live_refresh_due.
        monkeypatch.setattr(ChartPane, "_load", production_load)
        monkeypatch.setattr(pane_a._chart_load_timer, "start", lambda *_a: None)
        pane_a.mark_live_refresh_due()
        assert pane_a.live_refresh_due is True
        pane_a._load()
        assert pane_a.live_refresh_due is False
    finally:
        window._task_pool.tasks.clear()


def test_task_finished_hook_runs_in_exact_a6_order(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    order: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(window, "_rewind_drained_symbols", lambda: order.append("rewind"))
        mp.setattr(
            window._single_pane, "dispatch_pending_if_ready", lambda: order.append("dispatch"),
        )
        mp.setattr(
            window, "_drain_pending_basis_resolves", lambda: order.append("basis"),
        )
        mp.setattr(window, "_pump_live_refresh", lambda: order.append("live_pump"))
        mp.setattr(window, "_maybe_finalize_close", lambda: order.append("finalize_close"))
        mp.setattr(
            window._single_pane, "schedule_older_history_check", lambda: order.append("older_history"),
        )

        window._on_chart_task_finished()
    assert order == [
        "rewind",
        "dispatch",
        "basis",
        "live_pump",
        "finalize_close",
        "older_history",
    ]


def test_close_disables_chart_area_stops_all_panes_and_cancels_pool(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    stopped: list[str] = []
    cancelled: list[bool] = []

    pane_b = ChartPane(
        window._pane_services,
        cache_namespace=window._selected_route.cache_namespace,
        colors=window._single_pane._chart._colors,
        parent=window,
    )
    real_stop_a = window._single_pane.stop
    real_stop_b = pane_b.stop

    def stop_a() -> None:
        stopped.append("a")
        real_stop_a()

    def stop_b() -> None:
        stopped.append("b")
        real_stop_b()

    monkeypatch.setattr(window._single_pane, "stop", stop_a)
    monkeypatch.setattr(pane_b, "stop", stop_b)
    monkeypatch.setattr(window, "_panes", lambda: [window._single_pane, pane_b])

    real_cancel_all = window._task_pool.cancel_all

    def spy_cancel_all() -> None:
        cancelled.append(True)
        real_cancel_all()

    monkeypatch.setattr(window._task_pool, "cancel_all", spy_cancel_all)

    queue_notice("Closing notice")
    qtbot.waitUntil(lambda: bool(window._notice_dialogs), timeout=2000)
    dialog = window._notice_dialogs[0]

    window.close()
    assert not window._chart_area.isEnabled()
    assert stopped == ["a", "b"]
    assert cancelled == [True]
    assert not dialog.isVisible()
