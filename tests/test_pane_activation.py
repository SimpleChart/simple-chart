from __future__ import annotations

import threading
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

import app.controller as controller_module
import app.provider_session as provider_session_module
from app.chart_load_state import ChartLoadPhase, ChartLoadRequest
from app.chart_pane import ChartPane
from app.chart_workers import RefreshReload
from app.controller import MainWindow
from chart.window import ChartWidget
from data import bar_sync
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
from data.provider.registry import ProviderRegistry
from data.trading_hours import US_EQUITY
from simplechart.api import DrawingSession

_ET = ZoneInfo("America/New_York")


def _bars(
    symbol: str,
    tf: Timeframe,
    count: int = 80,
    *,
    start_day: date = date(2026, 8, 3),
) -> OHLCVSeries:
    step = timedelta(days=1) if tf == Timeframe.DAILY else timedelta(minutes=30)
    cursor = (
        datetime.combine(start_day, time(0, 0), tzinfo=UTC)
        if tf == Timeframe.DAILY
        else datetime.combine(start_day, time(9, 30), tzinfo=_ET).astimezone(UTC)
    )
    out: list[Bar] = []
    for i in range(count):
        price = 100.0 + i * 0.25
        out.append(Bar(cursor + i * step, price, price + 1.0, price - 1.0, price + 0.5, 1_000))
    return OHLCVSeries(symbol, tf, out, US_EQUITY)


def _bars_in_range(
    symbol: str,
    tf: Timeframe,
    start: datetime,
    end: datetime,
) -> list[Bar]:
    out: list[Bar] = []
    if tf == Timeframe.DAILY:
        day = min(end.astimezone(UTC).date(), (end - timedelta(days=1)).astimezone(UTC).date())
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
            p = 100.0 + i * 0.25
            out.append(Bar(datetime.combine(d, time(0, 0), tzinfo=UTC), p, p + 1.0, p - 1.0, p + 0.5, 1_000))
        return out
    if tf == Timeframe.WEEKLY:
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
            p = 100.0 + i * 0.5
            out.append(Bar(datetime.combine(d, time(0, 0), tzinfo=UTC), p, p + 1.0, p - 1.0, p + 0.5, 1_000))
        return out
    minutes = tf.minutes or 5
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
                p = 100.0 + (idx % 40) * 0.25
                out.append(Bar(ts, p, p + 1.0, p - 1.0, p + 0.5, 1_000))
                idx += 1
            cursor += timedelta(minutes=minutes)
    return out


class _ControlledProvider(DataProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []
        self._lock = threading.Lock()
        self.gate_tf: Timeframe | None = None
        self.gate_older = False
        self.gate = threading.Event()
        self.gated = threading.Event()
        self.fail = False

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.calls.append((symbol, timeframe, start, end))
        if self.gate_tf == timeframe or self.gate_older:
            self.gated.set()
            assert self.gate.wait(10)
        if self.fail:
            raise RuntimeError("offline provider error")
        return _bars_in_range(symbol, timeframe, start, end)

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


def _make_stub_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    monkeypatch.setattr(ChartPane, "_load", lambda _self, *_a, **_kw: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", lambda _self, _sym: None)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    window = MainWindow(str(tmp_path / "pane.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


def _make_live_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: _ControlledProvider,
    *,
    allow_older_history: bool = False,
) -> MainWindow:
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
        staticmethod(lambda _conn, _store: provider),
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
    if not allow_older_history:
        monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    window = MainWindow(str(tmp_path / "live.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


def _wait_idle(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(
        lambda: (
            not window._data_workers_busy()
            and all(
                pane._load_state.pending_request is None
                and not pane._chart_load_timer.isActive()
                for pane in window._active_panes()
            )
        ),
        timeout=10_000,
    )


def _settle_pane(window: MainWindow, pane: ChartPane, symbol: str = "SPY") -> tuple[ChartLoadRequest, OHLCVSeries]:
    route = window._route_for_symbol(symbol)
    pane._state.symbol = symbol
    series = _bars(symbol, pane.timeframe, count=80)
    req = ChartLoadRequest(window._task_pool.next_generation(), symbol, pane.timeframe, route.connection)
    pane._load_state.requested(req)
    pane._load_state.display_fetched(series, history_complete=True)
    pane._render(series, history_complete=True)
    return req, series


@pytest.mark.parametrize(
    "phase",
    [
        ChartLoadPhase.QUEUED,
        ChartLoadPhase.LOADING,
        ChartLoadPhase.CACHED,
        ChartLoadPhase.PARTIAL,
    ],
)
def test_deactivate_mid_load_phases_cancel_drop_refresh_stop_timers_and_reload_on_activate(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: ChartLoadPhase,
) -> None:
    production_load = ChartPane._load
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    route = window._route_for_symbol("SPY")
    pane._state.symbol = "SPY"
    series = _bars("SPY", Timeframe.DAILY, count=40)
    req = ChartLoadRequest(window._task_pool.next_generation(), "SPY", Timeframe.DAILY, route.connection)
    pane._load_state.requested(req)
    if phase is ChartLoadPhase.LOADING:
        pane._load_state.dispatched()
    elif phase is ChartLoadPhase.CACHED:
        pane._load_state.dispatched()
        pane._load_state.cached_shown(
            req, series, symbol="SPY", timeframe=Timeframe.DAILY, connection=route.connection,
        )
    elif phase is ChartLoadPhase.PARTIAL:
        pane._load_state.dispatched()
        pane._load_state.recent_shown(
            req, series, symbol="SPY", timeframe=Timeframe.DAILY, connection=route.connection,
        )
        pane._history_status_message = "Loading older history..."

    cancel_event = threading.Event()
    window._task_pool.tasks[77] = SimpleNamespace(  # type: ignore[assignment]
        request=req,
        thread=SimpleNamespace(deleteLater=lambda: None),
        worker=object(),
        cancellation_event=cancel_event,
        owner=pane,
        older=False,
    )
    window._refresh_reload = RefreshReload(
        req.cache_namespace, "SPY", [req.generation], datetime.now(tz=UTC),
    )
    # Arm every pane timer and show the activity overlay.
    pane._chart_load_timer.start(60_000)
    pane._history_refresh_timer.start(60_000)
    pane._carried_overlay_timer.start(60_000)
    pane._chart._older_history_timer.start(60_000)
    pane._chart.activity_overlay.show_activity("Loading...")

    try:
        pane.deactivate()
    finally:
        window._task_pool.tasks.clear()

    assert pane.active is False
    assert cancel_event.is_set()
    assert window._refresh_reload is None
    assert pane.history_status is None
    assert pane._pending_full_reload is True
    assert not pane._chart_load_timer.isActive()
    assert not pane._history_refresh_timer.isActive()
    assert not pane._carried_overlay_timer.isActive()
    assert not pane._chart._older_history_timer.isActive()
    assert pane._chart.activity_overlay.isHidden()

    # Queued worker signals while inactive must produce no dialog, no status text, no redraw.
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(controller_module, "show_warning", lambda _p, t, m: warnings.append((t, m)))
    pane._on_chart_fetch_error(req, "stale error")
    pane._on_chart_fetch_done(req, series)
    assert warnings == []
    assert window.statusBar().currentMessage() == ""

    # Activate reloads fresh (full-reload branch) and does NOT set live_refresh_due.
    loads: list[tuple[Any, Any]] = []

    def spy_load(history_start: Any = None, **kwargs: Any) -> None:
        loads.append((history_start, kwargs))
        production_load(pane, history_start, **kwargs)

    monkeypatch.setattr(pane, "_load", spy_load)
    monkeypatch.setattr(pane._chart_load_timer, "start", lambda *_a: None)
    pane.activate()
    assert pane.active is True
    assert len(loads) == 1
    assert pane._pending_full_reload is False
    assert pane.live_refresh_due is False


def test_deactivate_during_older_history_cancels_unblocks_split_and_resumes_on_activate(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ControlledProvider()
    window = _make_live_window(provider_registry, qtbot, tmp_path, monkeypatch, provider)
    _wait_idle(qtbot, window)
    single = window._single_pane

    # Launch a real OlderHistoryWorker that blocks on provider.gate.
    req = single._load_state.current_request
    displayed = single._current_series
    assert req is not None and displayed is not None and displayed.bars
    first_ms = int(displayed.bars[0].timestamp.timestamp() * 1000)
    last_ms = int(displayed.bars[-1].timestamp.timestamp() * 1000)
    window._cache.replace_bar_fetch_coverage(
        req.cache_namespace, "SPY", Timeframe.DAILY, first_ms, last_ms,
    )
    provider.gate_older = True
    monkeypatch.setattr(single._chart, "older_history_bars_wanted", lambda: 50)
    single._on_older_history_wanted(50)
    qtbot.waitUntil(provider.gated.is_set, timeout=5_000)
    assert single.history_status == "Loading older history..."
    assert window._task_pool.older_running_for_symbol(req.cache_namespace, "SPY")

    # Toggle to split view: single deactivates, cancels its older-history task, clears status.
    window.set_split_view(True)
    assert single.active is False
    assert single.history_status is None
    assert all(
        task.cancellation_event.is_set()
        for task in window._task_pool.tasks.values()
        if task.owner is single
    )

    # Release the cancelled older-history worker: split panes must NOT stay blank!
    provider.gate_older = False
    provider.gate.set()
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_pane._current_series is not None
    assert window._right_pane._current_series is not None
    assert window._left_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert window._right_pane._load_state.phase is ChartLoadPhase.SETTLED

    # Toggling back to single activates in-place and checks older history.
    older_checks: list[bool] = []
    monkeypatch.setattr(single, "_check_older_history", lambda: older_checks.append(True))
    window.set_split_view(False)
    assert single.active is True
    assert single._load_state.phase is ChartLoadPhase.SETTLED
    assert older_checks == [True]


def test_deactivate_during_live_refresh_cancels_and_ignores_stale_signals(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    req, series = _settle_pane(window, pane, "SPY")
    vb = pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(15.0, 45.0)
    before_rect = vb.viewRect()

    cancel_event = threading.Event()
    window._task_pool.tasks[88] = SimpleNamespace(  # type: ignore[assignment]
        request=req,
        thread=SimpleNamespace(deleteLater=lambda: None),
        worker=object(),
        cancellation_event=cancel_event,
        owner=pane,
        older=False,
    )
    try:
        pane.deactivate()
    finally:
        window._task_pool.tasks.clear()

    assert cancel_event.is_set()
    assert pane._pending_full_reload is False

    # Stale live refresh signals arriving while inactive are dropped.
    pane._on_live_refresh_error(req, series)
    assert pane._live_refresh_failing is False
    assert pane.data_source_status != "error"
    pane._on_live_refresh_done(req, series, _bars("SPY", Timeframe.DAILY, count=10))
    assert pane._current_series is series

    # Activate keeps exact viewport and marks live_refresh_due.
    pane.activate()
    after_rect = vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())
    assert pane.live_refresh_due is True


def test_deactivate_during_carried_draw_hold_preserves_and_discards_carried_date_per_a3(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_load = ChartPane._load
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    _settle_pane(window, pane, "SPY")

    target_day = date(2025, 3, 10)
    pane._load_state.go_to_date_requested(
        target_day,
        int(datetime(2025, 3, 10, 0, 0, tzinfo=UTC).timestamp() * 1000),
        carried=True,
    )
    assert pane._load_state.hold_carried_draw(earliest_session=date(2026, 8, 3))
    assert pane._load_state.draw_held is True
    pane._carried_overlay_timer.start(60_000)
    pane._chart.activity_overlay.show_activity("Loading SPY daily back to Mar 10, 2025...")

    pane.deactivate()
    assert pane._pending_full_reload is True
    assert pane._load_state.carried_go_to_date == target_day
    assert not pane._carried_overlay_timer.isActive()
    assert pane._chart.activity_overlay.isHidden()

    # Same symbol on activate -> passes carried_date to _load and restarts carried go-to-date.
    carried_passed: list[date | None] = []

    def spy_load(history_start: Any = None, **kwargs: Any) -> None:
        carried_passed.append(kwargs.get("carried_date"))
        production_load(pane, history_start, **kwargs)

    monkeypatch.setattr(pane, "_load", spy_load)
    monkeypatch.setattr(pane._chart_load_timer, "start", lambda *_a: None)
    pane.activate()
    assert carried_passed == [target_day]
    assert pane._load_state.carried_go_to_date == target_day

    # Now deactivate again, change symbol while hidden -> activate MUST discard carried date (A3).
    pane.deactivate()
    pane.set_symbol("NVDA")
    carried_passed.clear()
    pane.activate()
    assert carried_passed == [None]
    assert pane._load_state.carried_go_to_date is None


def test_deactivate_during_held_merge_flushes_skips_deferred_refresh_and_defers_basis(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    route = window._route_for_symbol("SPY")
    pane._state.symbol = "SPY"
    recent = _bars("SPY", Timeframe.DAILY, count=30, start_day=date(2026, 9, 1))
    full = _bars("SPY", Timeframe.DAILY, count=60, start_day=date(2026, 8, 1))
    req = ChartLoadRequest(window._task_pool.next_generation(), "SPY", Timeframe.DAILY, route.connection)
    pane._load_state.requested(req)
    pane._load_state.dispatched()
    pane._load_state.recent_shown(
        req, recent, symbol="SPY", timeframe=Timeframe.DAILY, connection=route.connection,
    )
    pane._render(recent, history_complete=False)
    pane._load_state.defer_history_refresh()

    # Start an active drawing session so finished() holds the merge.
    pane._extensions.drawing_session = DrawingSession(
        extension_name="trend_line",
        tool_key="trend_line",
        original_params={},
        working_params={},
    )
    assert pane._extensions.interacting is True
    pane._on_chart_fetch_done(req, full)
    assert pane._load_state.held_history_merge is not None

    basis_calls: list[str] = []

    def record_basis(_route: Any, sym: str, *_a: Any, **_kw: Any) -> bool:
        basis_calls.append(sym)
        return False

    monkeypatch.setattr(window._basis_resolver, "resolve", record_basis)
    schedule_refresh_calls: list[bool] = []
    monkeypatch.setattr(pane, "_schedule_history_refresh", lambda: schedule_refresh_calls.append(True))

    pane.deactivate()

    assert pane.active is False
    assert pane._extensions.interacting is False
    assert pane._load_state.held_history_merge is None
    assert pane._load_state.phase is ChartLoadPhase.SETTLED
    assert pane._pending_full_reload is False
    assert pane._pending_basis_check is True
    assert basis_calls == []
    # Deferred history refresh must be skipped when inactive (A2).
    assert schedule_refresh_calls == []
    # Older history timer must be stopped LAST even though flush drew bars.
    assert not pane._chart._older_history_timer.isActive()

    # Activate drains _pending_basis_check and marks live_refresh_due.
    pane.activate()
    assert pane._pending_basis_check is False
    assert basis_calls == ["SPY"]
    assert pane.live_refresh_due is True


def test_failed_pane_reloads_on_show(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ControlledProvider()
    provider.fail = True
    warnings: list[tuple[str, str]] = []
    window = _make_live_window(provider_registry, qtbot, tmp_path, monkeypatch, provider)
    monkeypatch.setattr(controller_module, "show_warning", lambda _p, t, m: warnings.append((t, m)))
    _wait_idle(qtbot, window)
    single = window._single_pane
    assert single._load_state.phase is ChartLoadPhase.FAILED

    # Toggle to split view (single deactivates in FAILED -> _pending_full_reload=True).
    provider.fail = False
    window.set_split_view(True)
    assert single._pending_full_reload is True
    _wait_idle(qtbot, window)

    # Toggle back to single view -> FAILED pane reloads and settles!
    window.set_split_view(False)
    _wait_idle(qtbot, window)
    assert single._load_state.phase is ChartLoadPhase.SETTLED  # type: ignore[comparison-overlap]
    assert single._current_series is not None
    assert single._current_series.symbol == "SPY"


def test_hidden_pane_in_place_activate_drains_all_pending_flags_and_preserves_viewport(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    _settle_pane(window, pane, "SPY")
    vb = pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(20.0, 50.0)
    before_rect = vb.viewRect()

    pane.deactivate()
    pane.reload_bars()
    pane._flag_drawings_reload()
    pane.refresh_event_markers()
    pane._pending_basis_check = True
    assert pane._pending_bars_reload is True
    assert pane._pending_drawings_reload is True
    assert pane._pending_events_refresh is True
    assert pane._pending_basis_check is True

    events: list[str] = []
    real_load_for_symbol = pane._extension_store.load_for_symbol
    real_reload = pane._reload_extensions
    real_events = pane._extensions.refresh_chart_event_markers

    def spy_store(sym: str) -> None:
        events.append(f"store:{sym}")
        real_load_for_symbol(sym)

    def spy_reload(**kw: Any) -> None:
        events.append(f"reload:{kw.get('draw_bars', True)}")
        real_reload(**kw)

    def spy_events() -> set[str]:
        events.append("events")
        return real_events()

    monkeypatch.setattr(pane._extension_store, "load_for_symbol", spy_store)
    monkeypatch.setattr(pane, "_reload_extensions", spy_reload)
    monkeypatch.setattr(pane._extensions, "refresh_chart_event_markers", spy_events)
    def spy_basis(_route: Any, sym: str, *_a: Any, **_kw: Any) -> bool:
        events.append(f"basis:{sym}")
        return False

    monkeypatch.setattr(window._basis_resolver, "resolve", spy_basis)
    monkeypatch.setattr(pane, "_check_older_history", lambda: events.append("older"))

    pane.activate()
    assert pane._pending_bars_reload is False
    assert pane._pending_drawings_reload is False
    assert pane._pending_events_refresh is False
    assert pane._pending_basis_check is False
    assert "store:SPY" in events
    assert "reload:True" in events
    assert "events" in events
    assert "basis:SPY" in events
    assert events[-1] == "older"
    assert pane.live_refresh_due is True
    after_rect = vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())


def test_hidden_pane_set_symbol_clears_refresh_history_start_for_other_symbol(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    _settle_pane(window, pane, "SPY")
    ts = datetime(2025, 6, 1, 0, 0, tzinfo=UTC)

    pane.deactivate()
    pane.flag_symbol_refresh("SPY", ts)
    assert pane._pending_refresh_history_start == ("SPY", ts)

    loads: list[tuple[str | None, datetime | None]] = []
    monkeypatch.setattr(
        pane,
        "_load",
        lambda history_start=None, **_kw: loads.append((pane.symbol, history_start)),
    )

    # Activating on the same symbol passes the flagged refresh history start.
    pane.activate()
    assert loads == [("SPY", ts)]
    assert pane._pending_refresh_history_start is None

    # Switching to a different symbol while inactive clears a refresh history start for SPY.
    loads.clear()
    pane.deactivate()
    pane.flag_symbol_refresh("SPY", ts)
    pane.set_symbol("NVDA")
    assert pane.wanted_symbol == "NVDA"
    assert pane._pending_refresh_history_start is None
    pane.activate()
    assert loads == [("NVDA", None)]


def test_theme_change_while_hidden_starts_no_older_history(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ControlledProvider()
    window = _make_live_window(
        provider_registry, qtbot, tmp_path, monkeypatch, provider, allow_older_history=True,
    )
    _wait_idle(qtbot, window)
    single = window._single_pane

    # Pan single to expose the left edge so older_history_bars_wanted() > 0.
    vb = single._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(-5.0, 10.0)
    assert single._chart.older_history_bars_wanted() > 0
    _wait_idle(qtbot, window)

    # Toggle to split view (single is now hidden and inactive).
    window.set_split_view(True)
    _wait_idle(qtbot, window)
    assert single.active is False

    older_launches: list[tuple[object, bool]] = []
    real_launch = window._task_pool.launch

    def spy_launch(
        owner: object,
        request: ChartLoadRequest,
        worker: Any,
        cancellation_event: threading.Event,
        *,
        older: bool = False,
    ) -> int:
        older_launches.append((owner, older))
        return real_launch(owner, request, worker, cancellation_event, older=older)

    monkeypatch.setattr(window._task_pool, "launch", spy_launch)

    # Theme change applies to hidden single immediately (which emits sigXRangeChanged).
    window._apply_theme(window._themes["Dark"])
    assert single._chart.plot_manager._colors.background == "#16181d"

    # Fire the older-history settle timer deterministically (no sleep!) and process events.
    if single._chart._older_history_timer.isActive():
        single._chart._older_history_timer.stop()
    single._chart._check_older_history()
    QApplication.processEvents()

    assert not any(owner is single for owner, _ in older_launches)


def test_every_connected_slot_in_chart_pane_returns_at_once_while_inactive(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    req, series = _settle_pane(window, pane, "SPY")
    pane.deactivate()

    warnings: list[tuple[str, str]] = []
    dialogs: list[Any] = []
    launches: list[Any] = []
    def spy_go_to_date(*a: Any, **kw: Any) -> date | None:
        dialogs.append((a, kw))
        return None

    def spy_launch(*a: Any, **kw: Any) -> int:
        launches.append((a, kw))
        return 1

    monkeypatch.setattr(controller_module, "show_warning", lambda _p, t, m: warnings.append((t, m)))
    monkeypatch.setattr(controller_module, "ask_go_to_date", spy_go_to_date)
    monkeypatch.setattr(window._task_pool, "launch", spy_launch)

    # Exercise every connected slot & timer/signal callback while inactive.
    pane._on_older_history_wanted(50)
    pane._check_older_history()
    pane._on_go_to_date_requested()
    pane._refresh_partial_history()
    pane._show_carried_overlay()
    pane._dispatch_pending_chart_load()
    pane._on_chart_cached_ready(req, series)
    pane._on_chart_recent_ready(req, series)
    pane._on_chart_history_progress(req, 1000)
    pane._on_chart_fetch_done(req, series)
    pane._on_chart_fetch_error(req, "boom")
    pane._on_older_history_progress(req, 1000)
    pane._on_older_history_done(req, series, bar_sync.OLDER_EXHAUSTED)
    pane._on_older_history_error(req, "older boom")
    pane._on_live_refresh_done(req, series, series)
    pane._on_live_refresh_error(req, series)

    assert warnings == []
    assert dialogs == []
    assert launches == []
    assert pane._chart.activity_overlay.isHidden()
    assert window.statusBar().currentMessage() == ""


def test_stale_pane_keeps_error_status_and_viewport_across_deactivate_activate(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    route = window._route_for_symbol("SPY")
    pane._state.symbol = "SPY"
    series = _bars("SPY", Timeframe.DAILY, count=50)
    req = ChartLoadRequest(window._task_pool.next_generation(), "SPY", Timeframe.DAILY, route.connection)
    pane._load_state.requested(req)
    pane._load_state.dispatched()
    pane._load_state.cached_shown(
        req, series, symbol="SPY", timeframe=Timeframe.DAILY, connection=route.connection,
    )
    pane._render(series, history_complete=True)
    pane._on_chart_fetch_error(req, "network timeout")
    assert pane._load_state.phase is ChartLoadPhase.STALE
    error_text = pane.history_status
    assert error_text is not None and "refresh failed" in error_text

    vb = pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(10.0, 35.0)
    before_rect = vb.viewRect()

    pane.deactivate()
    assert pane.history_status == error_text
    assert pane._pending_full_reload is False

    pane.activate()
    assert pane._load_state.phase is ChartLoadPhase.STALE
    assert pane.history_status == error_text
    assert pane.live_refresh_due is True
    after_rect = vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())


def test_activate_reloads_when_route_connection_changed_while_hidden(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    _settle_pane(window, pane, "SPY")
    pane.deactivate()
    assert pane._pending_full_reload is False

    # Simulate a changed route connection for SPY while hidden.
    orig_route = window._route_for_symbol("SPY")
    other_conn = SimpleNamespace(
        connection_id="other",
        provider_name="other",
        display_name="Other",
        cache_namespace="other",
    )
    other_route = SimpleNamespace(
        connection=other_conn,
        aggregator=orig_route.aggregator,
        cache_namespace="other",
        display_name="Other",
    )
    monkeypatch.setattr(pane, "_route_for_symbol", lambda _sym: other_route)

    loads: list[bool] = []
    monkeypatch.setattr(pane, "_load", lambda *_a, **_kw: loads.append(True))
    pane.activate()
    assert loads == [True]


def test_load_deactivate_and_stop_cancel_pending_older_history_check(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_load = ChartPane._load
    window = _make_stub_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    _settle_pane(window, pane, "SPY")
    monkeypatch.setattr(ChartPane, "_load", production_load)
    monkeypatch.setattr(pane._chart_load_timer, "start", lambda *_a: None)

    older_calls: list[int] = []
    monkeypatch.setattr(pane, "_on_older_history_wanted", older_calls.append)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 250)

    pane.schedule_older_history_check()
    pane._load()
    assert not pane._older_history_check_timer.isActive()
    QApplication.processEvents()
    assert older_calls == []

    pane.schedule_older_history_check()
    pane.deactivate()
    assert not pane._older_history_check_timer.isActive()
    QApplication.processEvents()
    assert older_calls == []

    pane._active = True
    pane.schedule_older_history_check()
    pane.stop()
    assert not pane._older_history_check_timer.isActive()
    QApplication.processEvents()
    assert older_calls == []

