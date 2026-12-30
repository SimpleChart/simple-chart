import threading
import time
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Self
from types import SimpleNamespace

import pytest
from pytestqt.qtbot import QtBot

import app.controller as controller_module
from app.chart_load_state import ChartLoadPhase, ChartLoadRequest
from app.chart_pane import ChartPane
from app.controller import MainWindow
from data.history_policy import recent_history_start as _recent_history_start
from data.session import is_regular_session_timestamp
from app.state import ChartExtensionState
from data.provider.registry import ProviderRegistry
from data.cache import Cache
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.trading_hours import US_EQUITY
from data.provider.base import DataProvider
from data.provider.credentials import (
    CredentialStoreAccess,
    UnavailableCredentialStore,
)
from data.provider.routing import DataRoute
from simplechart.api import (
    ChartEvent,
    ChartExtension,
    ChartExtensionAddMode,
    ChartExtensionMutation,
    ChartExtensionRender,
    DragSession,
    HitTestResult,
    HorizontalLineRender,
    PolylineRender,
    register_extension,
)
from test_basis_change import _source_bars

_FIRST = datetime(2026, 6, 1, 13, 30, tzinfo=UTC)


def _window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    # Never touch the host OS keyring from these tests.
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(
            UnavailableCredentialStore("test"), False, "test",
        ),
    )
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    return window


def _set_route_provider(window: MainWindow, provider: DataProvider) -> None:
    route = window._selected_route
    replacement = DataRoute(
        route.registry.aggregator(route.connection, provider, window._provider_session.credential_store),
        route.connection,
        route.registry,
    )
    if window._router.fallback_route is route:
        window._router.fallback_route = replacement
    window._router.selected_route = replacement


def _series(count: int, first: datetime = _FIRST) -> OHLCVSeries:
    return OHLCVSeries(
        "XBI",
        Timeframe.MIN5,
        [
            Bar(first + timedelta(minutes=5 * i), 100.0, 101.0, 99.0, 100.5, 1_000)
            for i in range(count)
        ],
    )


def _current_request(window: MainWindow, timeframe: Timeframe = Timeframe.MIN5) -> ChartLoadRequest:
    request = window._single_pane._make_chart_load_request(
        "XBI", timeframe, window._selected_route.connection,
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = timeframe
    return request


def _view(window: MainWindow) -> list[tuple[float, float]]:
    pm = window._single_pane._chart.plot_manager
    return [
        (axis.vb.targetRect().left(), axis.vb.targetRect().right())  # type: ignore[attr-defined]
        for axis in pm._viewport_axes()
    ]


def _moving_average_keys(window: MainWindow) -> list[str]:
    return [
        key for key in window._single_pane._chart.plot_manager.active_series_keys()
        if key == "five_day_moving_average" or key.startswith("sma_")
    ]


def _phase(window: MainWindow) -> ChartLoadPhase:
    return window._single_pane._load_state.phase


def test_recent_render_then_history_merge_keeps_view_and_indicators(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    warnings: list[str] = []
    monkeypatch.setattr(controller_module, "show_warning", lambda _p, title, _m: warnings.append(title))
    request = _current_request(window)
    recent = _series(300, _FIRST + timedelta(minutes=5 * 200))
    full = _series(500)

    window._single_pane._on_chart_recent_ready(request, recent)

    assert window._single_pane._current_series is recent
    assert not window._single_pane._load_state.is_terminal(request)
    assert sorted(_moving_average_keys(window)) == ["sma_20", "sma_50"]
    assert window._data_source_status._source_dot.toolTip().endswith(": Loading older history...")
    status_bar = window.statusBar()
    assert status_bar is not None
    assert status_bar.currentMessage() == "Loading older history..."
    for axis in window._single_pane._chart.plot_manager._viewport_axes():
        axis.vb.set_range(250.0, 90.0, 290.0, 120.0)  # type: ignore[attr-defined]
    before = _view(window)

    window._single_pane._on_chart_fetch_done(request, full)

    assert window._single_pane._current_series is full
    assert window._single_pane._load_state.is_terminal(request)
    assert _view(window) == [(left + 200.0, right + 200.0) for left, right in before]
    assert sorted(_moving_average_keys(window)) == ["five_day_moving_average", "sma_20", "sma_50"]
    assert "succeeded" in window._data_source_status._source_dot.toolTip()
    assert warnings == []


def test_partial_daily_history_draws_five_day_average_at_205_bars(
    provider_registry: ProviderRegistry,
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    request = _current_request(window, Timeframe.DAILY)
    bars = _source_bars(
        Timeframe.DAILY, _FIRST - timedelta(days=300), _FIRST - timedelta(days=4),
    )[-205:]
    recent = OHLCVSeries("XBI", Timeframe.DAILY, bars[1:])
    pane._on_chart_recent_ready(request, recent)
    key = "five_day_moving_average"
    assert pane._current_series is recent and key not in _moving_average_keys(window)

    window._cache.put_bars(request.cache_namespace, "XBI", Timeframe.DAILY, bars)
    pane._on_chart_history_progress(request, _ms(bars[0]))
    qtbot.waitUntil(lambda: key in _moving_average_keys(window))
    assert pane._current_series is not None and len(pane._current_series.bars) == 205
    assert _phase(window) is ChartLoadPhase.PARTIAL


def test_stale_recent_and_history_results_are_ignored(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    old_request = _current_request(window)
    current = _current_request(window)
    window._single_pane._on_chart_recent_ready(current, _series(300))

    window._single_pane._on_chart_recent_ready(old_request, _series(50))
    window._single_pane._on_chart_fetch_done(old_request, _series(60))

    assert window._single_pane._current_series is not None
    assert len(window._single_pane._current_series.bars) == 300


def test_backfill_error_after_recent_render_shows_status_not_dialog(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    warnings: list[str] = []
    monkeypatch.setattr(controller_module, "show_warning", lambda _p, title, _m: warnings.append(title))
    request = _current_request(window)
    window._single_pane._on_chart_recent_ready(request, _series(300))

    window._single_pane._on_chart_fetch_error(request, "network down")

    assert warnings == []
    assert window._single_pane._load_state.is_terminal(request)
    assert "failed" in window._data_source_status._source_dot.toolTip()
    status_bar = window.statusBar()
    assert status_bar is not None
    assert "older history" in status_bar.currentMessage().lower()
    assert sorted(_moving_average_keys(window)) == ["sma_20", "sma_50"]


_FINISHED_DRAG_TIMESTAMPS: list[int | None] = []


class _InterimDragTool(ChartExtension):
    """Interim-safe toolbar drawing that records where a drag finishes."""

    def name(self) -> str:
        return "test_interim_drag_tool"

    def label(self) -> str:
        return "Test Interim Drag Tool"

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
                    key="test_interim_drag_line", y_value=100.0, label="Test",
                    color="#ffffff", line_width=1.0,
                )
            ]
        )

    def hit_test(
        self, series: OHLCVSeries, params: dict[str, Any], event: ChartEvent,
        visible_keys: set[str],
    ) -> HitTestResult | None:
        if "test_interim_drag_line" not in visible_keys:
            return None
        return HitTestResult(self.name(), "test_interim_drag_line")

    def finish_drag(
        self, series: OHLCVSeries, session: DragSession, event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        _FINISHED_DRAG_TIMESTAMPS.append(event.timestamp_ms)
        return None


register_extension(_InterimDragTool)


def test_history_merge_is_held_during_real_drag_and_applied_once_after(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = _current_request(window)
    recent = _series(300, _FIRST + timedelta(minutes=5 * 200))
    full = _series(500)
    window._single_pane._on_chart_recent_ready(request, recent)
    window._single_pane._state.extensions.append(
        ChartExtensionState(name="test_interim_drag_tool", params={})
    )
    window._single_pane._reload_extensions(draw_bars=False)
    _FINISHED_DRAG_TIMESTAMPS.clear()

    merges: list[OHLCVSeries] = []
    apply_merge = window._single_pane._apply_history_merge

    def record_merge(series: OHLCVSeries, history_complete: bool = True) -> None:
        merges.append(series)
        apply_merge(series, history_complete)

    monkeypatch.setattr(window._single_pane, "_apply_history_merge", record_merge)

    assert window._single_pane._extensions.on_drag_start(10.0, 100.0, 1.0, 1.0)
    window._single_pane._on_chart_fetch_done(request, full)
    assert window._single_pane._current_series is recent
    assert merges == []
    window._single_pane._extensions.on_drag_move(12.0, 100.0, 1.0, 1.0)
    window._single_pane._extensions.on_drag_finish(12.0, 100.0, 1.0, 1.0)

    # The drag resolved its timestamp against the series it started on.
    expected = int(recent.bars[12].timestamp.timestamp() * 1000)
    assert _FINISHED_DRAG_TIMESTAMPS == [expected]
    assert window._single_pane._current_series is full
    window._single_pane._flush_held_history_merge()
    assert window._single_pane._current_series is full

    assert merges == [full]


def test_held_history_merge_is_discarded_after_navigation(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = _current_request(window)
    window._single_pane._on_chart_recent_ready(request, _series(300))
    window._single_pane._extension_runtime._drag_session = object()  # type: ignore[assignment]
    window._single_pane._on_chart_fetch_done(request, _series(500))

    window._single_pane._state.symbol = "SPY"
    window._single_pane._load()
    window._single_pane._extension_runtime._drag_session = None
    window._single_pane._flush_held_history_merge()

    assert window._single_pane._load_state.held_history_merge is None
    assert window._single_pane._current_series is None or window._single_pane._current_series.symbol == "XBI"
    assert window._single_pane._current_series is None or len(window._single_pane._current_series.bars) == 300


def test_interim_reload_does_not_prepend_partially_backfilled_bars(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = _current_request(window)
    full = _series(500, (datetime.now(tz=UTC) - timedelta(days=3)).replace(second=0, microsecond=0))
    recent = OHLCVSeries("XBI", Timeframe.MIN5, full.bars[200:])
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.MIN5, full.bars)
    window._single_pane._on_chart_recent_ready(request, recent)

    window._single_pane._reload_extensions()

    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars[0].timestamp == recent.bars[0].timestamp
    assert sorted(_moving_average_keys(window)) == ["sma_20", "sma_50"]


def _production_recent_start(window: MainWindow, now: datetime) -> datetime:
    hours = window._route_for_symbol("XBI").aggregator.trading_hours("XBI")
    return _recent_history_start(
        Timeframe.MIN5,
        now - timedelta(days=600),
        now,
        window._single_pane._extensions.lookback_bars_for("XBI", Timeframe.MIN5, hours),
        hours=US_EQUITY,
    )


class _GatedPagedProvider(DataProvider):
    """Paged 5m provider whose backfill (pre-recent) requests wait on a gate."""

    def __init__(self, recent_start: datetime) -> None:
        self.recent_start = recent_start
        self.gate = threading.Event()

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.DAILY:
            return []
        if end <= self.recent_start:
            assert self.gate.wait(10)
        bars: list[Bar] = []
        slot = start.replace(second=0, microsecond=0)
        slot -= timedelta(minutes=slot.minute % 5)
        while slot < end:
            if slot >= start and is_regular_session_timestamp(slot):
                bars.append(Bar(slot, 100.0, 101.0, 99.0, 100.5, 1_000))
            slot += timedelta(minutes=5)
        return bars

    def history_page_span(self, timeframe: Timeframe) -> timedelta | None:
        return timedelta(days=30) if timeframe.is_intraday else None

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.DAILY]


class _FixedDateTime(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        return cls(2026, 6, 10, 18, 2, tzinfo=UTC).astimezone(tz)


def test_production_load_renders_recent_window_before_backfill_completes(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(controller_module, "datetime", _FixedDateTime)
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = _FixedDateTime.now(UTC)
    recent_start = _production_recent_start(window, now)
    provider = _GatedPagedProvider(recent_start)
    _set_route_provider(window, provider)
    monkeypatch.setattr(controller_module, "show_warning", lambda *_args: None)
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5

    window._single_pane._load()

    try:
        qtbot.waitUntil(lambda: window._single_pane._current_series is not None, timeout=10_000)
        recent = window._single_pane._current_series
        assert recent is not None
        assert recent.bars[0].timestamp >= recent_start
        assert _phase(window) is ChartLoadPhase.PARTIAL
        # The default SMAs render on the recent window.
        assert sorted(_moving_average_keys(window)) == ["five_day_moving_average", "sma_20", "sma_50"]
    finally:
        provider.gate.set()
    qtbot.waitUntil(lambda: _phase(window) is ChartLoadPhase.SETTLED, timeout=10_000)
    final = window._single_pane._current_series
    assert final is not None and final.bars[0].timestamp < recent_start
    assert sorted(_moving_average_keys(window)) == ["five_day_moving_average", "sma_20", "sma_50"]
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=10_000)
    with Cache(window._db_path, registry=provider_registry) as cache:
        coverage = cache.get_bar_fetch_coverage(
            window._selected_route.cache_namespace, "XBI", Timeframe.MIN5,
        )
    assert coverage is not None
    # Friday's 600-day cutoff is after the open, so history starts Monday.
    assert coverage == (
        int(datetime(2024, 10, 21, 13, 30, tzinfo=UTC).timestamp() * 1000),
        int(datetime(2026, 6, 10, 18, 0, tzinfo=UTC).timestamp() * 1000),
    )
    assert final.bars[0].timestamp == datetime(2024, 10, 21, 13, 30, tzinfo=UTC)


def test_replacement_load_does_not_reveal_partial_cache_as_complete(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    monkeypatch.setattr(window._single_pane, "_chart_load_timer", _InertTimer())
    request = _current_request(window)
    full = _series(500, (datetime.now(tz=UTC) - timedelta(days=3)).replace(second=0, microsecond=0))
    recent = OHLCVSeries("XBI", Timeframe.MIN5, full.bars[200:])
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.MIN5, full.bars)
    window._single_pane._on_chart_recent_ready(request, recent)

    # Reload the same chart; the replacement load stays pending.
    window._single_pane._load()
    window._single_pane._reload_extensions()

    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars[0].timestamp == recent.bars[0].timestamp
    assert sorted(_moving_average_keys(window)) == ["sma_20", "sma_50"]


def test_failed_load_preserves_settled_daily_trend_line_and_smas_on_reload(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    monkeypatch.setattr(window._single_pane, "_chart_load_timer", _InertTimer())
    monkeypatch.setattr(controller_module, "show_warning", lambda *_args: None)

    today = datetime.now(tz=UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    daily_bars: list[Bar] = []
    day = today - timedelta(days=100)
    while len(daily_bars) < 60:
        if day.weekday() < 5:
            daily_bars.append(Bar(day, 100.0, 102.0, 99.0, 101.0, 10_000))
        day += timedelta(days=1)
    daily = OHLCVSeries("XBI", Timeframe.DAILY, daily_bars)
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.DAILY, daily.bars)

    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    first_request = window._single_pane._load_state.dispatched()
    assert first_request is not None
    window._single_pane._on_chart_fetch_done(first_request, daily)
    assert _phase(window) is ChartLoadPhase.SETTLED
    assert window._single_pane._load_state.displayed_history_complete is True

    window._single_pane._extensions.on_drawing_tool_selected("trend_line")
    window._single_pane._extensions.on_bar_clicked(10.0, 100.0, 1.0, 1.0)
    window._single_pane._extensions.on_bar_clicked(40.0, 101.0, 1.0, 1.0)

    def trend_line_keys() -> list[str]:
        return [
            key
            for key, kind in window._single_pane._chart.plot_manager.drawn_renders()
            if kind is PolylineRender and key.startswith("trend_line")
        ]

    assert len(trend_line_keys()) == 1
    assert sorted(_moving_average_keys(window)) == ["five_day_moving_average", "sma_20", "sma_50"]

    # Next load fails while LOADING; displayed series is still the settled Daily chart.
    window._single_pane._load()
    second_request = window._single_pane._load_state.dispatched()
    assert second_request is not None
    window._single_pane._on_chart_fetch_error(second_request, "network down")
    assert _phase(window) is ChartLoadPhase.FAILED
    assert window._single_pane._load_state.displayed_history_complete is True

    window._single_pane._reload_extensions()

    assert len(trend_line_keys()) == 1
    assert sorted(_moving_average_keys(window)) == ["five_day_moving_average", "sma_20", "sma_50"]


class _InertTimer:
    def start(self) -> None:
        pass

    def isActive(self) -> bool:
        return False

    def stop(self) -> None:
        pass


def test_load_timing_log_records_production_load_steps(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIMPLECHART_LOAD_TIMING", "1")
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = datetime.now(tz=UTC)
    provider = _GatedPagedProvider(_production_recent_start(window, now))
    _set_route_provider(window, provider)
    real_clear = window._single_pane._chart.clear_all

    def slow_clear() -> None:
        time.sleep(0.2)  # work after the user action must count
        real_clear()

    monkeypatch.setattr(window._single_pane._chart, "clear_all", slow_clear)
    monkeypatch.setattr(controller_module, "show_warning", lambda *_args: None)
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5

    window._single_pane._load()
    generation = window._single_pane._load_state.generation
    # Hold the backfill until the recent render's event-loop marker is logged.
    qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.PARTIAL, timeout=10_000)
    qtbot.wait(50)
    provider.gate.set()
    qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
                    and window._single_pane._current_series is not None
                    and not window._chart_load_tasks, timeout=10_000)
    qtbot.wait(50)
    window._load_timing.close()

    lines = (tmp_path / "diagnostics" / "load-timing.log").read_text().splitlines()
    steps = [line.split(" ")[4] for line in lines if f" gen={generation} " in line]
    expected = [
        "load_requested", "dispatched", "worker_started", "provider_ready",
        "daily_refs_done", "recent_fetched", "recent_delivered", "render_done", "event_loop_resumed",
        "history_fetched", "history_delivered", "merge_done",
    ]
    assert [step for step in steps if step in expected] == expected
    for line in lines:
        assert len(line.split(" ")) == 6
    load_requested_ms = int(
        next(line for line in lines if f" gen={generation} " in line and "load_requested" in line)
        .split(" ")[5][1:-2]
    )
    assert load_requested_ms >= 200


def test_new_symbol_load_requests_the_quote_once(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    quote_requests: list[str | None] = []
    monkeypatch.setattr(
        window, "_refresh_level1", lambda: quote_requests.append(window._single_pane._state.symbol),
    )
    monkeypatch.setattr(window._single_pane, "_chart_load_timer", _InertTimer())
    window._quotes._level1_symbol = "SPY"
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5

    window._single_pane._load()  # symbol changed: the click refreshes the quote
    request = window._single_pane._load_state.current_request
    assert request is not None
    window._single_pane._on_chart_recent_ready(request, _series(300, _FIRST + timedelta(minutes=5 * 200)))
    window._single_pane._on_chart_fetch_done(request, _series(500))

    assert quote_requests == ["XBI"]


def test_timeframe_switch_still_refreshes_the_quote_after_load(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    quote_requests: list[str | None] = []
    monkeypatch.setattr(
        window, "_refresh_level1", lambda: quote_requests.append(window._single_pane._state.symbol),
    )
    monkeypatch.setattr(window._single_pane, "_chart_load_timer", _InertTimer())
    window._quotes._level1_symbol = "XBI"
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5

    window._single_pane._load()  # same symbol: no quote request on click
    request = window._single_pane._load_state.current_request
    assert request is not None
    window._single_pane._on_chart_fetch_done(request, _series(300))

    assert quote_requests == ["XBI"]


class _HistoryAnchorProbe(ChartExtension):
    """Anchored like AVWAP: omits anchors older than the loaded bars."""

    def name(self) -> str:
        return "test_history_anchor_probe"

    def label(self) -> str:
        return "Test History Anchor Probe"

    def default_params(self) -> dict[str, Any]:
        return {"anchors_ms": []}

    def history_lookback_days(self, params: dict[str, Any]) -> int | None:
        return 0

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, Any]:
        return {}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        first_ms = int(series.bars[0].timestamp.timestamp() * 1000)
        anchors: list[int] = params["anchors_ms"]
        unloaded = [
            ms for ms in anchors
            if not params.get("_history_complete", True) and ms < first_ms
        ]
        return ChartExtensionRender(
            horizontal_lines=[
                HorizontalLineRender(
                    key=f"probe_{ms}", y_value=100.0, label="Probe",
                    color="#ffffff", line_width=1.0,
                )
                for ms in anchors
                if ms not in unloaded
            ],
            pending_history_start_ms=max(unloaded, default=None),
        )


register_extension(_HistoryAnchorProbe)


def _ms(bar: Bar) -> int:
    return int(bar.timestamp.timestamp() * 1000)


def _probe_keys(window: MainWindow) -> list[str]:
    probe = window._single_pane._state.get_extension("test_history_anchor_probe")
    return [] if probe is None else sorted(probe.series_keys)


def _interim_with_probe(
    window: MainWindow,
    full: OHLCVSeries,
    anchors: list[Bar],
) -> Any:
    request = _current_request(window)
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.MIN5, full.bars)
    window._single_pane._on_chart_recent_ready(
        request, OHLCVSeries("XBI", Timeframe.MIN5, full.bars[200:]),
    )
    window._single_pane._state.extensions.append(
        ChartExtensionState(
            name="test_history_anchor_probe",
            params={"anchors_ms": [_ms(bar) for bar in anchors]},
        )
    )
    window._single_pane._reload_extensions(draw_bars=False)
    return request


def test_history_progress_renders_content_once_its_history_arrives(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(500)
    request = _interim_with_probe(window, full, [full.bars[100]])
    assert _probe_keys(window) == []
    assert window._single_pane._extension_runtime.pending_history_start_ms == _ms(full.bars[100])
    before = _view(window)

    # Committed history that stops short of the anchor changes nothing.
    window._single_pane._on_chart_history_progress(request, _ms(full.bars[150]))
    assert not window._single_pane._history_refresh_timer.isActive()

    window._single_pane._on_chart_history_progress(request, _ms(full.bars[50]))
    qtbot.waitUntil(lambda: _probe_keys(window) != [], timeout=5_000)

    assert _probe_keys(window) == [f"probe_{_ms(full.bars[100])}"]
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars[0].timestamp == full.bars[50].timestamp
    # Still interim: the full window has not arrived.
    assert window._single_pane._load_state.is_partial_request(request)
    assert window._single_pane._load_state.displayed_history_complete is False
    assert _view(window) == [(left + 150.0, right + 150.0) for left, right in before]

    window._single_pane._on_chart_fetch_done(request, full)
    assert window._single_pane._current_series is full
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED


def test_history_progress_re_renders_at_most_once_per_interval(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(500)
    request = _interim_with_probe(window, full, [full.bars[100], full.bars[20]])
    clock = {"now": 100.0}
    monkeypatch.setattr(controller_module, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    scheduled: list[int] = []

    class ManualTimer:
        active = False

        def start(self, delay: int) -> None:
            scheduled.append(delay)
            self.active = True

        def isActive(self) -> bool:
            return self.active

        def stop(self) -> None:
            self.active = False

    timer = ManualTimer()
    monkeypatch.setattr(window._single_pane, "_history_refresh_timer", timer)
    merges: list[OHLCVSeries] = []
    apply_merge = window._single_pane._apply_history_merge

    def record_merge(series: OHLCVSeries, history_complete: bool = True) -> None:
        merges.append(series)
        apply_merge(series, history_complete)

    monkeypatch.setattr(window._single_pane, "_apply_history_merge", record_merge)
    window._single_pane._on_chart_history_progress(request, _ms(full.bars[50]))
    assert scheduled == [0]
    assert merges == []
    timer.stop()
    window._single_pane._refresh_partial_history()
    assert len(merges) == 1
    assert len(_probe_keys(window)) == 1

    clock["now"] = 100.25
    window._single_pane._on_chart_history_progress(request, _ms(full.bars[10]))
    window._single_pane._on_chart_history_progress(request, _ms(full.bars[0]))
    assert scheduled == [0, 750]
    assert len(merges) == 1

    clock["now"] = 101.0
    timer.stop()
    window._single_pane._refresh_partial_history()
    assert len(merges) == 2
    assert len(_probe_keys(window)) == 2
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars[0].timestamp == full.bars[0].timestamp


def test_history_progress_waits_for_a_drag_to_finish(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(500)
    request = _interim_with_probe(window, full, [full.bars[100]])
    displayed = window._single_pane._current_series
    window._single_pane._extension_runtime._drag_session = object()  # type: ignore[assignment]

    window._single_pane._on_chart_history_progress(request, _ms(full.bars[50]))
    qtbot.waitUntil(lambda: window._single_pane._load_state.history_refresh_deferred, timeout=5_000)
    assert window._single_pane._current_series is displayed

    window._single_pane._extension_runtime._drag_session = None
    window._single_pane._flush_held_history_merge()
    qtbot.waitUntil(lambda: _probe_keys(window) != [], timeout=5_000)


def test_stale_history_progress_is_ignored(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(500)
    request = _interim_with_probe(window, full, [full.bars[100]])
    stale = window._single_pane._make_chart_load_request(
        "XBI", Timeframe.MIN5, window._selected_route.connection,
    )
    assert stale != request

    window._single_pane._on_chart_history_progress(stale, _ms(full.bars[0]))

    assert not window._single_pane._history_refresh_timer.isActive()
    assert window._single_pane._load_state.history_progress_ms is None


def test_history_progress_fills_exposed_left_gap_without_pending_anchor(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(790)
    request = _current_request(window)
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.MIN5, full.bars)
    window._single_pane._on_chart_recent_ready(
        request, OHLCVSeries("XBI", Timeframe.MIN5, full.bars[200:]),
    )
    assert window._single_pane._extension_runtime.pending_history_start_ms is None

    # Zoom/pan left past bar 0 so empty space is visible on the left.
    price_vb: Any = window._single_pane._chart.plot_manager.price_viewbox()
    price_vb.setXRange(-80.0, 150.0, padding=0)
    before = _view(window)

    window._single_pane._on_chart_history_progress(request, _ms(full.bars[100]))
    qtbot.waitUntil(
        lambda: (
            window._single_pane._current_series is not None
            and window._single_pane._current_series.bars[0].timestamp == full.bars[100].timestamp
        ),
        timeout=5_000,
    )

    assert window._single_pane._load_state.is_partial_request(request)
    assert window._single_pane._load_state.displayed_history_complete is False
    assert _view(window) == [(left + 100.0, right + 100.0) for left, right in before]


def test_scrolling_left_during_backfill_merges_already_committed_chunks(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    full = _series(500)
    request = _current_request(window)
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(namespace, "XBI", Timeframe.MIN5, full.bars)
    window._single_pane._on_chart_recent_ready(
        request, OHLCVSeries("XBI", Timeframe.MIN5, full.bars[200:]),
    )

    # Chunk arrives while the initial view is full (no blank left gap yet).
    window._single_pane._on_chart_history_progress(request, _ms(full.bars[100]))
    assert not window._single_pane._history_refresh_timer.isActive()
    assert window._single_pane._current_series is not None
    assert len(window._single_pane._current_series.bars) == 300

    # User scrolls/zooms near bar 0 (before exposing blank space); already-committed chunk merges.
    price_vb: Any = window._single_pane._chart.plot_manager.price_viewbox()
    price_vb.setXRange(10.0, 210.0, padding=0)
    window._single_pane._on_older_history_wanted(200)
    qtbot.waitUntil(
        lambda: (
            window._single_pane._current_series is not None
            and window._single_pane._current_series.bars[0].timestamp == full.bars[100].timestamp
        ),
        timeout=5_000,
    )
    assert window._single_pane._load_state.displayed_history_complete is False


class _CutGatedPagedProvider(_GatedPagedProvider):
    """Backfill chunks reaching before `cut` wait on the gate."""

    def __init__(self, cut: datetime) -> None:
        # The parent gates requests ending before recent_start; an epoch
        # recent_start disables that so only `cut` decides.
        super().__init__(datetime(1970, 1, 1, tzinfo=UTC))
        self.cut = cut

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        if timeframe != Timeframe.DAILY and start < self.cut:
            assert self.gate.wait(10)
        return super().fetch_bars(symbol, timeframe, start, end)


def test_production_backfill_progress_renders_anchored_content_before_completion(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = datetime.now(tz=UTC)
    recent_start = _production_recent_start(window, now)
    # The newest backfill chunk spans the 30 days before recent_start; the
    # anchor sits inside it and every older chunk waits on the gate.
    anchor = recent_start - timedelta(days=10)
    provider = _CutGatedPagedProvider(recent_start - timedelta(days=40))
    _set_route_provider(window, provider)
    monkeypatch.setattr(controller_module, "show_warning", lambda *_args: None)
    monkeypatch.setattr(
        controller_module,
        "INITIAL_EXTENSIONS",
        [
            *controller_module.INITIAL_EXTENSIONS,
            (
                "test_history_anchor_probe",
                {"anchors_ms": [int(anchor.timestamp() * 1000)]},
            ),
        ],
    )
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5
    received_ms: list[int] = []
    production_progress = window._single_pane._on_chart_history_progress

    def record_progress(request: Any, earliest_ms: int) -> None:
        received_ms.append(earliest_ms)
        production_progress(request, earliest_ms)

    # The worker connects to this attribute when the load is dispatched.
    monkeypatch.setattr(window._single_pane, "_on_chart_history_progress", record_progress)

    window._single_pane._load()

    qtbot.waitUntil(lambda: _probe_keys(window) != [], timeout=10_000)
    assert _phase(window) is ChartLoadPhase.PARTIAL
    displayed = window._single_pane._current_series
    assert displayed is not None and displayed.bars[0].timestamp <= anchor

    provider.gate.set()
    qtbot.waitUntil(lambda: _phase(window) is ChartLoadPhase.SETTLED, timeout=10_000)
    final = window._single_pane._current_series
    assert final is not None and final.bars[0].timestamp < displayed.bars[0].timestamp
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=10_000)
    # Progress values cross the real worker signal intact: each is the UTC-ms
    # start of a committed chunk, older than the last, inside the history the
    # load fetched (a chunk may start up to a weekend before its first bar).
    oldest_ms = _ms(final.bars[0]) - int(timedelta(days=7).total_seconds() * 1000)
    newest_ms = int(recent_start.timestamp() * 1000)
    assert received_ms
    assert received_ms == sorted(received_ms, reverse=True)
    assert len(set(received_ms)) == len(received_ms)
    assert all(oldest_ms <= ms <= newest_ms for ms in received_ms)


def test_history_progress_signal_carries_utc_ms_timestamps_intact(
    provider_registry: ProviderRegistry,
) -> None:
    from app.chart_workers import FetchWorker

    worker = FetchWorker(
        db_path=":memory:",
        aggregator=object(),  # type: ignore[arg-type]
        request=object(),  # type: ignore[arg-type]
        registry=provider_registry,
    )
    received: list[tuple[object, int]] = []
    worker.history_progress.connect(
        lambda request, earliest_ms: received.append((request, earliest_ms))
    )

    worker._emit_history_progress(1_794_240_000_000)

    assert [ms for _request, ms in received] == [1_794_240_000_000]
