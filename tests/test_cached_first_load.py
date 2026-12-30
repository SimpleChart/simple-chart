"""
Offline tests for Part C: cached bars first, STALE recovery, Go to Date in
CACHED/STALE, drag-held results, and status-bar restore.

Reuses the existing fake providers and blocking patterns from
tests/test_basis_change.py, tests/test_live_refresh.py, and
tests/test_recent_first_load.py.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest

import app.controller as controller_module
import indicators.avwap  # noqa: F401
import indicators.sma  # noqa: F401
import tools.horizontal_line  # noqa: F401
from app.chart_load_state import ChartLoadPhase, ChartLoadRequest
from app.chart_workers import FetchWorker
from app.controller import MainWindow
from app.load_timing import LoadTimingLog
from chart.window import ChartWidget
from data import history_policy
from data.adjustment import BasisChange, BasisChangeChoice
from data.aggregator import Aggregator
from data.cache import Cache
from data.models import Bar, BarCorrection, OHLCVSeries, Timeframe
from data.provider.credentials import UnavailableCredentialStore
from data.provider.registry import FALLBACK_PROVIDER as YFINANCE_CONNECTION_ID
from data.trading_hours import US_EQUITY
from provider_support import startup_registry
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID
from providers.yahoo import PROVIDER as YAHOO
from simplechart.api import ChartExtensionMutation
from tools.horizontal_line.models import HorizontalLineRecord
from test_basis_change import (
    ET,
    _ALPACA,
    _ALPACA_FETCH_START,
    _DAILY_START,
    _NOW,
    _SYMBOL,
    _WEDNESDAY,
    _WEDNESDAY_CLOSE,
    _YAHOO,
    _YAHOO_LIMIT,
    _AdjustedSource,
    _Prompts,
    _at as _basis_at,
    _bar,
    _bars,
    _ms,
    _seed,
    _settled,
    _show,
    _window,
)
from test_live_refresh import (
    _MONDAY,
    _LiveSource,
    _at,
    _clock,
    _poll,
    _source_status,
    _view,
)


def _seed_symbol(
    db_path: Path,
    symbol: str,
    timeframe: Timeframe,
    bars: list[Bar],
    coverage_start: datetime,
    coverage_end: datetime,
    namespace: str = _YAHOO,
) -> None:
    with Cache(str(db_path), registry=startup_registry()) as cache:
        cache.put_bars(namespace, symbol, timeframe, bars)
        cache.replace_bar_fetch_coverage(
            namespace,
            symbol,
            timeframe,
            _ms(coverage_start),
            _ms(coverage_end),
        )


def _status_text(window: MainWindow) -> str:
    status_bar = window.statusBar()
    assert status_bar is not None
    return status_bar.currentMessage()


def _phase(window: MainWindow) -> ChartLoadPhase:
    return window._single_pane._load_state.phase


def _run_fetch_worker(
    db_path: Path,
    aggregator: Aggregator,
    request: ChartLoadRequest,
    now: datetime,
) -> tuple[list[OHLCVSeries], list[OHLCVSeries], list[str]]:
    worker = FetchWorker(
        str(db_path),
        aggregator,
        request,
        registry=startup_registry(),
        clock=lambda: now,
    )
    cached_emitted: list[OHLCVSeries] = []
    finished_emitted: list[OHLCVSeries] = []
    errors: list[str] = []
    worker.cached_ready.connect(lambda _req, series: cached_emitted.append(series))
    worker.finished.connect(lambda _req, series: finished_emitted.append(series))
    worker.error.connect(lambda _req, msg: errors.append(msg))
    worker.run()
    return cached_emitted, finished_emitted, errors


def _make_drag_active(monkeypatch: pytest.MonkeyPatch, window: MainWindow) -> list[bool]:
    state = [True]
    monkeypatch.setattr(
        type(window._single_pane._extension_runtime),
        "drag_active",
        property(lambda _self: state[0]),
    )
    return state


# ----------------------------------------------------------------------
# Eligibility rules 1-6 (not eligible & edge cases)
# ----------------------------------------------------------------------


def test_not_eligible_cases_emit_no_cached_ready(tmp_path: Path) -> None:
    registry = startup_registry()
    conn = registry.build_connection(YFINANCE_CONNECTION_ID)
    source = _AdjustedSource(_YAHOO_LIMIT)
    aggregator = registry.aggregator(conn, source, UnavailableCredentialStore("test"))
    now = _NOW
    end_5m = history_policy.history_end(Timeframe.MIN5, aggregator, now)
    start_5m = history_policy.history_start(Timeframe.MIN5, aggregator, end_5m, US_EQUITY)
    bars_5m = _bars(Timeframe.MIN5, start_5m.astimezone(ET).date(), _WEDNESDAY)
    assert len(bars_5m) >= history_policy.INITIAL_VISIBLE_BARS

    # 1. Refresh reload (request.history_start is not None).
    db = tmp_path / "refresh_reload.db"
    _seed(db, Timeframe.MIN5, bars_5m, start_5m, _WEDNESDAY_CLOSE)
    req = ChartLoadRequest(1, _SYMBOL, Timeframe.MIN5, conn, history_start=start_5m)
    cached, finished, errors = _run_fetch_worker(db, aggregator, req, now)
    assert cached == [] and len(finished) == 1 and errors == []

    # 2. Partial Yahoo 5m, Daily, and Weekly caches (coverage starts after history_start).
    for tf, partial_start in (
        (Timeframe.MIN5, start_5m + timedelta(days=5)),
        (Timeframe.DAILY, datetime(2026, 6, 1, tzinfo=ET)),
        (Timeframe.WEEKLY, datetime(2026, 6, 1, tzinfo=ET)),
    ):
        db = tmp_path / f"partial_{tf.value}.db"
        partial_bars = _bars(tf, partial_start.astimezone(ET).date(), _WEDNESDAY)
        _seed(db, tf, partial_bars, partial_start, _WEDNESDAY_CLOSE)
        req = ChartLoadRequest(1, _SYMBOL, tf, conn)
        cached, finished, errors = _run_fetch_worker(db, aggregator, req, now)
        assert cached == [], f"partial {tf.value} should not emit cached_ready"
        assert len(finished) == 1 and errors == []

    # 3. Rewound Yahoo 5m, Daily, and Weekly caches.
    for tf in (Timeframe.MIN5, Timeframe.DAILY, Timeframe.WEEKLY):
        db = tmp_path / f"rewound_{tf.value}.db"
        tf_end = history_policy.history_end(tf, aggregator, now)
        tf_start = history_policy.history_start(tf, aggregator, tf_end, US_EQUITY)
        tf_bars = _bars(tf, tf_start.astimezone(ET).date(), _WEDNESDAY)
        _seed(db, tf, tf_bars, tf_start, _WEDNESDAY_CLOSE)
        starts = history_policy.refresh_history_starts(aggregator, _SYMBOL, now)
        with Cache(str(db), registry=registry) as cache:
            cache.rewind_symbol_history(
                _YAHOO,
                _SYMBOL,
                history_policy.rewind_boundaries(starts),
                (),
                hours=US_EQUITY,
            )
        req = ChartLoadRequest(1, _SYMBOL, tf, conn)
        cached, finished, errors = _run_fetch_worker(db, aggregator, req, now)
        assert cached == [], f"rewound {tf.value} should not emit cached_ready"
        assert len(finished) == 1 and errors == []

    # 4. Partially materialized 39m/65m (base reaches history_start, target starts later,
    #    and target reaches history_start while base starts later).
    for tf in (Timeframe.MIN39, Timeframe.MIN65):
        synth_all = aggregator.synthesize_cached_bars(bars_5m, tf, US_EQUITY)
        db_target_short = tmp_path / f"partial_target_{tf.value}.db"
        _seed(db_target_short, Timeframe.MIN5, bars_5m, start_5m, _WEDNESDAY_CLOSE)
        _seed(
            db_target_short,
            tf,
            synth_all[10:],
            start_5m + timedelta(days=3),
            _WEDNESDAY_CLOSE,
        )
        cached, finished, errors = _run_fetch_worker(
            db_target_short, aggregator, ChartLoadRequest(1, _SYMBOL, tf, conn), now,
        )
        assert cached == [] and len(finished) == 1 and errors == []

        db_base_short = tmp_path / f"partial_base_{tf.value}.db"
        _seed(
            db_base_short,
            Timeframe.MIN5,
            bars_5m[200:],
            start_5m + timedelta(days=5),
            _WEDNESDAY_CLOSE,
        )
        _seed(db_base_short, tf, synth_all, start_5m, _WEDNESDAY_CLOSE)
        cached, finished, errors = _run_fetch_worker(
            db_base_short, aggregator, ChartLoadRequest(1, _SYMBOL, tf, conn), now,
        )
        assert cached == [] and len(finished) == 1 and errors == []

    # 5. Legacy target coverage on 39m (unaligned coverage_end).
    db_legacy = tmp_path / "legacy_39m.db"
    synth_39 = aggregator.synthesize_cached_bars(bars_5m, Timeframe.MIN39, US_EQUITY)
    legacy_end = datetime(2026, 10, 21, 15, 57, tzinfo=ET)
    _seed(db_legacy, Timeframe.MIN5, bars_5m, start_5m, _WEDNESDAY_CLOSE)
    _seed(db_legacy, Timeframe.MIN39, synth_39, start_5m, legacy_end)
    cached, finished, errors = _run_fetch_worker(
        db_legacy, aggregator, ChartLoadRequest(1, _SYMBOL, Timeframe.MIN39, conn), now,
    )
    assert cached == [] and len(finished) == 1 and errors == []

    # 6. Coverage end older than 5 days (intraday), 10 (Daily), 14 (Weekly).
    for tf, age in (
        (Timeframe.MIN5, timedelta(days=5, minutes=1)),
        (Timeframe.DAILY, timedelta(days=10, minutes=1)),
        (Timeframe.WEEKLY, timedelta(days=14, minutes=1)),
    ):
        db = tmp_path / f"stale_age_{tf.value}.db"
        tf_end = history_policy.history_end(tf, aggregator, now)
        tf_start = history_policy.history_start(tf, aggregator, tf_end, US_EQUITY)
        tf_bars = _bars(tf, tf_start.astimezone(ET).date(), _WEDNESDAY)
        _seed(db, tf, tf_bars, tf_start, tf_end - age)
        cached, finished, errors = _run_fetch_worker(
            db, aggregator, ChartLoadRequest(1, _SYMBOL, tf, conn), now,
        )
        assert cached == [], f"expired {tf.value} should not emit cached_ready"
        assert len(finished) == 1 and errors == []

    # 7. Empty cache (valid coverage, zero bars).
    db_empty = tmp_path / "empty_bars.db"
    _seed(db_empty, Timeframe.DAILY, [], datetime(2016, 1, 1, tzinfo=UTC), _WEDNESDAY_CLOSE)
    cached, finished, errors = _run_fetch_worker(
        db_empty, aggregator, ChartLoadRequest(1, _SYMBOL, Timeframe.DAILY, conn), now,
    )
    assert cached == [] and len(finished) == 1 and errors == []

    # 8. Intraday cache under 200 bars (199 bars -> no cached_ready; 200 -> cached_ready).
    db_short = tmp_path / "short_intraday.db"
    _seed(db_short, Timeframe.MIN5, bars_5m[-199:], start_5m, _WEDNESDAY_CLOSE)
    cached, finished, errors = _run_fetch_worker(
        db_short, aggregator, ChartLoadRequest(1, _SYMBOL, Timeframe.MIN5, conn), now,
    )
    assert cached == [] and len(finished) == 1 and errors == []

    db_exact = tmp_path / "exact_200_intraday.db"
    _seed(db_exact, Timeframe.MIN5, bars_5m[-200:], start_5m, _WEDNESDAY_CLOSE)
    cached, finished, errors = _run_fetch_worker(
        db_exact, aggregator, ChartLoadRequest(1, _SYMBOL, Timeframe.MIN5, conn), now,
    )
    assert len(cached) == 1 and len(cached[0].bars) == 200 and len(finished) == 1 and errors == []


def test_eligible_at_freshness_edges(tmp_path: Path) -> None:
    registry = startup_registry()
    source = _AdjustedSource(_YAHOO_LIMIT)

    def check_edge(
        name: str,
        symbol: str,
        timeframe: Timeframe,
        synced_at: datetime,
        opened_at: datetime,
        hours: Any,
    ) -> None:
        aggregator = Aggregator(source, trading_hours=lambda _s: hours)
        end = history_policy.history_end(timeframe, aggregator, opened_at)
        full_start = history_policy.history_start(timeframe, aggregator, end, hours)
        recent_start = history_policy.recent_history_start(
            timeframe, full_start, end, 0, hours=hours,
        )
        completed_end = history_policy.completed_coverage_end(
            hours,
            timeframe,
            synced_at,
            aggregator.completed_history_end(timeframe, synced_at, hours),
        )
        db = tmp_path / f"edge_{name}.db"
        with Cache(str(db), registry=registry) as cache:
            cache.replace_bar_fetch_coverage(
                _YAHOO,
                symbol,
                timeframe,
                _ms(full_start),
                _ms(completed_end),
            )
            assert history_policy.can_draw_cached_first(
                aggregator,
                cache,
                _YAHOO,
                symbol,
                timeframe,
                full_start,
                recent_start,
                end,
            ) is True, f"edge case {name} should be eligible"

    # Friday 10:00 ET load opened Tuesday 15:55 ET after a Monday holiday (intraday).
    check_edge(
        "friday_to_tuesday_holiday",
        "XBI",
        Timeframe.MIN5,
        datetime(2026, 5, 22, 10, 0, tzinfo=ET),
        datetime(2026, 5, 26, 15, 55, tzinfo=ET),
        US_EQUITY,
    )
    # Thursday half day (13:00 ET) opened Monday (16:00 ET).
    check_edge(
        "thursday_half_day_to_monday",
        "XBI",
        Timeframe.MIN5,
        datetime(2026, 12, 24, 13, 0, tzinfo=ET),
        datetime(2026, 12, 28, 16, 0, tzinfo=ET),
        US_EQUITY,
    )
    # ES=F Daily synced Friday 17:00 ET opened Tuesday 09:30 ET after a Monday holiday.
    check_edge(
        "es_futures_daily_holiday",
        "ES=F",
        Timeframe.DAILY,
        datetime(2026, 5, 22, 17, 0, tzinfo=ET),
        datetime(2026, 5, 26, 9, 30, tzinfo=ET),
        YAHOO.trading_hours("ES=F"),
    )
    # Crypto Daily the next day.
    check_edge(
        "crypto_daily_next_day",
        "BTC-USD",
        Timeframe.DAILY,
        datetime(2026, 10, 23, 18, 0, tzinfo=UTC),
        datetime(2026, 10, 24, 12, 0, tzinfo=UTC),
        YAHOO.trading_hours("BTC-USD"),
    )


@pytest.mark.parametrize("timeframe", [Timeframe.MIN39, Timeframe.WEEKLY])
def test_39m_and_weekly_eligible_cached_loads(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: Timeframe,
) -> None:
    db_path = tmp_path / f"eligible_{timeframe.value}.db"
    source = _LiveSource()
    opened_at = _at(10, 30)
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, opened_at)
    first_bars = _show(qtbot, window, timeframe)
    assert len(first_bars) >= (history_policy.INITIAL_VISIBLE_BARS if timeframe.is_intraday else 1)

    cached_seen: list[OHLCVSeries] = []
    production_cached = window._single_pane._on_chart_cached_ready

    def spy_cached(request: ChartLoadRequest, series: OHLCVSeries) -> None:
        cached_seen.append(series)
        production_cached(request, series)

    window._single_pane._on_chart_cached_ready = spy_cached  # type: ignore[method-assign]
    source.gate = threading.Event()
    source.gated.clear()
    _clock(monkeypatch, _at(10, 41))
    window._single_pane._load()

    qtbot.waitUntil(lambda: len(cached_seen) == 1, timeout=5000)
    assert _phase(window) is ChartLoadPhase.CACHED
    assert source.gated.wait(5)

    source.gate.set()
    _settled(qtbot, window)
    assert _phase(window) is ChartLoadPhase.SETTLED


# ----------------------------------------------------------------------
# Integration: blocked provider, timing marks, unchanged, merge, daily refs
# ----------------------------------------------------------------------


def test_cached_symbol_draws_while_provider_blocked_then_merges_on_release(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "cached_first.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    timing_path = tmp_path / "load-timing.log"
    window._load_timing = LoadTimingLog(timing_path)

    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)
    assert initial[-1].timestamp == _at(10, 25)

    # Block the provider on the second load (production path via _start_chart_load).
    source.gate = threading.Event()
    source.gated.clear()
    _clock(monkeypatch, _at(10, 41))
    window._single_pane._load()

    # Cached bars appear while the network call is still blocked.
    try:
        qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
        assert source.gated.wait(5)
        assert window._single_pane._current_series is not None
        assert window._single_pane._current_series.bars == initial
        assert _source_status(window).endswith("Waiting for a data response")
    finally:
        source.gate.set()

    # Release the provider: new bars merge and settle.
    merged = _settled(qtbot, window)
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert merged[-1].timestamp == _at(10, 40)
    assert _source_status(window).endswith("Last data request succeeded")

    # Timing log contains both cached-first marks.
    window._load_timing.close()
    log_text = timing_path.read_text()
    assert "cached_read" in log_text
    assert "cached_delivered" in log_text


def test_unchanged_network_result_draws_candles_and_extensions_once(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "unchanged.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    _show(qtbot, window, Timeframe.MIN5)

    candle_draws = 0
    extension_draws = 0
    real_draw_candles = window._single_pane._chart.plot_manager.draw_candles
    real_draw_all = window._single_pane._extensions.draw_all

    def count_candles(series: OHLCVSeries) -> None:
        nonlocal candle_draws
        candle_draws += 1
        real_draw_candles(series)

    def count_extensions(series: OHLCVSeries, history_complete: bool) -> Any:
        nonlocal extension_draws
        extension_draws += 1
        return real_draw_all(series, history_complete)

    monkeypatch.setattr(window._single_pane._chart.plot_manager, "draw_candles", count_candles)
    monkeypatch.setattr(window._single_pane._extensions, "draw_all", count_extensions)

    cached_deliveries = 0
    real_cached_ready = window._single_pane._on_chart_cached_ready

    def spy_cached_ready(request: ChartLoadRequest, series: OHLCVSeries) -> None:
        nonlocal cached_deliveries
        cached_deliveries += 1
        real_cached_ready(request, series)

    window._single_pane._on_chart_cached_ready = spy_cached_ready  # type: ignore[method-assign]

    source.gate = threading.Event()
    source.gated.clear()
    window._single_pane._load()
    try:
        qtbot.waitUntil(lambda: _phase(window) is ChartLoadPhase.CACHED, timeout=5000)
        assert source.gated.wait(5)
        assert cached_deliveries == 1
        assert candle_draws == 1
        assert extension_draws == 1
    finally:
        source.gate.set()
    _settled(qtbot, window)

    assert cached_deliveries == 1
    assert candle_draws == 1
    assert extension_draws == 1
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert _source_status(window).endswith("Last data request succeeded")


def test_changed_newest_bar_merges_keeps_view_avwap_drawing_and_follows_newest(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "merge_view.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    shown = _show(qtbot, window, Timeframe.MIN5)

    # Add an AVWAP anchor and a horizontal line drawing on this symbol.
    anchor_ms = _ms(shown[-10].timestamp)
    window._single_pane._extension_store.apply(
        ChartExtensionMutation(
            "avwap",
            "add_anchor",
            {"anchor_ts": anchor_ms, "label": "A1", "color": "#800080"},
        )
    )
    window._single_pane._extension_store.apply(
        ChartExtensionMutation(
            "horizontal_line",
            "add",
            {
                "record": HorizontalLineRecord(
                    _SYMBOL, 100.0, Timeframe.MIN5.value, persist_across_sessions=True,
                ),
            },
        )
    )
    window._single_pane._reload_extensions(draw_bars=False)

    # 1. Panned into history: view stays put while newest bar merges, AVWAP & drawing kept.
    source.gate = threading.Event()
    source.gated.clear()
    _clock(monkeypatch, _at(10, 41))
    window._single_pane._load()
    try:
        qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
        viewbox: Any = window._single_pane._chart.plot_manager.price_viewbox()
        viewbox.setXRange(len(shown) - 600, len(shown) - 400, padding=0)
        panned_before = _view(window)
    finally:
        source.gate.set()
    merged = _settled(qtbot, window)
    assert len(merged) > len(shown)
    assert _view(window) == pytest.approx(panned_before)
    avwap_params = window._single_pane._extension_store.params_for("avwap", {})
    assert any(a.anchor_ts == anchor_ms for a in avwap_params["anchors"])
    hline_params = window._single_pane._extension_store.params_for("horizontal_line", {})
    assert any(line.price == pytest.approx(100.0) for line in hline_params["lines"])

    # 2. Newest bar in view: view follows appended bars on merge.
    source.gate = threading.Event()
    source.gated.clear()
    _clock(monkeypatch, _at(10, 56))
    window._single_pane._load()
    try:
        qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
        left_before, right_before = _view(window)
        assert left_before <= len(merged) - 1 <= right_before
    finally:
        source.gate.set()
    merged2 = _settled(qtbot, window)
    appended = len(merged2) - len(merged)
    assert appended == 3
    assert _view(window) == pytest.approx((left_before + appended, right_before + appended))


def test_daily_references_changed_bars_unchanged_redraws_indicators_once(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "daily_refs.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    monkeypatch.setattr(
        controller_module,
        "INITIAL_EXTENSIONS",
        [("sma", {"days": 5})],
    )
    _clock(monkeypatch, _at(10, 30))
    _show(qtbot, window, Timeframe.MIN5)

    # Disable five_day_marker so only the PeriodUnit.DAYS extension ("sma") is active;
    # otherwise the legacy intraday daily-reference path would still trigger a redraw
    # even if daily_references_changed ignored PeriodUnit.DAYS.
    window._single_pane._extension_store.apply(
        ChartExtensionMutation("five_day_marker", "disable", {})
    )
    assert [state.name for state in window._single_pane._state.extensions] == ["sma"]

    # Rewind only the Daily reference cache back to Thursday so cached_ready draws
    # 5m with stale Daily references, and the network sync keeps 5m identical while
    # updating Friday's Daily bar used by Daily SMA ("sma").
    friday_daily = datetime.combine(date(2026, 10, 23), time(0), tzinfo=ET)
    thursday_close = datetime.combine(date(2026, 10, 22), time(16, 0), tzinfo=ET)
    window._cache._conn.execute(
        "DELETE FROM bars WHERE cache_namespace = ? AND symbol = ? "
        "AND timeframe = ? AND timestamp >= ?",
        (_YAHOO, _SYMBOL, Timeframe.DAILY.value, _ms(friday_daily)),
    )
    daily_cov = window._cache.get_bar_fetch_coverage(_YAHOO, _SYMBOL, Timeframe.DAILY)
    assert daily_cov is not None
    window._cache.replace_bar_fetch_coverage(
        _YAHOO, _SYMBOL, Timeframe.DAILY, daily_cov[0], _ms(thursday_close),
    )

    extension_draws = 0
    real_draw_all = window._single_pane._extensions.draw_all

    def count_extensions(series: OHLCVSeries, history_complete: bool) -> Any:
        nonlocal extension_draws
        extension_draws += 1
        return real_draw_all(series, history_complete)

    monkeypatch.setattr(window._single_pane._extensions, "draw_all", count_extensions)

    source.gate = threading.Event()
    source.gated.clear()
    window._single_pane._load()
    try:
        qtbot.waitUntil(lambda: _phase(window) is ChartLoadPhase.CACHED, timeout=5000)
        assert source.gated.wait(5)
        assert extension_draws == 1
        assert [state.name for state in window._single_pane._state.extensions] == ["sma"]
    finally:
        source.gate.set()
    _settled(qtbot, window)

    # 1 draw on cached_ready + 1 redraw on finished because daily references changed.
    assert extension_draws == 2
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED


# ----------------------------------------------------------------------
# Full redraws: Daily/Weekly splits, paged basis reset, empty result
# ----------------------------------------------------------------------


@pytest.mark.parametrize("timeframe", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_split_on_cached_daily_and_weekly_triggers_full_redraw_and_basis_prompt(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: Timeframe,
) -> None:
    db_path = tmp_path / f"split_{timeframe.value}.db"
    older_start = date(2025, 1, 6)
    old_all = _bars(timeframe, older_start, _WEDNESDAY)
    _seed(db_path, timeframe, old_all, _basis_at(older_start, 0, 0), _WEDNESDAY_CLOSE)
    source = _AdjustedSource(
        timedelta(days=120),
        ratio=0.5,
        volume_factor=2.0,
    )
    # Give Daily/Weekly a 180-day provider window so older cached bars remain
    # outside the provider window and trigger the basis prompt on split.
    monkeypatch.setattr(
        source,
        "earliest_history_start",
        lambda _tf, end: end - timedelta(days=180),
    )
    prompts = _Prompts(answer=(BasisChangeChoice.RESCALE, False))
    window = _window(qtbot, db_path, monkeypatch, source, prompts=prompts)

    # Spy on _on_fetch_done and _apply_history_merge.
    full_redraws = 0
    merges = 0
    real_fetch_done = window._single_pane._on_fetch_done
    real_merge = window._single_pane._apply_history_merge

    def spy_fetch_done(series: OHLCVSeries, history_complete: bool = True) -> None:
        nonlocal full_redraws
        full_redraws += 1
        real_fetch_done(series, history_complete=history_complete)

    def spy_merge(*args: Any, **kwargs: Any) -> None:
        nonlocal merges
        merges += 1
        real_merge(*args, **kwargs)

    monkeypatch.setattr(window._single_pane, "_on_fetch_done", spy_fetch_done)
    monkeypatch.setattr(window._single_pane, "_apply_history_merge", spy_merge)

    cached_seen: list[OHLCVSeries] = []
    real_cached = window._single_pane._on_chart_cached_ready

    def spy_cached(request: ChartLoadRequest, series: OHLCVSeries) -> None:
        cached_seen.append(series)
        real_cached(request, series)

    window._single_pane._on_chart_cached_ready = spy_cached  # type: ignore[method-assign]

    bars = _show(qtbot, window, timeframe)
    assert len(cached_seen) >= 1
    assert merges == 0
    assert full_redraws >= 1
    assert len(prompts.messages) == 1
    assert "2-for-1 split" in prompts.messages[0]
    # Rescaled bars match the new basis (same first timestamp as cached!).
    assert bars[0].timestamp == cached_seen[0].bars[0].timestamp
    assert bars[0].close == pytest.approx(cached_seen[0].bars[0].close * 0.5)


def test_paged_basis_reset_recent_ready_after_cached_ends_drag_and_redraws(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "paged_reset.db"
    old_5m = _bars(Timeframe.MIN5, _ALPACA_FETCH_START.astimezone(ET).date(), _WEDNESDAY)
    _seed(db_path, Timeframe.MIN5, old_5m, _ALPACA_FETCH_START, _WEDNESDAY_CLOSE, _ALPACA)

    # Paged Alpaca-like source with 2-for-1 split.
    source = _AdjustedSource(
        None,
        ratio=0.5,
        volume_factor=2.0,
        page_span=timedelta(days=30),
    )
    gate = threading.Event()
    gated = threading.Event()
    real_fetch = source.fetch_bars

    def gated_fetch(
        symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.MIN5 and not gated.is_set():
            gated.set()
            assert gate.wait(20)
        return real_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gated_fetch)

    window = _window(
        qtbot, db_path, monkeypatch, source, active_connection_id=ALPACA_PAPER_CONNECTION_ID,
    )
    recent_seen: list[OHLCVSeries] = []
    real_recent = window._single_pane._on_chart_recent_ready

    def spy_recent(request: ChartLoadRequest, series: OHLCVSeries) -> None:
        recent_seen.append(series)
        real_recent(request, series)

    window._single_pane._on_chart_recent_ready = spy_recent  # type: ignore[method-assign]

    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.MIN5
    window._single_pane._load()

    qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
    assert gated.wait(5)

    # Start an active drag while CACHED.
    drag_active = _make_drag_active(monkeypatch, window)
    ended: list[bool] = []
    real_end = window._single_pane._extensions.end_interaction_sessions

    def spy_end() -> None:
        ended.append(True)
        drag_active[0] = False
        real_end()

    monkeypatch.setattr(window._single_pane._extensions, "end_interaction_sessions", spy_end)

    gate.set()
    final_bars = _settled(qtbot, window)

    assert len(recent_seen) == 1
    assert ended == [True]
    assert drag_active[0] is False
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert final_bars[0].close == pytest.approx(_bar(final_bars[0].timestamp).close * 0.5)


def test_empty_finished_after_cached_ends_drag_and_clears_chart(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "empty_after_cached.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    warnings: list[tuple[str, str]] = []
    cleared_before_dialog: list[bool] = []
    real_clear = window._single_pane._chart.clear_all
    cleared_flag = [False]

    def spy_clear() -> None:
        cleared_flag[0] = True
        real_clear()

    monkeypatch.setattr(window._single_pane._chart, "clear_all", spy_clear)

    def spy_warning(_parent: Any, title: str, message: str) -> None:
        cleared_before_dialog.append(cleared_flag[0])
        warnings.append((title, message))

    monkeypatch.setattr(controller_module, "show_warning", spy_warning)

    request = window._single_pane._make_chart_load_request(
        _SYMBOL, Timeframe.MIN5, window._selected_route.connection,
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._load_state.dispatched()
    window._single_pane._on_chart_cached_ready(request, OHLCVSeries(_SYMBOL, Timeframe.MIN5, initial))
    assert window._single_pane._load_state.phase is ChartLoadPhase.CACHED

    drag_active = _make_drag_active(monkeypatch, window)
    ended: list[bool] = []
    real_end = window._single_pane._extensions.end_interaction_sessions

    def spy_end() -> None:
        ended.append(True)
        drag_active[0] = False
        real_end()

    monkeypatch.setattr(window._single_pane._extensions, "end_interaction_sessions", spy_end)
    cleared_flag[0] = False

    window._single_pane._on_chart_fetch_done(request, OHLCVSeries(_SYMBOL, Timeframe.MIN5, []))

    assert ended == [True]
    assert cleared_before_dialog == [True]
    assert [title for title, _msg in warnings] == ["No Data"]
    assert window._single_pane._current_series is not None and window._single_pane._current_series.bars == []
    assert _phase(window) is ChartLoadPhase.SETTLED


# ----------------------------------------------------------------------
# STALE, quote timeout restore, live recovery, mid-drag recovery
# ----------------------------------------------------------------------


@pytest.mark.live_polling
def test_network_error_after_cached_draw_enters_stale_survives_quote_timeout_and_recovers(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "stale_recovery.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    # Next load fails on network after drawing cached bars.
    source.fail = True
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.phase is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=5000,
    )
    # _window fails the test if show_warning is called, proving no modal dialog!
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars == initial
    expected_status = (
        "XBI 5m: showing cached bars. The refresh failed: "
        "Loading XBI 5m history failed. Details were logged."
    )
    assert _status_text(window) == expected_status
    assert _source_status(window).endswith("Last data request failed")

    # Timed quote error overwrites the bar temporarily, then expires -> STALE message returns.
    window._show_status_message("Quote unavailable: temporary timeout", 40)
    assert _status_text(window) == "Quote unavailable: temporary timeout"
    qtbot.waitUntil(lambda: _status_text(window) == expected_status, timeout=2000)

    # Unchanged live-refresh success clears STALE, message, and indicator.
    source.fail = False
    _clock(monkeypatch, _at(10, 30))
    assert window._single_pane._settled_chart() is not None
    window._refresh_live_bars()
    assert window._chart_load_tasks, "live refresh did not start from STALE"
    _settled(qtbot, window)
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert _status_text(window) == ""
    assert _source_status(window).endswith("Last data request succeeded")


def test_stale_recovery_mid_drag_leaves_stale_unchanged(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "stale_mid_drag.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    _show(qtbot, window, Timeframe.MIN5)

    source.fail = True
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.phase is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=5000,
    )
    request = window._single_pane._load_state.current_request
    displayed = window._single_pane._current_series
    assert request is not None and displayed is not None
    stale_status = _status_text(window)

    _make_drag_active(monkeypatch, window)
    same = OHLCVSeries(displayed.symbol, displayed.timeframe, list(displayed.bars), displayed.hours)
    window._single_pane._on_live_refresh_done(request, displayed, same)

    assert window._single_pane._load_state.phase is ChartLoadPhase.STALE
    assert _status_text(window) == stale_status
    assert _source_status(window).endswith("Last data request failed")


@pytest.mark.live_polling
def test_unchanged_stale_recovery_resolves_basis_and_starts_older_history(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "stale_recovery_actions.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    _show(qtbot, window, Timeframe.MIN5)

    source.fail = True
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: _phase(window) is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=5000,
    )
    request = window._single_pane._load_state.current_request
    displayed = window._single_pane._current_series
    assert request is not None and displayed is not None

    basis_calls: list[str] = []
    real_resolve_basis = window._single_pane._resolve_basis_changes

    def spy_resolve_basis(route: Any, symbol: str) -> None:
        basis_calls.append(symbol)
        real_resolve_basis(route, symbol)

    monkeypatch.setattr(window._single_pane, "_resolve_basis_changes", spy_resolve_basis)

    older_wanted = [250]
    monkeypatch.setattr(
        ChartWidget, "older_history_bars_wanted", lambda _chart: older_wanted[0],
    )
    older_calls: list[int] = []
    older_tasks_started: list[bool] = []
    real_older = window._single_pane._on_older_history_wanted

    def spy_older(bars: int) -> None:
        older_calls.append(bars)
        older_wanted[0] = 0
        real_older(bars)
        older_tasks_started.append(
            any(task.older for task in window._chart_load_tasks.values())
        )

    monkeypatch.setattr(window._single_pane, "_on_older_history_wanted", spy_older)
    window._single_pane._chart.older_history_wanted.disconnect()
    window._single_pane._chart.older_history_wanted.connect(spy_older)

    # Deliver unchanged live refresh while no worker thread is running so
    # _on_chart_thread_finished cannot mask a missing _check_older_history call.
    source.fail = False
    same = OHLCVSeries(
        displayed.symbol, displayed.timeframe, list(displayed.bars), displayed.hours,
    )
    window._single_pane._on_live_refresh_done(request, displayed, same)

    assert _phase(window) is ChartLoadPhase.SETTLED
    assert _status_text(window) == ""
    assert _source_status(window).endswith("Last data request succeeded")
    assert basis_calls == [_SYMBOL]

    qtbot.waitUntil(lambda: bool(older_calls), timeout=2000)
    assert older_calls == [250]
    assert older_tasks_started == [True]
    _settled(qtbot, window)


# ----------------------------------------------------------------------
# Status-bar restore edge cases
# ----------------------------------------------------------------------


def test_status_restore_clearing_and_symbol_switch_isolation(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "status_restore.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    # 1. Clearing history status message leaves bar empty (not restored).
    window._single_pane._history_status_message = "XBI 5m: showing cached bars. The refresh failed: oops"
    window._sync_status_bar()
    window._single_pane._clear_history_status_message()
    assert _status_text(window) == ""

    # 2. Clearing bar-correction notice leaves bar empty (not restored).
    window._single_pane._bar_correction_notice = "1 bar correction needs review in Settings > Data Quality."
    window._sync_status_bar()
    window._single_pane._update_bar_correction_notice(OHLCVSeries(_SYMBOL, Timeframe.MIN5, initial))
    assert _status_text(window) == ""
    assert window._single_pane._bar_correction_notice is None

    # 3. Symbol A's correction notice alone does NOT appear on Symbol B during or after load.
    bar = initial[-1]
    window._cache.put_bar_correction(
        BarCorrection(
            _YAHOO,
            _SYMBOL,
            Timeframe.MIN5,
            bar.timestamp,
            low=min(bar.open, bar.close),
        )
    )
    revised_provider_bar = Bar(
        bar.timestamp,
        bar.open - 5.0,
        bar.high,
        bar.low - 5.0,
        bar.close - 5.0,
        bar.volume,
    )
    window._cache.put_bars(_YAHOO, _SYMBOL, Timeframe.MIN5, [revised_provider_bar])
    window._single_pane._update_bar_correction_notice(OHLCVSeries(_SYMBOL, Timeframe.MIN5, initial))
    assert "bar correction" in _status_text(window)

    source.gate = threading.Event()
    source.gated.clear()
    window._single_pane._state.symbol = "QQQ"
    window._single_pane._load()
    assert _status_text(window) == ""
    # Even if a timed message expires during B's load, A's notice must not return.
    window._show_status_message("Quote unavailable: brief", 30)
    qtbot.waitUntil(lambda: _status_text(window) == "", timeout=2000)
    source.gate.set()
    _settled(qtbot, window)
    assert _status_text(window) == ""

    # 4. Symbol A's correction notice + STALE message do NOT appear on Symbol B.
    window._single_pane._state.symbol = _SYMBOL
    source.fail = True
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.phase is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=5000,
    )
    assert window._single_pane._bar_correction_notice is not None
    assert "showing cached bars" in _status_text(window)

    source.fail = False
    source.gate = threading.Event()
    source.gated.clear()
    window._single_pane._state.symbol = "QQQ"
    window._single_pane._load()
    assert _status_text(window) == ""
    assert window._single_pane._bar_correction_notice is None
    assert window._single_pane._history_status_message is None
    window._show_status_message("Quote unavailable: brief", 30)
    qtbot.waitUntil(lambda: _status_text(window) == "", timeout=2000)
    source.gate.set()
    _settled(qtbot, window)
    assert _status_text(window) == ""

    # 5. Unrelated status message (e.g., startup fallback notice) survives _load().
    fallback_msg = "Keyring unavailable. Using Yahoo Finance for this session."
    window._show_status_message(fallback_msg, 0)
    source.gate = None
    window._single_pane._state.symbol = "SPY"
    window._single_pane._load()
    assert _status_text(window) == fallback_msg
    _settled(qtbot, window)
    assert _status_text(window) == fallback_msg

    # 6. Closing does not restore persistent messages on messageChanged("").
    window._single_pane._history_status_message = "XBI 5m: showing cached bars. The refresh failed: oops"
    window._closing = True
    window._clear_status_message()
    assert _status_text(window) == ""
    window._closing = False


# ----------------------------------------------------------------------
# Unchanged finished settling work, Go to Date, drags, symbol/tf switch
# ----------------------------------------------------------------------


def test_unchanged_finished_after_cached_starts_older_history_for_pan_goto_and_avwap(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "unchanged_older.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    older_calls: list[int] = []
    monkeypatch.setattr(
        window._single_pane, "_on_older_history_wanted", lambda bars: older_calls.append(bars),
    )
    window._single_pane._chart.older_history_wanted.disconnect()

    cached_deliveries = 0
    real_cached_ready = window._single_pane._on_chart_cached_ready

    def spy_cached_ready(request: ChartLoadRequest, series: OHLCVSeries) -> None:
        nonlocal cached_deliveries
        cached_deliveries += 1
        real_cached_ready(request, series)

    window._single_pane._on_chart_cached_ready = spy_cached_ready  # type: ignore[method-assign]

    candle_draws = 0
    real_draw_candles = window._single_pane._chart.plot_manager.draw_candles

    def count_candles(series: OHLCVSeries) -> None:
        nonlocal candle_draws
        candle_draws += 1
        real_draw_candles(series)

    monkeypatch.setattr(window._single_pane._chart.plot_manager, "draw_candles", count_candles)

    def load_cached_unchanged(
        after_load: Callable[[], None] | None = None,
        *,
        expected_candle_draws: int = 1,
    ) -> None:
        nonlocal cached_deliveries, candle_draws
        cached_deliveries = 0
        candle_draws = 0
        older_calls.clear()
        source.gate = threading.Event()
        source.gated.clear()
        window._single_pane._load()
        if after_load is not None:
            after_load()
        try:
            qtbot.waitUntil(lambda: _phase(window) is ChartLoadPhase.CACHED, timeout=5000)
            assert source.gated.wait(5)
            assert cached_deliveries == 1
            assert candle_draws == expected_candle_draws
            assert older_calls == []
        finally:
            source.gate.set()
        _settled(qtbot, window)
        assert cached_deliveries == 1
        assert candle_draws == expected_candle_draws

    # (a) View panned left (older_history_bars_wanted > 0).
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 250)
    load_cached_unchanged()
    qtbot.waitUntil(lambda: bool(older_calls), timeout=2000)
    assert older_calls[0] >= 250

    # (b) Older carried Go to Date target.
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    older_date = initial[0].timestamp.astimezone(ET).date() - timedelta(days=30)
    load_cached_unchanged(
        lambda: window._single_pane._start_go_to_date(older_date, carried=True),
        expected_candle_draws=0,
    )
    qtbot.waitUntil(lambda: bool(older_calls), timeout=2000)
    assert older_calls[0] > 0

    # (c) Pending AVWAP anchor older than cached bars.
    window._single_pane._load_state.clear_go_to_date()
    older_anchor_ms = _ms(initial[0].timestamp - timedelta(days=20))
    window._single_pane._extension_store.apply(
        ChartExtensionMutation(
            "avwap",
            "add_anchor",
            {"anchor_ts": older_anchor_ms, "label": "Old", "color": "#800080"},
        )
    )
    load_cached_unchanged()
    qtbot.waitUntil(lambda: bool(older_calls), timeout=2000)
    assert older_calls[0] > 0


def test_carried_date_newer_than_cached_bars_centres_after_finished(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "carried_newer.db"
    # Seed Daily cache reaching DAILY_HISTORY_START up through Wednesday (2026-10-21).
    daily_cached = _bars(Timeframe.DAILY, _DAILY_START, _WEDNESDAY)
    _seed(
        db_path,
        Timeframe.DAILY,
        daily_cached,
        history_policy.DAILY_HISTORY_START,
        _WEDNESDAY_CLOSE,
    )

    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))

    # Block Daily network sync so we inspect state at CACHED before finished.
    source.gate = threading.Event()
    source.gated.clear()
    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    # Target Friday 2026-10-23, which is newer than Wednesday's newest cached bar.
    target = date(2026, 10, 23)
    window._single_pane._start_go_to_date(target, carried=True)

    try:
        qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
        # Must remain pending at CACHED rather than jumping to Wednesday and clearing!
        assert window._single_pane._load_state.go_to_date_target is not None
        assert window._single_pane._load_state.go_to_date_target.date == target
    finally:
        source.gate.set()

    bars = _settled(qtbot, window)
    assert window._single_pane._load_state.go_to_date_target is None
    assert window._single_pane._view_center_date() == target
    assert any(b.timestamp.astimezone(ET).date() == target for b in bars)


def test_drag_held_across_cached_merge_applies_with_live_true_on_release(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "held_drag.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    source.gate = threading.Event()
    source.gated.clear()
    _clock(monkeypatch, _at(10, 41))
    window._single_pane._load()
    qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)

    drag_active = _make_drag_active(monkeypatch, window)
    merge_live_flags: list[bool] = []
    real_merge = window._single_pane._apply_history_merge

    def spy_merge(series: OHLCVSeries, history_complete: bool = True, live: bool = False) -> None:
        merge_live_flags.append(live)
        real_merge(series, history_complete=history_complete, live=live)

    monkeypatch.setattr(window._single_pane, "_apply_history_merge", spy_merge)

    source.gate.set()
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.held_history_merge is not None
        and not window._chart_load_tasks,
        timeout=5000,
    )
    assert merge_live_flags == []
    assert window._single_pane._load_state.phase is ChartLoadPhase.CACHED
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars == initial

    # Release drag -> flushes with live=True.
    drag_active[0] = False
    window._single_pane._flush_held_history_merge()
    assert merge_live_flags == [True]
    assert _phase(window) is ChartLoadPhase.SETTLED
    assert window._single_pane._current_series.bars[-1].timestamp == _at(10, 40)


def test_unchanged_result_mid_drag_delays_basis_prompt_and_newer_go_to_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "held_unchanged_drag.db"
    source = _LiveSource()
    prompts = _Prompts(answer=(BasisChangeChoice.RESCALE, False))
    window = _window(qtbot, db_path, monkeypatch, source, prompts=prompts)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)

    # Plant a ready basis change record with an older bar before boundary_ms so settling prompts.
    daily_cov = window._cache.get_bar_fetch_coverage(_YAHOO, _SYMBOL, Timeframe.DAILY)
    assert daily_cov is not None
    older_bar_ts = datetime(2015, 1, 2, 0, 0, tzinfo=ET)
    boundary_ms = _ms(datetime(2016, 1, 4, 0, 0, tzinfo=ET))
    window._cache.put_bars(_YAHOO, _SYMBOL, Timeframe.DAILY, [_bar(older_bar_ts)])
    window._cache.replace_bar_fetch_coverage(
        _YAHOO, _SYMBOL, Timeframe.DAILY, _ms(older_bar_ts), daily_cov[1],
    )
    window._cache.begin_basis_change(
        _YAHOO,
        _SYMBOL,
        Timeframe.DAILY,
        [],
        BasisChange(0.5, 2.0, None),
        boundary_ms,
        _ms(older_bar_ts),
        hours=US_EQUITY,
    )
    window._cache.replace_bar_fetch_coverage(
        _YAHOO, _SYMBOL, Timeframe.DAILY, boundary_ms, daily_cov[1],
    )

    request = window._single_pane._make_chart_load_request(
        _SYMBOL, Timeframe.MIN5, window._selected_route.connection,
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._load_state.dispatched()
    future_date = _MONDAY + timedelta(days=2)
    window._single_pane._start_go_to_date(future_date, carried=True)
    cached_series = OHLCVSeries(_SYMBOL, Timeframe.MIN5, initial, US_EQUITY)
    window._single_pane._on_chart_cached_ready(request, cached_series)
    assert window._single_pane._load_state.phase is ChartLoadPhase.CACHED
    assert window._single_pane._load_state.go_to_date_target is not None

    drag_active = _make_drag_active(monkeypatch, window)
    candle_draws = 0
    real_draw_candles = window._single_pane._chart.plot_manager.draw_candles

    def count_candles(series: OHLCVSeries) -> None:
        nonlocal candle_draws
        candle_draws += 1
        real_draw_candles(series)

    monkeypatch.setattr(window._single_pane._chart.plot_manager, "draw_candles", count_candles)

    # Unchanged finished arrives mid-drag: held! No basis dialog, no jump, no redraw.
    unchanged = OHLCVSeries(_SYMBOL, Timeframe.MIN5, list(initial), US_EQUITY)
    window._single_pane._on_chart_fetch_done(request, unchanged)
    assert window._single_pane._load_state.phase is ChartLoadPhase.CACHED
    assert window._single_pane._load_state.held_history_merge is not None
    assert prompts.messages == []
    assert window._single_pane._load_state.go_to_date_target is not None
    assert candle_draws == 0

    # End drag -> flushes without redraw, prompts basis change, and clears/resolves jump.
    # For the jump check, test separately without basis reload clearing go_to_date:
    prompts_answer_none = _Prompts(answer=None)
    monkeypatch.setattr(controller_module, "ask_basis_change_choice", prompts_answer_none)
    jumps: list[bool] = []
    real_jump = window._single_pane._chart.plot_manager.price_viewbox().jump_to_last_bar

    def spy_jump_last() -> None:
        jumps.append(True)
        real_jump()

    monkeypatch.setattr(
        window._single_pane._chart.plot_manager.price_viewbox(),
        "jump_to_last_bar",
        spy_jump_last,
    )

    drag_active[0] = False
    window._single_pane._flush_held_history_merge()
    assert candle_draws == 0
    assert len(prompts_answer_none.messages) == 1
    assert jumps == [True]
    assert window._single_pane._load_state.go_to_date_target is None
    assert _phase(window) is ChartLoadPhase.SETTLED


def test_symbol_switch_during_cached_refresh_ignores_old_result(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "symbol_switch.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    _show(qtbot, window, Timeframe.MIN5)

    # Block only XBI's refresh; let QQQ proceed immediately.
    gate = threading.Event()
    gated = threading.Event()
    real_fetch = source.fetch_bars

    def gate_xbi(
        symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        if symbol == _SYMBOL and not gated.is_set():
            gated.set()
            assert gate.wait(20)
        return real_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gate_xbi)
    _clock(monkeypatch, _at(10, 41))
    window._single_pane._load()
    qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED, timeout=5000)
    assert gated.wait(5)

    # Switch to QQQ while XBI is still refreshing.
    window._single_pane._state.symbol = "QQQ"
    window._single_pane._load()
    gate.set()
    bars = _settled(qtbot, window)

    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.symbol == "QQQ"
    assert bars == window._single_pane._current_series.bars


def test_timeframe_switch_plus_full_redraw_refreshes_level1_once(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "level1_once.db"
    # First load MIN5 on the unsplit basis (caches Daily references on 1.0 basis too).
    source = _AdjustedSource(_YAHOO_LIMIT, ratio=1.0, volume_factor=1.0)
    window = _window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN5)
    # Advance into Monday regular hours and introduce a 2-for-1 split before switching
    # to Daily, so Daily draws cached old-basis bars first and then performs a full redraw.
    _clock(monkeypatch, _at(10, 30))
    source._ratio = 0.5
    source._volume_factor = 2.0
    # Mark quotes as already on XBI so _load() on timeframe switch does not refresh Level 1.
    window._quotes._level1_symbol = _SYMBOL

    level1_calls: list[int] = []
    monkeypatch.setattr(window, "_refresh_level1", lambda: level1_calls.append(1))

    full_redraws = 0
    real_fetch_done = window._single_pane._on_fetch_done

    def spy_done(series: OHLCVSeries, history_complete: bool = True) -> None:
        nonlocal full_redraws
        full_redraws += 1
        real_fetch_done(series, history_complete=history_complete)

    monkeypatch.setattr(window._single_pane, "_on_fetch_done", spy_done)

    window._on_timeframe_changed(Timeframe.DAILY)
    _settled(qtbot, window)

    assert full_redraws == 1
    assert len(level1_calls) == 1


@pytest.mark.live_polling
def test_stale_pending_older_date_and_ctrl_g_older_go_to_oldest_and_recover(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "stale_goto.db"
    source = _LiveSource()
    window = _window(qtbot, db_path, monkeypatch, source)
    _clock(monkeypatch, _at(10, 30))
    initial = _show(qtbot, window, Timeframe.MIN5)
    older_date = initial[0].timestamp.astimezone(ET).date() - timedelta(days=30)

    # 1. Pending older date when network fails -> jumps to oldest bar, clears target,
    #    STALE does not set older_history_stopped.
    jumps_first: list[bool] = []
    real_jump_first = window._single_pane._chart.plot_manager.price_viewbox().jump_to_first_bar

    def spy_jump_first() -> None:
        jumps_first.append(True)
        real_jump_first()

    monkeypatch.setattr(
        window._single_pane._chart.plot_manager.price_viewbox(),
        "jump_to_first_bar",
        spy_jump_first,
    )

    source.fail = True
    window._single_pane._load()
    window._single_pane._start_go_to_date(older_date, carried=True)
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.phase is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=5000,
    )
    assert jumps_first == [True]
    assert window._single_pane._load_state.go_to_date_target is None
    assert window._single_pane._load_state.older_history_is_stopped() is False

    # 2. Ctrl+G older than cached bars while STALE -> jumps to oldest bar at once,
    #    leaves no pending target, and does not start older history.
    jumps_first.clear()
    older_calls: list[int] = []
    real_older = window._single_pane._on_older_history_wanted

    def spy_older(bars: int) -> None:
        older_calls.append(bars)
        real_older(bars)

    monkeypatch.setattr(window._single_pane, "_on_older_history_wanted", spy_older)
    window._single_pane._chart.older_history_wanted.disconnect()
    window._single_pane._chart.older_history_wanted.connect(spy_older)
    window._single_pane._start_go_to_date(older_date, carried=False)
    assert jumps_first == [True]
    assert window._single_pane._load_state.go_to_date_target is None
    assert older_calls == []
    assert not window._chart_load_tasks

    # 3. After recovery (unchanged live refresh), older history pages normally again!
    source.fail = False
    _poll(qtbot, window, _at(10, 30), monkeypatch)
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert window._single_pane._load_state.settled_for_older_history(
        symbol=window._single_pane._state.symbol,
        timeframe=window._single_pane._state.timeframe,
        connection=window._selected_route.connection,
        task_running_for_symbol=False,
    ) is not None
    # Triggering Ctrl+G to an older date after recovery now initiates older history!
    window._single_pane._start_go_to_date(older_date, carried=False)
    assert len(older_calls) >= 1
    _settled(qtbot, window)
