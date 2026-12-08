import sqlite3
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pytest

from app.controller import MainWindow
from app.state import ChartExtensionState
from data import bar_sync, history_policy
from data.adjustment import BasisChange, detect_basis_change
from data.aggregator import Aggregator
from data.cache import Cache, TemporaryDailyBar
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.base import (
    HistoryUnavailableError,
    RequestCancelledError,
    background_requests,
    is_background_request,
    request_cancellation,
)
from data.provider.registry import ProviderRegistry
from indicators.pivot_points import PivotPointsIndicator
from providers.yahoo import PROVIDER as YAHOO
from test_basis_change import (
    ET,
    _EX_DATE,
    _LAST_SESSION,
    _SYMBOL,
    _WEDNESDAY,
    _YAHOO,
    _AdjustedSource,
    _FixedDateTime,
    _ms,
    _scaled,
    _settled,
    _window,
)
from test_day_based_indicators_integration import _capture_plots, _configure, _indicator_values


_DAY = timedelta(days=1)
_SLOT = timedelta(minutes=5)
_THURSDAY = date(2026, 11, 26)
_FRIDAY = _THURSDAY + _DAY
_MONDAY = _FRIDAY + 3 * _DAY
_START = history_policy.DAILY_HISTORY_START


def _et(day: date, hour: int = 0, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), ET).astimezone(UTC)


def _utc(day: date) -> datetime:
    return datetime.combine(day, time.min, UTC)


def _bar(stamp: datetime, price: float = 30, volume: int = 20) -> Bar:
    return Bar(stamp, price, price + 3, price - 2, price + 1, volume)


def _five_minutes(start: datetime, end: datetime, price: float = 30) -> list[Bar]:
    return [
        _bar(start + i * _SLOT, price + (i % 19) / 2, 20 + i)
        for i in range((end - start) // _SLOT)
    ]


def _futures(day: date) -> list[Bar]:
    return _five_minutes(_et(day - _DAY, 18), _et(day, 17))


def _daily_before(day: date, *, weekends: bool = False) -> list[Bar]:
    dates = [day - i * _DAY for i in range(12, 0, -1)]
    return [
        _bar(_utc(previous), 20 + i)
        for i, previous in enumerate(dates) if weekends or previous.weekday() < 5
    ]


def _ohlcv(bar: Bar) -> tuple[float, float, float, float, int]:
    return bar.open, bar.high, bar.low, bar.close, bar.volume


def _independent_daily(stamp: datetime, rows: list[Bar]) -> Bar:
    return Bar(
        stamp, rows[0].open, max(row.high for row in rows), min(row.low for row in rows),
        rows[-1].close, sum(row.volume for row in rows),
    )


class _SessionSource(_AdjustedSource):
    def __init__(self, daily: list[Bar], five_minute: list[Bar]) -> None:
        super().__init__(timedelta(days=30))
        self.daily = daily
        self.five_minute = five_minute
        self.weekly: list[Bar] = []
        self.before_five_minute: Callable[[], None] | None = None
        self.delay = timedelta(0)

    def latest_history_end(self, timeframe: Timeframe, end: datetime) -> datetime:
        return end - self.delay if timeframe == Timeframe.MIN5 else end

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        self.calls.append((timeframe, start, end))
        if timeframe == Timeframe.DAILY:
            # The session-dated futures candle can be stamped after the endpoint.
            return [bar for bar in self.daily if start <= bar.timestamp < end + _DAY]
        if timeframe == Timeframe.WEEKLY:
            return [bar for bar in self.weekly if start <= bar.timestamp < end]
        if timeframe == Timeframe.MIN5 and self.before_five_minute is not None:
            self.before_five_minute()
        step = 6 if timeframe == Timeframe.MIN30 else 3 if timeframe == Timeframe.MIN15 else 1
        return [bar for bar in self.five_minute[::step] if start <= bar.timestamp < end]

    def temporary_requests(self, first: datetime) -> list[tuple[Timeframe, datetime, datetime]]:
        return [call for call in self.calls if call[0] == Timeframe.MIN5 and call[1] >= first]


def _fetch_daily(
    cache: Cache, source: _SessionSource, symbol: str, now: datetime, cancellation: Event | None = None,
) -> list[Bar]:
    return bar_sync.fetch_series(
        Aggregator(source, YAHOO.trading_hours), cache, _YAHOO, symbol, Timeframe.DAILY, now,
        cancellation_event=cancellation,
    ).bars


def _raw_daily(cache: Cache, symbol: str) -> list[Bar]:
    return cache.get_raw_bars(_YAHOO, symbol, Timeframe.DAILY, 0, 2**63 - 1)


def _by_day(bars: list[Bar], day: date) -> Bar:
    return next(bar for bar in bars if bar.timestamp.date() == day)


def _load(
    qtbot: Any, window: MainWindow, symbol: str, timeframe: Timeframe,
) -> list[Bar]:
    window._single_pane._state.timeframe = timeframe
    window._on_symbol_changed(symbol)
    return _settled(qtbot, window)


def _poll(qtbot: Any, window: MainWindow) -> None:
    window._refresh_live_bars()
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=10_000)


@pytest.mark.parametrize(("symbol", "day", "start", "finish", "stamp"), [
    ("XBI", _THURSDAY - 2 * _DAY, _et(_THURSDAY - 2 * _DAY, 9, 30),
     _et(_THURSDAY - 2 * _DAY, 16), _et(_THURSDAY - 2 * _DAY)),
    ("XBI", _FRIDAY, _et(_FRIDAY, 9, 30), _et(_FRIDAY, 13), _et(_FRIDAY)),
    ("BTC-USD", _FRIDAY + _DAY, _utc(_FRIDAY + _DAY), _utc(_FRIDAY + 2 * _DAY), _utc(_FRIDAY + _DAY)),
])
def test_finished_stock_half_day_and_utc_crypto_wait_for_provider_endpoint(
    tmp_path: Path, provider_registry: ProviderRegistry, symbol: str, day: date,
    start: datetime, finish: datetime, stamp: datetime,
) -> None:
    crypto = symbol == "BTC-USD"
    rows = _five_minutes(start, finish)
    if day == _FRIDAY:
        rows = rows[6:12] + rows[16:]
    source = _SessionSource(
        _daily_before(day, weekends=crypto),
        [_bar(start - _SLOT, 900), *rows, _bar(finish, 900)],
    )
    source.delay = timedelta(minutes=10)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        now = finish + timedelta(minutes=14)
        assert _fetch_daily(cache, source, symbol, now) == source.daily
        assert source.calls == [(Timeframe.DAILY, _START, now)]

        now = finish + timedelta(minutes=16)
        daily = _fetch_daily(cache, source, symbol, now)
        temporary = _by_day(daily, day)
        assert isinstance(temporary, TemporaryDailyBar)
        assert temporary.timestamp == stamp
        assert _ohlcv(temporary) == _ohlcv(_independent_daily(stamp, rows))
        assert _raw_daily(cache, symbol) == source.daily
        assert cache.get_bar_fetch_coverage(_YAHOO, symbol, Timeframe.MIN5) is None
        assert source.temporary_requests(start) == [(Timeframe.MIN5, start, now - source.delay)]
        if crypto:
            coverage = cache.get_bar_fetch_coverage(_YAHOO, symbol, Timeframe.DAILY)
            assert coverage == (_ms(_START), _ms(_utc(now.date() - 3 * _DAY)))


def test_thanksgiving_evening_keeps_forming_friday_and_rolls_closure_bars_into_finished_friday(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "GC=F"
    closed = [_bar(_et(_THURSDAY, 8), 80), _bar(_et(_THURSDAY, 12, 55), 7)]
    friday = _futures(_FRIDAY)
    history = _daily_before(_THURSDAY)
    forming = _bar(_et(_FRIDAY), 70)
    source = _SessionSource([*history, forming], [*closed, *friday])
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        now = _et(_THURSDAY, 20)
        assert _fetch_daily(cache, source, symbol, now) == [*history, forming]
        assert source.temporary_requests(_et(_THURSDAY - _DAY, 18)) == [
            (Timeframe.MIN5, _et(_THURSDAY - _DAY, 18), now),
        ]

        source.daily = history
        daily = _fetch_daily(cache, source, symbol, _et(_FRIDAY, 18, 10))
        assert all(bar.timestamp.date() != _THURSDAY for bar in daily)
        finished = _by_day(daily, _FRIDAY)
        assert isinstance(finished, TemporaryDailyBar)
        assert finished.timestamp == _et(_FRIDAY)
        assert _ohlcv(finished) == _ohlcv(_independent_daily(_et(_FRIDAY), [*closed, *friday]))


def test_btc_futures_monday_bar_includes_weekend_and_17_to_1755_bars(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "BTC=F"
    weekend = [
        _bar(_et(_FRIDAY, 18), 15), _bar(_et(_FRIDAY + _DAY, 6), 100),
        _bar(_et(_FRIDAY + 2 * _DAY, 17, 55), 8),
    ]
    regular = _futures(_MONDAY)
    maintenance = _five_minutes(_et(_MONDAY, 17), _et(_MONDAY, 18), 90)
    combined = [*weekend, *regular, *maintenance]
    source = _SessionSource(
        [*_daily_before(_MONDAY), _bar(_et(_MONDAY + _DAY), 140)],
        [_bar(_et(_FRIDAY, 17, 55), 700), *combined, _bar(_et(_MONDAY, 18), 700)],
    )
    now = _et(_MONDAY, 18, 10)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        daily = _fetch_daily(cache, source, symbol, now)
        finished = _by_day(daily, _MONDAY)
        assert isinstance(finished, TemporaryDailyBar)
        assert finished.timestamp == _et(_MONDAY)
        assert _ohlcv(finished) == _ohlcv(_independent_daily(_et(_MONDAY), combined))
        assert all(bar.timestamp.weekday() < 5 for bar in daily)
        assert source.temporary_requests(_et(_FRIDAY, 18)) == [
            (Timeframe.MIN5, _et(_FRIDAY, 18), now),
        ]


@pytest.mark.parametrize("failure", ["empty", "short open", "short close", "unavailable", "provider error"])
def test_two_missing_dates_use_one_five_minute_request_and_retry_hourly(
    tmp_path: Path, provider_registry: ProviderRegistry, failure: str, caplog: pytest.LogCaptureFixture,
) -> None:
    symbol = "XBI"
    first = _THURSDAY - 2 * _DAY
    start = _et(first, 9, 30)
    session = _five_minutes(start, _et(first, 16))
    rows = session[7:] if failure == "short open" else session[:-1] if failure == "short close" else []
    source = _SessionSource(_daily_before(first), rows)

    def fail() -> None:
        if failure == "unavailable":
            raise HistoryUnavailableError(symbol, Timeframe.MIN5)
        if failure == "provider error":
            raise RuntimeError("synthetic provider error")

    source.before_five_minute = fail
    now = _et(first + _DAY, 16, 10)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        with caplog.at_level("DEBUG", logger="data.temporary_daily"):
            assert _fetch_daily(cache, source, symbol, now) == source.daily
        assert bool(caplog.records) == (failure == "provider error")
        assert _fetch_daily(cache, source, symbol, now + timedelta(seconds=15)) == source.daily
        assert source.temporary_requests(start) == [(Timeframe.MIN5, start, now)]
        retried = now + timedelta(hours=1)
        assert _fetch_daily(cache, source, symbol, retried) == source.daily
        assert source.temporary_requests(start) == [
            (Timeframe.MIN5, start, now), (Timeframe.MIN5, start, retried),
        ]


@pytest.mark.parametrize("interrupt", [False, True])
def test_cancelled_or_interrupted_five_minute_request_stores_no_bar_or_retry(
    tmp_path: Path, provider_registry: ProviderRegistry, interrupt: bool,
) -> None:
    symbol = "GC=F"
    rows = _futures(_MONDAY)
    source = _SessionSource(_daily_before(_MONDAY), rows)
    cancellation = Event()
    now = _et(_MONDAY, 19)

    def stop_request() -> None:
        if interrupt:
            raise RequestCancelledError
        cancellation.set()

    source.before_five_minute = stop_request
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        if interrupt:
            assert _fetch_daily(cache, source, symbol, now, cancellation) == source.daily
        else:
            with pytest.raises(bar_sync.SyncCancelled):
                _fetch_daily(cache, source, symbol, now, cancellation)
        assert cache.deferred_temporary_daily_dates(_YAHOO, symbol, _ms(now)) == set()
        source.before_five_minute = None
        daily = _fetch_daily(cache, source, symbol, now)
        assert isinstance(_by_day(daily, _MONDAY), TemporaryDailyBar)
        assert len(source.temporary_requests(rows[0].timestamp - 2 * _DAY)) == 2


def test_provider_midnight_utc_prevents_a_late_eastern_midnight_temporary_write(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "GC=F"
    provider = _bar(_utc(_MONDAY), 500)
    rows = _futures(_MONDAY)
    source = _SessionSource(_daily_before(_MONDAY), rows)
    path = str(tmp_path / "chart.db")

    def provider_arrives() -> None:
        with Cache(path, registry=provider_registry) as other:
            other.put_bars(_YAHOO, symbol, Timeframe.DAILY, [provider], hours=YAHOO.trading_hours(symbol))

    source.before_five_minute = provider_arrives
    now = _et(_MONDAY, 19)
    with Cache(path, registry=provider_registry) as cache:
        assert _fetch_daily(cache, source, symbol, now)[-1] == provider
        assert cache.deferred_temporary_daily_dates(_YAHOO, symbol, _ms(now)) == set()
        source.daily.append(provider)
        _fetch_daily(cache, source, symbol, now + timedelta(seconds=15))
        assert len(source.temporary_requests(rows[0].timestamp - 2 * _DAY)) == 1


@pytest.mark.parametrize("has_provider_history", [False, True])
def test_no_extra_request_with_complete_or_absent_provider_daily_history(
    tmp_path: Path, provider_registry: ProviderRegistry, has_provider_history: bool,
) -> None:
    symbol = "GC=F"
    rows = [*_daily_before(_MONDAY), _bar(_et(_MONDAY))] if has_provider_history else []
    source = _SessionSource(rows, _futures(_MONDAY))
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        for now in [_et(_MONDAY, 19), _et(_MONDAY + _DAY, 0, 10)]:
            assert _fetch_daily(cache, source, symbol, now) == rows
        assert [tf for tf, _, _ in source.calls] == [Timeframe.DAILY, Timeframe.DAILY]


@pytest.mark.parametrize(("timeframe", "days_indicator"), [
    (Timeframe.DAILY, False), (Timeframe.MIN30, False), (Timeframe.MIN30, True),
])
@pytest.mark.live_polling
def test_temporary_to_provider_poll_redraws_with_identical_ohlcv(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeframe: Timeframe, days_indicator: bool,
) -> None:
    symbol = "GC=F"
    monday = _futures(_MONDAY)
    forming = _bar(_et(_MONDAY + _DAY), 45)
    source = _SessionSource(
        [*_daily_before(_MONDAY), forming],
        [*monday, *_five_minutes(_et(_MONDAY, 18), _et(_MONDAY, 19))],
    )
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    window._live_refresh_timer.stop()
    now = _et(_MONDAY, 19)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    candles = _load(qtbot, window, symbol, timeframe)
    pivot = PivotPointsIndicator()
    window._single_pane._state.extensions = [ChartExtensionState(pivot.name(), pivot.default_params())]
    if days_indicator:
        _configure(window, 3)
    window._single_pane._reload_extensions(draw_bars=False)
    temporary = _by_day(
        window._cache.get_bars(_YAHOO, symbol, Timeframe.DAILY, 0, _ms(forming.timestamp)), _MONDAY,
    )
    provider = _independent_daily(_utc(_MONDAY) if days_indicator else _et(_MONDAY), monday)
    assert _ohlcv(temporary) == _ohlcv(provider)
    assert isinstance(temporary, TemporaryDailyBar)
    displayed = window._single_pane._current_series
    assert displayed is not None
    _poll(qtbot, window)
    assert window._single_pane._current_series is displayed

    source.daily = sorted([*source.daily, provider], key=lambda bar: bar.timestamp)
    _poll(qtbot, window)
    assert window._single_pane._current_series is not displayed
    assert window._single_pane._current_series is not None
    if timeframe == Timeframe.MIN30:
        assert window._single_pane._current_series.bars == candles
    else:
        assert _by_day(window._single_pane._current_series.bars, _MONDAY) == provider
        assert window._single_pane._current_series.bars[-1] == forming
    _poll(qtbot, window)
    assert len(source.temporary_requests(_et(_FRIDAY, 18))) == 1
    assert window._cache.deferred_temporary_daily_dates(_YAHOO, symbol, _ms(now)) == set()


@pytest.mark.live_polling
def test_thanksgiving_gap_does_not_request_five_minute_data_on_each_poll(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbol = "XBI"
    source = _SessionSource(_daily_before(_THURSDAY), [])
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    window._live_refresh_timer.stop()
    now = _et(_THURSDAY, 16, 5)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    assert _load(qtbot, window, symbol, Timeframe.DAILY) == source.daily

    displayed = window._single_pane._current_series
    for interval in (15, 30):
        monkeypatch.setattr(_FixedDateTime, "frozen", now + timedelta(seconds=interval))
        _poll(qtbot, window)
        assert displayed is window._single_pane._current_series
    assert [timeframe for timeframe, _, _ in source.calls] == [
        Timeframe.DAILY, Timeframe.MIN5, Timeframe.DAILY, Timeframe.DAILY,
    ]


def test_session_reference_and_values_survive_five_thirty_sixty_five_daily_and_weekly_loads(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbol = "GC=F"
    friday = _futures(_FRIDAY)
    official = _daily_before(_FRIDAY)
    forming = _bar(_et(_MONDAY), 76)
    sunday = _five_minutes(_et(_MONDAY - _DAY, 18), _et(_MONDAY - _DAY, 20), 40)
    source = _SessionSource([*official, forming], [*friday, *sunday])
    source.weekly = [_bar(_et(_MONDAY - 7 * _DAY), 90)]
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    now = _et(_MONDAY - _DAY, 20)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)

    daily = _load(qtbot, window, symbol, Timeframe.DAILY)
    assert daily[-1] == forming
    assert daily[-1].timestamp > now
    expected = _independent_daily(_et(_FRIDAY), friday)
    assert _ohlcv(_by_day(daily, _FRIDAY)) == _ohlcv(expected)

    _configure(window, 3)
    pivot = PivotPointsIndicator()
    window._single_pane._state.extensions.append(ChartExtensionState(pivot.name(), pivot.default_params()))
    plots = _capture_plots(window, monkeypatch)
    window._single_pane._reload_extensions()
    assert window._single_pane._current_series is not None and window._single_pane._current_series.bars == daily
    daily_values = _indicator_values(plots, 3)[:, -2]
    assert daily_values[0] == pytest.approx((official[-2].close + official[-1].close + expected.close) / 3)

    for timeframe in (Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.WEEKLY):
        plots.clear()
        bars = _load(qtbot, window, symbol, timeframe)
        series = window._single_pane._current_series
        assert series is not None and bars
        references, _ = window._single_pane._extension_runtime._daily_bars_for(series)
        assert references == daily
        if timeframe == Timeframe.WEEKLY:
            np.testing.assert_array_equal(_indicator_values(plots, 3)[:, -1], daily_values)
        else:
            last_value = _indicator_values(plots, 3)[0, -1]
            assert last_value == pytest.approx((official[-1].close + expected.close + bars[-1].close) / 3)
            rendered = window._single_pane._extension_runtime.render_all(series)
            pivot_pass = next(item for item in rendered if item.state.name == pivot.name())
            monday_pivot = next(
                segment for segment in pivot_pass.render.segments
                if segment.key.endswith(f"_{_MONDAY.isoformat()}_p")
            )
            assert monday_pivot.y_value == pytest.approx((expected.high + expected.low + expected.close) / 3)
            if timeframe == Timeframe.MIN30:
                previous = _indicator_values(plots, 3)[:, -1]
                older = _bar(_et(_FRIDAY - 8 * _DAY, 11), 75)
                window._single_pane._apply_history_merge(OHLCVSeries(symbol, timeframe, [older, *bars], hours=series.hours))
                np.testing.assert_array_equal(_indicator_values(plots, 3)[:, -1], previous)
    assert source.temporary_requests(_et(_FRIDAY - _DAY, 18)) == [
        (Timeframe.MIN5, _et(_FRIDAY - _DAY, 18), now),
    ]


def test_a_week_later_reopen_replaces_stale_tail_and_removes_old_weekend_rows(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbol = "GC=F"
    day = _MONDAY - 2 * 7 * _DAY
    next_day = day + _DAY
    later = day + 7 * _DAY
    earlier = _daily_before(day)
    old_duplicate = earlier[0].timestamp.date()
    earlier[0] = _bar(_et(old_duplicate), earlier[0].open)
    source = _SessionSource(
        [*earlier, _bar(_et(next_day), 180)],
        [*_futures(day), *_futures(later)],
    )
    path = tmp_path / "chart.db"
    first = _window(qtbot, path, monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", _et(day, 19))
    shown = _load(qtbot, first, symbol, Timeframe.DAILY)
    assert isinstance(_by_day(shown, day), TemporaryDailyBar)
    first.close()

    old_weekend = day - 8 * _DAY
    legacy = [_bar(_utc(stale), 700) for stale in (old_weekend, old_duplicate, day, next_day, later)]
    with sqlite3.connect(path) as connection:
        connection.executemany(
            """INSERT INTO bars (cache_namespace, symbol, timeframe, timestamp, open, high, low, close, volume)
               VALUES (?, ?, 'daily', ?, ?, ?, ?, ?, ?)""",
            [(_YAHOO, symbol, _ms(bar.timestamp), *_ohlcv(bar)) for bar in legacy],
        )

    source.daily = [
        *earlier,
        *[_bar(_et(day + i * _DAY), 200 + i) for i in range(5)],
        _bar(_et(later + _DAY), 350),
    ]
    source.calls.clear()
    reopened = _window(qtbot, path, monkeypatch, source)
    now = _et(later, 19)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    daily = _load(qtbot, reopened, symbol, Timeframe.DAILY)
    assert _raw_daily(reopened._cache, symbol) == source.daily
    assert _by_day(daily, day) == _by_day(source.daily, day)
    assert _by_day(daily, next_day) == _by_day(source.daily, next_day)
    assert len({bar.timestamp.date() for bar in daily}) == len(daily)
    assert all(bar.timestamp.weekday() < 5 for bar in daily)
    temporary = _by_day(daily, later)
    assert isinstance(temporary, TemporaryDailyBar)
    assert _ohlcv(temporary) == _ohlcv(_independent_daily(_et(later), _futures(later)))
    assert daily[-1].timestamp > now
    assert reopened._cache.get_bar_fetch_coverage(_YAHOO, symbol, Timeframe.DAILY) == (
        _ms(_START), _ms(_utc(later - 3 * _DAY)),
    )
    assert reopened._cache.get_basis_changes(_YAHOO, symbol) == []
    assert [tf for tf, _, _ in source.calls] == [Timeframe.DAILY, Timeframe.MIN5]


def test_an_empty_futures_daily_refresh_preserves_provider_rows(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "GC=F"
    source = _SessionSource([*_daily_before(_MONDAY), _bar(_et(_MONDAY), 500)], [])
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        now = _et(_MONDAY, 17, 30)
        first = _fetch_daily(cache, source, symbol, now)
        source.daily = []
        assert _fetch_daily(cache, source, symbol, now + timedelta(minutes=10)) == first
        assert _raw_daily(cache, symbol) == first


@pytest.mark.parametrize("symbol", ["GC=F", "BTC-USD"])
def test_recent_daily_revisions_are_excluded_from_basis_validation(
    tmp_path: Path, provider_registry: ProviderRegistry, symbol: str,
) -> None:
    now = _et(_MONDAY, 18, 30)
    older = _bar(_utc(_MONDAY - 60 * _DAY))
    recent = [_bar(_utc(day)) for day in (_FRIDAY, _MONDAY)]
    revised = [_scaled(bar, 0.5, 2) for bar in recent]
    assert detect_basis_change(recent, revised) is not None
    source = _SessionSource([older, *revised], [])
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        cache.put_bars(_YAHOO, symbol, Timeframe.DAILY, [older, *recent], hours=YAHOO.trading_hours(symbol))
        cache.replace_bar_fetch_coverage(_YAHOO, symbol, Timeframe.DAILY, _ms(_START), _ms(now))
        assert _fetch_daily(cache, source, symbol, now) == source.daily
        assert cache.get_basis_changes(_YAHOO, symbol) == []
        assert _raw_daily(cache, symbol) == source.daily
        assert [timeframe for timeframe, _, _ in source.calls] == [Timeframe.DAILY, Timeframe.MIN5]


@pytest.mark.parametrize("reset", ["rewind", "basis reset"])
def test_rewind_and_basis_reset_remove_existing_temporary_bars_and_retries(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reset: str,
) -> None:
    symbol = "GC=F"
    source = _SessionSource(_daily_before(_MONDAY), _futures(_MONDAY))
    now = _et(_MONDAY, 19)
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    daily = _load(qtbot, window, symbol, Timeframe.DAILY)
    assert isinstance(daily[-1], TemporaryDailyBar)
    cache = window._cache
    cleared = []

    def observe_reset() -> None:
        assert cache.get_bars(_YAHOO, symbol, Timeframe.DAILY, _ms(_utc(_MONDAY)), _ms(now)) == []
        assert cache.deferred_temporary_daily_dates(_YAHOO, symbol, _ms(now)) == set()
        cleared.append(True)

    if reset == "rewind":
        window.symbol_rewound.connect(observe_reset)
        from app.chart_workers import SymbolRefresh
        window._refresh_symbol(SymbolRefresh(_YAHOO, symbol, Aggregator(source)))
        rebuilt = _settled(qtbot, window)
    else:
        bar_sync.reset_for_basis_change(
            Aggregator(source), cache, _YAHOO, symbol, Timeframe.DAILY,
            BasisChange(0.5, 2, None), _START, now,
        )
        observe_reset()
        rebuilt = _fetch_daily(cache, source, symbol, now)
    assert cleared == [True]
    assert rebuilt == daily
    assert [tf for tf, _, _ in source.calls] == [Timeframe.DAILY, Timeframe.MIN5] * 2


def test_opening_pre_feature_database_preserves_history_and_creates_temporary_storage(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "GC=F"
    db_path = tmp_path / "chart.db"
    source = _SessionSource(_daily_before(_MONDAY), _futures(_MONDAY))
    now = _et(_MONDAY, 17, 30)
    with Cache(str(db_path), registry=provider_registry) as cache:
        assert _fetch_daily(cache, source, symbol, now) == source.daily
        coverage = cache.get_bar_fetch_coverage(_YAHOO, symbol, Timeframe.DAILY)
    with sqlite3.connect(db_path) as old:
        old.execute("DROP TABLE temporary_daily_bars")

    with Cache(str(db_path), registry=provider_registry) as reopened:
        assert _raw_daily(reopened, symbol) == source.daily
        assert reopened.get_bar_fetch_coverage(_YAHOO, symbol, Timeframe.DAILY) == coverage
        daily = _fetch_daily(reopened, source, symbol, _et(_MONDAY, 19))
        assert daily[:-1] == source.daily
        assert isinstance(daily[-1], TemporaryDailyBar)


def test_temporary_daily_inherits_caller_priority_instead_of_demoting_foreground(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "XBI"
    day = _THURSDAY - 2 * _DAY
    rows = _five_minutes(_et(day, 9, 30), _et(day, 16))
    source = _SessionSource(_daily_before(day), rows)
    seen: list[tuple[bool, Event | None]] = []
    source.before_five_minute = lambda: seen.append((is_background_request(), request_cancellation()))
    now = _et(day, 16, 10)
    fg_cancel = Event()
    bg_cancel = Event()

    with Cache(str(tmp_path / "fg.db"), registry=provider_registry) as cache:
        daily = _fetch_daily(cache, source, symbol, now, fg_cancel)
        assert isinstance(_by_day(daily, day), TemporaryDailyBar)
    with Cache(str(tmp_path / "bg.db"), registry=provider_registry) as cache:
        with background_requests(bg_cancel):
            daily = _fetch_daily(cache, source, symbol, now, bg_cancel)
            assert isinstance(_by_day(daily, day), TemporaryDailyBar)

    assert seen == [(False, fg_cancel), (True, bg_cancel)]


@pytest.mark.parametrize("holiday", [False, True], ids=["session_cached", "holiday_cached"])
def test_temporary_daily_uses_cached_five_minute_coverage_without_network_call(
    tmp_path: Path, provider_registry: ProviderRegistry, holiday: bool,
) -> None:
    symbol = "XBI"
    day = _THURSDAY
    start = _et(day, 9, 30)
    finish = _et(day, 16)
    rows = [] if holiday else _five_minutes(start, finish)
    source = _SessionSource(_daily_before(day), rows)
    now = _et(day, 16, 10)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        if rows:
            cache.put_bars(_YAHOO, symbol, Timeframe.MIN5, rows)
        cache.extend_bar_fetch_coverage(
            _YAHOO, symbol, Timeframe.MIN5, _ms(start), _ms(now),
        )
        daily = _fetch_daily(cache, source, symbol, now)
        assert [tf for tf, _, _ in source.calls] == [Timeframe.DAILY]
        if holiday:
            assert daily == source.daily
            assert cache.deferred_temporary_daily_dates(_YAHOO, symbol, _ms(now)) == {day}
        else:
            temporary = _by_day(daily, day)
            assert isinstance(temporary, TemporaryDailyBar)
            assert _ohlcv(temporary) == _ohlcv(_independent_daily(_et(day), rows))


class _SplitMissingDailySource(_AdjustedSource):
    def __init__(
        self,
        missing_day: date,
        ratio: float = 1.0,
        volume_factor: float = 1.0,
    ) -> None:
        super().__init__(timedelta(days=55), ratio=ratio, volume_factor=volume_factor)
        self.missing_day = missing_day

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        bars = super().fetch_bars(symbol, timeframe, start, end)
        if timeframe == Timeframe.DAILY:
            return [bar for bar in bars if bar.timestamp.date() != self.missing_day]
        return bars


def test_temporary_daily_after_split_matches_split_adjusted_daily_basis(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "chart.db"
    pre_split = _SplitMissingDailySource(_WEDNESDAY, ratio=1.0, volume_factor=1.0)
    first = _window(qtbot, db_path, monkeypatch, pre_split)
    monkeypatch.setattr(_FixedDateTime, "frozen", _et(_WEDNESDAY, 16, 10))
    _load(qtbot, first, _SYMBOL, Timeframe.MIN5)
    first.close()

    post_split = _SplitMissingDailySource(_WEDNESDAY, ratio=0.5, volume_factor=2.0)
    reopened = _window(qtbot, db_path, monkeypatch, post_split)
    monkeypatch.setattr(_FixedDateTime, "frozen", _et(_LAST_SESSION, 16, 10))
    daily = _load(qtbot, reopened, _SYMBOL, Timeframe.DAILY)

    tuesday = _by_day(daily, _WEDNESDAY - _DAY)
    wednesday = _by_day(daily, _WEDNESDAY)
    thursday = _by_day(daily, _EX_DATE)
    expected_wednesday_5m = post_split.fetch_bars(
        _SYMBOL, Timeframe.MIN5, _et(_WEDNESDAY, 9, 30), _et(_WEDNESDAY, 16),
    )
    expected_wednesday = _independent_daily(_et(_WEDNESDAY), expected_wednesday_5m)
    assert isinstance(wednesday, TemporaryDailyBar)
    assert tuesday.close < 100.0
    assert thursday.close >= 100.0
    assert _ohlcv(wednesday) == _ohlcv(expected_wednesday)


@pytest.mark.parametrize(("ratio", "volume_factor"), [(0.5, 2.0), (0.97, 1.0)], ids=["split", "dividend"])
def test_temporary_daily_with_cold_daily_cache_does_not_reuse_prior_day_five_minute_basis(
    tmp_path: Path, provider_registry: ProviderRegistry, ratio: float, volume_factor: float,
) -> None:
    pre_action = _SplitMissingDailySource(_WEDNESDAY, ratio=1.0, volume_factor=1.0)
    post_action = _SplitMissingDailySource(_WEDNESDAY, ratio=ratio, volume_factor=volume_factor)
    wed_start = _et(_WEDNESDAY, 9, 30)
    wed_end = _et(_WEDNESDAY, 16, 10)
    pre_rows = pre_action.fetch_bars(_SYMBOL, Timeframe.MIN5, wed_start, wed_end)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        cache.put_bars(_YAHOO, _SYMBOL, Timeframe.MIN5, pre_rows)
        cache.extend_bar_fetch_coverage(_YAHOO, _SYMBOL, Timeframe.MIN5, _ms(wed_start), _ms(wed_end))

        daily = bar_sync.fetch_series(
            Aggregator(post_action, YAHOO.trading_hours),
            cache,
            _YAHOO,
            _SYMBOL,
            Timeframe.DAILY,
            _et(_LAST_SESSION, 16, 10),
        ).bars

    wednesday = _by_day(daily, _WEDNESDAY)
    expected_rows = post_action.fetch_bars(_SYMBOL, Timeframe.MIN5, wed_start, _et(_WEDNESDAY, 16))
    assert isinstance(wednesday, TemporaryDailyBar)
    assert _ohlcv(wednesday) == _ohlcv(_independent_daily(_et(_WEDNESDAY), expected_rows))


def test_cancelled_chart_load_stops_temporary_daily_five_minute_fetch(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from requests import PreparedRequest, Response  # type: ignore[import-untyped]
    from requests.adapters import HTTPAdapter  # type: ignore[import-untyped]
    from providers.alpaca import ALPACA_PAPER_CONNECTION_ID, MarketDataFeed
    from providers.alpaca import implementation as alpaca_provider
    from providers.alpaca.implementation import AlpacaProvider
    from test_alpaca_provider import _FakeTime, _json_response, _limiter, _raw_bar

    fake_clock = _FakeTime()
    limiter = _limiter(fake_clock)
    for _ in range(3):
        limiter.wait(background=False)  # only the 3-token background reserve remains
    monkeypatch.setattr(alpaca_provider, "_REQUEST_LIMITER", limiter)

    day = _THURSDAY - 2 * _DAY
    now = _et(day, 16, 10)
    first_page_sent = Event()
    release_first_page = Event()
    five_minute_pages: list[str] = []
    seen_priority: list[tuple[bool, Event | None]] = []

    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        url = str(request.url)
        if "timeframe=5Min" in url:
            five_minute_pages.append(url)
            seen_priority.append((is_background_request(), request_cancellation()))
            first_page_sent.set()
            assert release_first_page.wait(timeout=10.0)
            payload: dict[str, Any] = {
                "bars": {"XBI": [_raw_bar(f"{day.isoformat()}T14:30:00Z", 50.0)]},
                "next_page_token": "page-2" if len(five_minute_pages) < 2 else None,
            }
        else:
            symbol = "QQQ" if "symbols=QQQ" in url else "XBI"
            daily_rows = [
                _raw_bar(f"{(day - i * _DAY).isoformat()}T00:00:00Z", 40.0 + i)
                for i in range(5, 0, -1)
                if (day - i * _DAY).weekday() < 5
            ]
            if symbol == "QQQ":
                daily_rows.append(_raw_bar(f"{day.isoformat()}T00:00:00Z", 46.0))
            payload = {"bars": {symbol: daily_rows}, "next_page_token": None}
        response = _json_response(200, payload)
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    provider = AlpacaProvider("synthetic-key-id", "synthetic-secret-value", MarketDataFeed.IEX)
    window = _window(
        qtbot, tmp_path / "chart.db", monkeypatch, provider, ALPACA_PAPER_CONNECTION_ID,
    )
    monkeypatch.setattr(_FixedDateTime, "frozen", now)

    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    qtbot.waitUntil(first_page_sent.is_set, timeout=10_000)
    first_task = next(iter(window._chart_load_tasks.values()))
    namespace = first_task.request.cache_namespace

    # Switching symbols cancels the in-flight XBI chart load while page 1 is in flight.
    window._single_pane._state.symbol = "QQQ"
    window._single_pane._load()
    release_first_page.set()

    shown = _settled(qtbot, window)
    assert window._single_pane._current_series is not None and window._single_pane._current_series.symbol == "QQQ"
    assert shown[-1].timestamp.date() == day
    assert len(five_minute_pages) == 1
    assert seen_priority == [(False, first_task.cancellation_event)]
    assert fake_clock.sleeps == []
    assert window._cache.deferred_temporary_daily_dates(namespace, "XBI", _ms(now)) == set()
    xbi_daily = window._cache.get_bars(namespace, "XBI", Timeframe.DAILY, 0, _ms(now))
    assert not any(isinstance(bar, TemporaryDailyBar) for bar in xbi_daily)
