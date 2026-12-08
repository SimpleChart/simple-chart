from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from data import bar_sync, history_policy
from data.aggregator import Aggregator
from data.cache import Cache, TemporaryDailyBar
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.provider.base import DataProvider
from data.provider.registry import ProviderRegistry
from data.session import MARKET_TIMEZONE, daily_bar_date
from data.timestamps import datetime_to_ms
from data.trading_hours import US_EQUITY, TradingHours
from provider_support import startup_registry

_NS = "test-provider"
_JOIN_TIMEOUT = 10.0
_NO_ENTRY_WAIT = 0.03


def _et(day: date, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=MARKET_TIMEZONE).astimezone(UTC)


def _daily_bars(
    days: list[date],
    *,
    price: float = 100.0,
    volume: int = 1_000,
) -> list[Bar]:
    return [
        Bar(_et(day, 0, 0), price, price * 1.02, price * 0.98, price * 1.01, volume)
        for day in days
    ]


def _weekly_bars(
    mondays: list[date],
    *,
    price: float = 100.0,
    volume: int = 5_000,
) -> list[Bar]:
    return [
        Bar(_et(monday, 0, 0), price, price * 1.03, price * 0.97, price * 1.01, volume)
        for monday in mondays
    ]


def _session_5m_bars(
    day: date,
    *,
    price: float = 100.0,
    volume: int = 100,
    bar_count: int = 78,
) -> list[Bar]:
    start = _et(day, 9, 30)
    return [
        Bar(
            start + timedelta(minutes=5 * idx),
            price,
            price * 1.01,
            price * 0.99,
            price * 1.005,
            volume,
        )
        for idx in range(bar_count)
    ]


def _session_1m_bars(
    day: date,
    *,
    price: float = 100.0,
    volume: int = 20,
    bar_count: int = 39,
) -> list[Bar]:
    start = _et(day, 9, 30)
    return [
        Bar(
            start + timedelta(minutes=idx),
            price,
            price * 1.01,
            price * 0.99,
            price * 1.005,
            volume,
        )
        for idx in range(bar_count)
    ]


def _wait_for_waiters(
    cache: Cache,
    namespace: str,
    symbol: str,
    group: str,
    expected: int,
    *,
    timeout: float = 1.5,
) -> Any:
    lock = bar_sync._get_sync_lock(cache, namespace, symbol, group)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with lock._cond:
            if len(lock._waiters) >= expected:
                return lock
        time.sleep(0.002)
    raise AssertionError(f"Expected {expected} waiter(s) on sync group {group!r}")


def _run_in_thread(
    target: Callable[[], Any],
) -> tuple[threading.Thread, dict[str, Any]]:
    outcome: dict[str, Any] = {}

    def runner() -> None:
        try:
            outcome["result"] = target()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    return thread, outcome


def _join_ok(thread: threading.Thread, outcome: dict[str, Any]) -> Any:
    thread.join(_JOIN_TIMEOUT)
    assert not thread.is_alive(), "Worker thread did not finish before timeout (possible deadlock)"
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result")


class _StubProvider(DataProvider):
    def __init__(
        self,
        bars_by_tf: dict[Timeframe, list[Bar]],
        *,
        native: list[Timeframe] | None = None,
        on_fetch: Callable[[str, Timeframe, datetime, datetime], list[Bar] | None] | None = None,
    ) -> None:
        self._bars_by_tf = bars_by_tf
        self._native = native if native is not None else list(bars_by_tf.keys())
        self._on_fetch = on_fetch
        self._calls_lock = threading.Lock()
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        with self._calls_lock:
            self.calls.append((symbol, timeframe, start, end))
        if self._on_fetch is not None:
            override = self._on_fetch(symbol, timeframe, start, end)
            if override is not None:
                return override
        return [
            bar
            for bar in self._bars_by_tf.get(timeframe, [])
            if start <= bar.timestamp < end
        ]

    def fetch_snapshots(self, _symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, _symbol: str) -> Level1Quote | None:
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return list(self._native)

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        return None


def _equity_aggregator(provider: DataProvider) -> Aggregator:
    return Aggregator(provider, trading_hours=lambda _symbol: US_EQUITY)


def _registry() -> ProviderRegistry:
    return startup_registry()


def _seeded_db(tmp_path: Path, name: str, registry: ProviderRegistry) -> str:
    db_path = str(tmp_path / name)
    with Cache(db_path, registry=registry):
        pass
    return db_path


def test_daily_and_30m_cold_symbol_after_settlement_downloads_daily_once(
    tmp_path: Path,
) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "cold-settled.db", registry)
    symbol = "TSLA"
    now = _et(date(2026, 11, 4), 16, 30)  # Wednesday after settlement
    daily_bars = _daily_bars([date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)])
    intraday_bars = [
        Bar(_et(date(2026, 11, 4), 9, 30) + timedelta(minutes=30 * i), 100.0, 101.0, 99.0, 100.5, 500)
        for i in range(13)
    ]

    daily_entered = threading.Event()
    intraday_overlapped = threading.Event()
    release_daily = threading.Event()
    daily_concurrency_error: list[str] = []
    daily_active = threading.Lock()

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY:
            if not daily_active.acquire(blocking=False):
                daily_concurrency_error.append("concurrent DAILY fetch")
            else:
                try:
                    daily_entered.set()
                    assert release_daily.wait(_JOIN_TIMEOUT)
                finally:
                    daily_active.release()
        elif tf == Timeframe.MIN30:
            if daily_entered.is_set() and not release_daily.is_set():
                intraday_overlapped.set()
        return None

    provider = _StubProvider(
        {Timeframe.DAILY: daily_bars, Timeframe.MIN30: intraday_bars},
        on_fetch=on_fetch,
    )
    aggregator = _equity_aggregator(provider)

    def run_daily() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series_with_concurrent_references(
                aggregator, db_path, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    def run_30m() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series_with_concurrent_references(
                aggregator, db_path, cache, _NS, symbol, Timeframe.MIN30, now,
            )

    t_daily, out_daily = _run_in_thread(run_daily)
    try:
        assert daily_entered.wait(_JOIN_TIMEOUT)
        t_30m, out_30m = _run_in_thread(run_30m)
        try:
            assert intraday_overlapped.wait(_JOIN_TIMEOUT)
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "daily", 1)
            release_daily.set()
            series_30m = _join_ok(t_30m, out_30m)
        finally:
            release_daily.set()
            t_30m.join(_JOIN_TIMEOUT)
        series_daily = _join_ok(t_daily, out_daily)
    finally:
        release_daily.set()
        t_daily.join(_JOIN_TIMEOUT)

    assert not daily_concurrency_error
    daily_calls = [call for call in provider.calls if call[1] == Timeframe.DAILY]
    assert len(daily_calls) == 1
    assert len(series_daily.bars) == 3
    assert len(series_30m.bars) == 13


def test_daily_and_30m_cold_symbol_during_market_hours_single_full_daily_download(
    tmp_path: Path,
) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "cold-rth.db", registry)
    symbol = "TSLA"
    now = _et(date(2026, 11, 4), 11, 0)  # Wednesday during regular market hours
    daily_bars = _daily_bars([date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)])
    intraday_bars = [
        Bar(_et(date(2026, 11, 4), 9, 30), 100.0, 101.0, 99.0, 100.5, 500),
        Bar(_et(date(2026, 11, 4), 10, 0), 100.5, 101.5, 100.0, 101.0, 500),
    ]

    daily_entered = threading.Event()
    release_daily = threading.Event()

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY and not daily_entered.is_set():
            daily_entered.set()
            assert release_daily.wait(_JOIN_TIMEOUT)
        return None

    provider = _StubProvider(
        {Timeframe.DAILY: daily_bars, Timeframe.MIN30: intraday_bars},
        on_fetch=on_fetch,
    )
    aggregator = _equity_aggregator(provider)
    full_daily_start = history_policy.history_start(
        Timeframe.DAILY,
        aggregator,
        history_policy.history_end(Timeframe.DAILY, aggregator, now),
        US_EQUITY,
    )

    def run_daily() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series_with_concurrent_references(
                aggregator, db_path, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    def run_30m() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series_with_concurrent_references(
                aggregator, db_path, cache, _NS, symbol, Timeframe.MIN30, now,
            )

    t_daily, out_daily = _run_in_thread(run_daily)
    try:
        assert daily_entered.wait(_JOIN_TIMEOUT)
        t_30m, out_30m = _run_in_thread(run_30m)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "daily", 1)
            release_daily.set()
            _join_ok(t_30m, out_30m)
        finally:
            release_daily.set()
            t_30m.join(_JOIN_TIMEOUT)
        _join_ok(t_daily, out_daily)
    finally:
        release_daily.set()
        t_daily.join(_JOIN_TIMEOUT)

    daily_calls = [call for call in provider.calls if call[1] == Timeframe.DAILY]
    full_downloads = [call for call in daily_calls if call[2] <= full_daily_start]
    tail_downloads = [call for call in daily_calls if call[2] > full_daily_start]
    assert len(full_downloads) == 1
    assert len(tail_downloads) <= 1


def test_daily_and_weekly_basis_reset_never_interleaves_with_weekly_write(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "daily-weekly-basis.db")
    registry = _registry()
    symbol = "AAPL"
    now = _et(date(2026, 11, 4), 16, 30)
    old_days = [date(2026, 10, 26), date(2026, 10, 27), date(2026, 10, 28)]
    old_mondays = [date(2026, 10, 19), date(2026, 10, 26)]
    old_daily = _daily_bars(old_days, price=100.0, volume=1_000)
    old_weekly = _weekly_bars(old_mondays, price=100.0, volume=5_000)
    new_daily = _daily_bars(
        [*old_days, date(2026, 11, 4)],
        price=50.0,
        volume=2_000,
    )
    stale_weekly_reply = _weekly_bars(
        [*old_mondays, date(2026, 11, 2)],
        price=100.0,
        volume=5_000,
    )

    with Cache(db_path, registry=registry) as seed_cache:
        seed_cache.put_bars(_NS, symbol, Timeframe.DAILY, old_daily, hours=US_EQUITY)
        seed_cache.replace_bar_fetch_coverage(
            _NS,
            symbol,
            Timeframe.DAILY,
            datetime_to_ms(_et(date(2026, 10, 1), 0, 0)),
            datetime_to_ms(_et(date(2026, 10, 29), 0, 0)),
        )
        seed_cache.put_bars(_NS, symbol, Timeframe.WEEKLY, old_weekly, hours=US_EQUITY)
        seed_cache.replace_bar_fetch_coverage(
            _NS,
            symbol,
            Timeframe.WEEKLY,
            datetime_to_ms(_et(date(2026, 10, 1), 0, 0)),
            datetime_to_ms(_et(date(2026, 10, 26), 0, 0)),
        )

    weekly_entered = threading.Event()
    weekly_release = threading.Event()
    daily_entered = threading.Event()
    daily_ran_during_weekly = False

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        nonlocal daily_ran_during_weekly
        if tf == Timeframe.WEEKLY:
            weekly_entered.set()
            assert weekly_release.wait(_JOIN_TIMEOUT)
        elif tf == Timeframe.DAILY:
            if weekly_entered.is_set() and not weekly_release.is_set():
                daily_ran_during_weekly = True
            daily_entered.set()
        return None

    provider = _StubProvider(
        {Timeframe.DAILY: new_daily, Timeframe.WEEKLY: stale_weekly_reply},
        on_fetch=on_fetch,
    )
    aggregator = _equity_aggregator(provider)

    def run_weekly() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.WEEKLY, now,
            )

    def run_daily() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    t_weekly, out_weekly = _run_in_thread(run_weekly)
    try:
        assert weekly_entered.wait(_JOIN_TIMEOUT)
        t_daily, out_daily = _run_in_thread(run_daily)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "daily", 1)
            assert not daily_entered.wait(_NO_ENTRY_WAIT)
            weekly_release.set()
            _join_ok(t_daily, out_daily)
        finally:
            weekly_release.set()
            t_daily.join(_JOIN_TIMEOUT)
        _join_ok(t_weekly, out_weekly)
    finally:
        weekly_release.set()
        t_weekly.join(_JOIN_TIMEOUT)

    assert not daily_ran_during_weekly
    with Cache(db_path, registry=registry) as check_cache:
        daily_cached = check_cache.get_bars(
            _NS, symbol, Timeframe.DAILY, 0, datetime_to_ms(now) + 86_400_000,
        )
        weekly_cached = check_cache.get_bars(
            _NS, symbol, Timeframe.WEEKLY, 0, datetime_to_ms(now) + 86_400_000,
        )
        weekly_cov = check_cache.get_bar_fetch_coverage(_NS, symbol, Timeframe.WEEKLY)
    assert all(bar.open == pytest.approx(50.0) for bar in daily_cached)
    assert weekly_cached == []
    assert weekly_cov is None


def test_39m_raw_read_to_materialize_never_interleaves_with_5m_basis_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = str(tmp_path / "synth-basis-race.db")
    registry = _registry()
    symbol = "NVDA"
    day1 = date(2026, 11, 2)
    day2 = date(2026, 11, 3)
    day3 = date(2026, 11, 4)
    now = _et(day3, 16, 30)
    history_start = _et(day1, 9, 30)

    old_5m = [*_session_5m_bars(day1, price=100.0, volume=100), *_session_5m_bars(day2, price=100.0, volume=100)]
    new_5m = [
        *_session_5m_bars(day1, price=50.0, volume=200),
        *_session_5m_bars(day2, price=50.0, volume=200),
        *_session_5m_bars(day3, price=50.0, volume=200),
    ]

    with Cache(db_path, registry=registry) as seed_cache:
        seed_cache.put_bars(_NS, symbol, Timeframe.MIN5, old_5m, hours=US_EQUITY)
        seed_cache.replace_bar_fetch_coverage(
            _NS,
            symbol,
            Timeframe.MIN5,
            datetime_to_ms(_et(day1, 9, 30)),
            datetime_to_ms(_et(day2, 16, 0)),
        )

    after_raw_read = threading.Event()
    allow_materialize = threading.Event()
    min5_basis_entered = threading.Event()
    min5_ran_during_materialize = False

    original_synthesize = Aggregator.synthesize_cached_bars

    def gated_synthesize(
        self: Aggregator,
        bars: list[Bar],
        timeframe: Timeframe,
        hours: TradingHours | None = US_EQUITY,
    ) -> list[Bar]:
        result = original_synthesize(self, bars, timeframe, hours)
        if timeframe == Timeframe.MIN39:
            after_raw_read.set()
            assert allow_materialize.wait(_JOIN_TIMEOUT)
        return result

    monkeypatch.setattr(Aggregator, "synthesize_cached_bars", gated_synthesize)

    old_provider = _StubProvider({Timeframe.MIN5: old_5m})
    old_aggregator = _equity_aggregator(old_provider)

    def on_split_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        nonlocal min5_ran_during_materialize
        if tf == Timeframe.MIN5:
            if after_raw_read.is_set() and not allow_materialize.is_set():
                min5_ran_during_materialize = True
            min5_basis_entered.set()
        return None

    split_provider = _StubProvider({Timeframe.MIN5: new_5m}, on_fetch=on_split_fetch)
    split_aggregator = _equity_aggregator(split_provider)

    def run_39m() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_synthesized_series(
                old_aggregator,
                cache,
                _NS,
                symbol,
                Timeframe.MIN39,
                history_start,
                _et(day2, 16, 0),
            )

    def run_5m_split() -> bool:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_and_cache_bars(
                split_aggregator,
                cache,
                _NS,
                symbol,
                Timeframe.MIN5,
                history_start,
                now,
            )

    t_39m, out_39m = _run_in_thread(run_39m)
    try:
        assert after_raw_read.wait(_JOIN_TIMEOUT)
        t_5m, out_5m = _run_in_thread(run_5m_split)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "5m", 1)
            assert not min5_basis_entered.wait(_NO_ENTRY_WAIT)
            allow_materialize.set()
            reset = _join_ok(t_5m, out_5m)
            assert reset is True
        finally:
            allow_materialize.set()
            t_5m.join(_JOIN_TIMEOUT)
        _join_ok(t_39m, out_39m)
    finally:
        allow_materialize.set()
        t_39m.join(_JOIN_TIMEOUT)

    assert not min5_ran_during_materialize
    with Cache(db_path, registry=registry) as check_cache:
        bars_39m = check_cache.get_bars(_NS, symbol, Timeframe.MIN39, 0, datetime_to_ms(now))
        cov_39m = check_cache.get_bar_fetch_coverage(_NS, symbol, Timeframe.MIN39)
        bars_5m = check_cache.get_bars(_NS, symbol, Timeframe.MIN5, 0, datetime_to_ms(now))
    assert bars_39m == []
    assert cov_39m is None
    assert bars_5m and all(bar.open == pytest.approx(50.0) for bar in bars_5m)


@pytest.mark.parametrize("via_fetch_series", [False, True])
def test_synthesized_retry_after_basis_redownload_does_not_deadlock(
    tmp_path: Path,
    via_fetch_series: bool,
) -> None:
    db_path = str(tmp_path / f"synth-retry-{via_fetch_series}.db")
    registry = _registry()
    symbol = "AMD"
    day1 = date(2026, 11, 2)
    day2 = date(2026, 11, 3)
    day3 = date(2026, 11, 4)
    now = _et(day3, 16, 30)
    history_start = _et(day1, 9, 30)

    old_5m = [*_session_5m_bars(day1, price=100.0, volume=100), *_session_5m_bars(day2, price=100.0, volume=100)]
    new_5m = [
        *_session_5m_bars(day1, price=50.0, volume=200),
        *_session_5m_bars(day2, price=50.0, volume=200),
        *_session_5m_bars(day3, price=50.0, volume=200),
    ]

    old_aggregator = _equity_aggregator(_StubProvider({Timeframe.MIN5: old_5m}))
    with Cache(db_path, registry=registry) as seed_cache:
        bar_sync.fetch_synthesized_series(
            old_aggregator,
            seed_cache,
            _NS,
            symbol,
            Timeframe.MIN39,
            history_start,
            _et(day2, 16, 30),
        )

    split_aggregator = _equity_aggregator(_StubProvider({Timeframe.MIN5: new_5m}))

    def run_retry() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            if via_fetch_series:
                return bar_sync.fetch_series(
                    split_aggregator,
                    cache,
                    _NS,
                    symbol,
                    Timeframe.MIN39,
                    now,
                    history_start=history_start,
                )
            return bar_sync.fetch_synthesized_series(
                split_aggregator,
                cache,
                _NS,
                symbol,
                Timeframe.MIN39,
                history_start,
                now,
            )

    thread, outcome = _run_in_thread(run_retry)
    series = _join_ok(thread, outcome)

    assert series.bars
    assert all(bar.open == pytest.approx(50.0) for bar in series.bars)


def test_after_close_refresh_temporary_daily_fetches_5m_once(tmp_path: Path) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "temp-daily.db", registry)
    symbol = "MSFT"
    friday = date(2026, 10, 30)
    monday = date(2026, 11, 2)
    now = _et(monday, 16, 30)

    daily_bars = _daily_bars([date(2026, 10, 29), friday], price=200.0)
    monday_5m = _session_5m_bars(monday, price=205.0, volume=100, bar_count=78)

    min5_entered = threading.Event()
    release_min5 = threading.Event()

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.MIN5 and not min5_entered.is_set():
            min5_entered.set()
            assert release_min5.wait(_JOIN_TIMEOUT)
        return None

    provider = _StubProvider(
        {Timeframe.DAILY: daily_bars, Timeframe.MIN5: monday_5m},
        on_fetch=on_fetch,
    )
    aggregator = _equity_aggregator(provider)

    def run_daily() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    def run_refs() -> None:
        with Cache(db_path, registry=registry) as cache:
            bar_sync.refresh_daily_references(
                aggregator, cache, _NS, symbol, now, None,
            )

    t_daily, out_daily = _run_in_thread(run_daily)
    try:
        assert min5_entered.wait(_JOIN_TIMEOUT)
        t_refs, out_refs = _run_in_thread(run_refs)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "daily", 1)
            release_min5.set()
            _join_ok(t_refs, out_refs)
        finally:
            release_min5.set()
            t_refs.join(_JOIN_TIMEOUT)
        series = _join_ok(t_daily, out_daily)
    finally:
        release_min5.set()
        t_daily.join(_JOIN_TIMEOUT)

    min5_calls = [call for call in provider.calls if call[1] == Timeframe.MIN5]
    assert len(min5_calls) == 1
    assert any(
        isinstance(bar, TemporaryDailyBar) and daily_bar_date(bar.timestamp, US_EQUITY) == monday
        for bar in series.bars
    )


def test_fifo_65m_first_phase_runs_before_39m_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "fifo-order.db", registry)
    symbol = "META"
    day1 = date(2026, 11, 2)
    day2 = date(2026, 11, 3)
    day3 = date(2026, 11, 4)
    now = _et(day3, 16, 30)
    recent_39 = _et(day3, 9, 30)
    recent_65 = _et(day2, 9, 30)
    full_start = _et(day1, 9, 30)

    bars_5m = [
        *_session_5m_bars(day1, price=100.0),
        *_session_5m_bars(day2, price=101.0),
        *_session_5m_bars(day3, price=102.0),
    ]
    provider = _StubProvider({Timeframe.MIN5: bars_5m})
    aggregator = _equity_aggregator(provider)

    order_lock = threading.Lock()
    order: list[str] = []
    phase1_39_entered = threading.Event()
    release_phase1_39 = threading.Event()

    original_unlocked = bar_sync._fetch_synthesized_series_unlocked

    def tracked_unlocked(
        agg: Aggregator,
        cache: Cache,
        cache_namespace: str,
        sym: str,
        timeframe: Timeframe,
        history_start: datetime,
        history_end: datetime,
        *,
        cancellation_event: threading.Event | None = None,
        on_history_progress: Callable[[int], None] | None = None,
    ) -> OHLCVSeries:
        label = (
            "39m-p1"
            if timeframe == Timeframe.MIN39 and history_start == recent_39
            else "39m-p2"
            if timeframe == Timeframe.MIN39
            else "65m-p1"
        )
        with order_lock:
            order.append(label)
        if label == "39m-p1":
            phase1_39_entered.set()
            assert release_phase1_39.wait(_JOIN_TIMEOUT)
        return original_unlocked(
            agg,
            cache,
            cache_namespace,
            sym,
            timeframe,
            history_start,
            history_end,
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )

    monkeypatch.setattr(bar_sync, "_fetch_synthesized_series_unlocked", tracked_unlocked)

    def run_39m() -> tuple[OHLCVSeries, OHLCVSeries]:
        with Cache(db_path, registry=registry) as cache:
            p1 = bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.MIN39, now, history_start=recent_39,
            )
            p2 = bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.MIN39, now, history_start=full_start,
            )
            return p1, p2

    def run_65m() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.MIN65, now, history_start=recent_65,
            )

    t_39, out_39 = _run_in_thread(run_39m)
    try:
        assert phase1_39_entered.wait(_JOIN_TIMEOUT)
        t_65, out_65 = _run_in_thread(run_65m)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "5m", 1)
            release_phase1_39.set()
            _join_ok(t_65, out_65)
        finally:
            release_phase1_39.set()
            t_65.join(_JOIN_TIMEOUT)
        _join_ok(t_39, out_39)
    finally:
        release_phase1_39.set()
        t_39.join(_JOIN_TIMEOUT)

    assert order == ["39m-p1", "65m-p1", "39m-p2"]


def test_cancellation_while_waiting_raises_promptly_and_releases_nothing(
    tmp_path: Path,
) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "cancel-waiter.db", registry)
    symbol = "GOOG"
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 3), date(2026, 11, 4)])

    holder_entered = threading.Event()
    release_holder = threading.Event()
    third_entered = threading.Event()
    call_count = 0
    call_lock = threading.Lock()

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        nonlocal call_count
        if tf == Timeframe.DAILY:
            with call_lock:
                call_count += 1
                idx = call_count
            if idx == 1:
                holder_entered.set()
                assert release_holder.wait(_JOIN_TIMEOUT)
            else:
                third_entered.set()
        return None

    provider = _StubProvider({Timeframe.DAILY: daily_bars}, on_fetch=on_fetch)
    aggregator = _equity_aggregator(provider)
    cancel_waiter = threading.Event()

    def run_holder() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    def run_cancelled_waiter() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator,
                cache,
                _NS,
                symbol,
                Timeframe.DAILY,
                now,
                cancellation_event=cancel_waiter,
            )

    def run_third_waiter() -> bool:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_and_cache_bars(
                aggregator,
                cache,
                _NS,
                symbol,
                Timeframe.DAILY,
                _et(date(2026, 11, 1), 0, 0),
                now + timedelta(days=1),
            )

    t_holder, out_holder = _run_in_thread(run_holder)
    try:
        assert holder_entered.wait(_JOIN_TIMEOUT)
        with Cache(db_path, registry=registry) as probe:
            t_cancel, out_cancel = _run_in_thread(run_cancelled_waiter)
            lock = _wait_for_waiters(probe, _NS, symbol, "daily", 1)
            t_third, out_third = _run_in_thread(run_third_waiter)
            _wait_for_waiters(probe, _NS, symbol, "daily", 2)

            started = time.monotonic()
            cancel_waiter.set()
            t_cancel.join(_JOIN_TIMEOUT)
            elapsed = time.monotonic() - started
            assert not t_cancel.is_alive()
            assert isinstance(out_cancel.get("error"), bar_sync.SyncCancelled)
            assert elapsed < 0.25

            # Cancelled waiter did not release the lock held by t_holder.
            with lock._cond:
                assert lock._held is True
            assert not third_entered.wait(_NO_ENTRY_WAIT)

            release_holder.set()
            _join_ok(t_holder, out_holder)
            _join_ok(t_third, out_third)
            assert third_entered.is_set()
            with lock._cond:
                assert lock._held is False
                assert len(lock._waiters) == 0
    finally:
        release_holder.set()
        t_holder.join(_JOIN_TIMEOUT)


def test_cancelled_head_waiter_wakes_next_waiter_without_stall(tmp_path: Path) -> None:
    db_path = str(tmp_path / "cancel-head.db")
    registry = _registry()
    with Cache(db_path, registry=registry) as cache:
        lock = bar_sync._get_sync_lock(cache, _NS, "NFLX", "daily")
        lock.acquire(None)
        cancel_head = threading.Event()
        tail_acquired = threading.Event()

        def head_waiter() -> None:
            lock.acquire(cancel_head)
            lock.release()

        def tail_waiter() -> None:
            lock.acquire(None)
            tail_acquired.set()
            lock.release()

        t_head, out_head = _run_in_thread(head_waiter)
        try:
            _wait_for_waiters(cache, _NS, "NFLX", "daily", 1)
            t_tail, out_tail = _run_in_thread(tail_waiter)
            try:
                _wait_for_waiters(cache, _NS, "NFLX", "daily", 2)
                cancel_head.set()
                lock.release()
                t_head.join(_JOIN_TIMEOUT)
                assert not t_head.is_alive()
                assert isinstance(out_head.get("error"), bar_sync.SyncCancelled)
                _join_ok(t_tail, out_tail)
                assert tail_acquired.is_set()
            finally:
                t_tail.join(_JOIN_TIMEOUT)
        finally:
            t_head.join(_JOIN_TIMEOUT)


def test_different_db_paths_do_not_contend(tmp_path: Path) -> None:
    registry = _registry()
    db_a = _seeded_db(tmp_path, "a.db", registry)
    db_b = _seeded_db(tmp_path, "b.db", registry)
    symbol = "SPY"
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 3), date(2026, 11, 4)])
    barrier = threading.Barrier(2, timeout=_JOIN_TIMEOUT)

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY:
            barrier.wait()
        return None

    provider = _StubProvider({Timeframe.DAILY: daily_bars}, on_fetch=on_fetch)
    aggregator = _equity_aggregator(provider)

    def run_on(db_path: str) -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    t1, out1 = _run_in_thread(lambda: run_on(db_a))
    t2, out2 = _run_in_thread(lambda: run_on(db_b))
    s1 = _join_ok(t1, out1)
    s2 = _join_ok(t2, out2)
    assert len(s1.bars) == 2 and len(s2.bars) == 2


def test_memory_caches_do_not_contend() -> None:
    registry = _registry()
    symbol = "SPY"
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 3), date(2026, 11, 4)])
    barrier = threading.Barrier(2, timeout=_JOIN_TIMEOUT)

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY:
            barrier.wait()
        return None

    provider = _StubProvider({Timeframe.DAILY: daily_bars}, on_fetch=on_fetch)
    aggregator = _equity_aggregator(provider)

    def run_mem() -> OHLCVSeries:
        with Cache(":memory:", registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    t1, out1 = _run_in_thread(run_mem)
    t2, out2 = _run_in_thread(run_mem)
    assert len(_join_ok(t1, out1).bars) == 2
    assert len(_join_ok(t2, out2).bars) == 2


def test_different_symbols_never_contend(tmp_path: Path) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "symbols.db", registry)
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 3), date(2026, 11, 4)])
    barrier = threading.Barrier(2, timeout=_JOIN_TIMEOUT)

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY:
            barrier.wait()
        return None

    provider = _StubProvider({Timeframe.DAILY: daily_bars}, on_fetch=on_fetch)
    aggregator = _equity_aggregator(provider)

    def run_symbol(symbol: str) -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, _NS, symbol, Timeframe.DAILY, now,
            )

    t1, out1 = _run_in_thread(lambda: run_symbol("AAPL"))
    t2, out2 = _run_in_thread(lambda: run_symbol("MSFT"))
    assert len(_join_ok(t1, out1).bars) == 2
    assert len(_join_ok(t2, out2).bars) == 2


def test_different_namespaces_never_contend(tmp_path: Path) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "namespaces.db", registry)
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 3), date(2026, 11, 4)])
    barrier = threading.Barrier(2, timeout=_JOIN_TIMEOUT)

    def on_fetch(_sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.DAILY:
            barrier.wait()
        return None

    provider = _StubProvider({Timeframe.DAILY: daily_bars}, on_fetch=on_fetch)
    aggregator = _equity_aggregator(provider)

    def run_ns(namespace: str) -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series(
                aggregator, cache, namespace, "AAPL", Timeframe.DAILY, now,
            )

    t1, out1 = _run_in_thread(lambda: run_ns("ns-a"))
    t2, out2 = _run_in_thread(lambda: run_ns("ns-b"))
    assert len(_join_ok(t1, out1).bars) == 2
    assert len(_join_ok(t2, out2).bars) == 2


def test_weekly_does_not_deadlock(tmp_path: Path) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "weekly.db", registry)
    symbol = "QQQ"
    now = _et(date(2026, 11, 4), 16, 30)
    daily_bars = _daily_bars([date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)])
    weekly_bars = _weekly_bars([date(2026, 10, 26), date(2026, 11, 2)])
    provider = _StubProvider({Timeframe.DAILY: daily_bars, Timeframe.WEEKLY: weekly_bars})
    aggregator = _equity_aggregator(provider)

    def run_weekly() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_series_with_concurrent_references(
                aggregator, db_path, cache, _NS, symbol, Timeframe.WEEKLY, now,
            )

    t1, out1 = _run_in_thread(run_weekly)
    t2, out2 = _run_in_thread(run_weekly)
    s1 = _join_ok(t1, out1)
    s2 = _join_ok(t2, out2)
    assert len(s1.bars) == 2
    assert len(s2.bars) == 2


def test_fetch_older_history_synthesized_locks_base_group_without_deadlock(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "older-synth.db")
    registry = _registry()
    symbol = "AMZN"
    day1 = date(2026, 11, 2)
    day2 = date(2026, 11, 3)
    day3 = date(2026, 11, 4)
    now = _et(day3, 16, 30)
    older_5m = _session_5m_bars(day1, price=100.0)
    recent_5m = [*_session_5m_bars(day2, price=100.0), *_session_5m_bars(day3, price=100.0)]

    seed_agg = _equity_aggregator(_StubProvider({Timeframe.MIN5: recent_5m}))
    with Cache(db_path, registry=registry) as seed_cache:
        seeded = bar_sync.fetch_synthesized_series(
            seed_agg, seed_cache, _NS, symbol, Timeframe.MIN39, _et(day2, 9, 30), now,
        )

    older_entered = threading.Event()
    release_older = threading.Event()
    concurrent_5m_entered = threading.Event()

    def on_older_fetch(_sym: str, tf: Timeframe, start: datetime, _end: datetime) -> list[Bar] | None:
        if tf == Timeframe.MIN5 and start < _et(day2, 9, 30):
            older_entered.set()
            assert release_older.wait(_JOIN_TIMEOUT)
        return None

    older_agg = _equity_aggregator(
        _StubProvider({Timeframe.MIN5: [*older_5m, *recent_5m]}, on_fetch=on_older_fetch),
    )

    def on_sibling_fetch(_sym: str, _tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        concurrent_5m_entered.set()
        return None

    sibling_agg = _equity_aggregator(
        _StubProvider({Timeframe.MIN5: [*older_5m, *recent_5m]}, on_fetch=on_sibling_fetch),
    )

    def run_older() -> tuple[OHLCVSeries | None, str]:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_older_history(
                older_agg,
                cache,
                _NS,
                symbol,
                Timeframe.MIN39,
                seeded.bars[0].timestamp,
                seeded.bars[-1].timestamp + timedelta(minutes=39),
                10,
                now,
                None,
            )

    def run_sibling_5m() -> bool:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_and_cache_bars(
                sibling_agg, cache, _NS, symbol, Timeframe.MIN5, _et(day1, 9, 30), now,
            )

    t_older, out_older = _run_in_thread(run_older)
    try:
        assert older_entered.wait(_JOIN_TIMEOUT)
        t_sibling, out_sibling = _run_in_thread(run_sibling_5m)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "5m", 1)
            assert not concurrent_5m_entered.wait(_NO_ENTRY_WAIT)
            release_older.set()
            _join_ok(t_sibling, out_sibling)
        finally:
            release_older.set()
            t_sibling.join(_JOIN_TIMEOUT)
        extended, outcome = _join_ok(t_older, out_older)
    finally:
        release_older.set()
        t_older.join(_JOIN_TIMEOUT)

    assert extended is not None
    assert outcome in (bar_sync.OLDER_MORE, bar_sync.OLDER_EXHAUSTED)
    assert extended.bars[0].timestamp < seeded.bars[0].timestamp


def test_materialize_older_cached_history_locks_base_group_without_deadlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = str(tmp_path / "mat-older.db")
    registry = _registry()
    symbol = "IWM"
    day1 = date(2026, 11, 2)
    day2 = date(2026, 11, 3)
    now = _et(day2, 16, 30)
    all_5m = [*_session_5m_bars(day1, price=100.0), *_session_5m_bars(day2, price=100.0)]

    seed_agg = _equity_aggregator(_StubProvider({Timeframe.MIN5: all_5m}))
    with Cache(db_path, registry=registry) as seed_cache:
        bar_sync.fetch_and_cache_bars(
            seed_agg, seed_cache, _NS, symbol, Timeframe.MIN5, _et(day1, 9, 30), now,
        )
        bar_sync.fetch_synthesized_series(
            seed_agg, seed_cache, _NS, symbol, Timeframe.MIN39, _et(day2, 9, 30), now,
        )

    mat_entered = threading.Event()
    release_mat = threading.Event()
    min5_entered = threading.Event()
    original_synthesize = Aggregator.synthesize_cached_bars

    def gated_synthesize(
        self: Aggregator,
        bars: list[Bar],
        timeframe: Timeframe,
        hours: TradingHours | None = US_EQUITY,
    ) -> list[Bar]:
        mat_entered.set()
        assert release_mat.wait(_JOIN_TIMEOUT)
        return original_synthesize(self, bars, timeframe, hours)

    monkeypatch.setattr(Aggregator, "synthesize_cached_bars", gated_synthesize)

    def on_5m(_sym: str, _tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        min5_entered.set()
        return None

    sibling_agg = _equity_aggregator(_StubProvider({Timeframe.MIN5: all_5m}, on_fetch=on_5m))

    def run_materialize() -> None:
        with Cache(db_path, registry=registry) as cache:
            bar_sync.materialize_older_cached_history(
                seed_agg,
                cache,
                _NS,
                symbol,
                Timeframe.MIN39,
                _et(day2, 9, 30),
                now,
                earliest_display_start=_et(day1, 9, 30),
            )

    def run_5m() -> bool:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_and_cache_bars(
                sibling_agg,
                cache,
                _NS,
                symbol,
                Timeframe.MIN5,
                _et(day1, 9, 30),
                now + timedelta(days=1),
            )

    t_mat, out_mat = _run_in_thread(run_materialize)
    try:
        assert mat_entered.wait(_JOIN_TIMEOUT)
        t_5m, out_5m = _run_in_thread(run_5m)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "5m", 1)
            assert not min5_entered.wait(_NO_ENTRY_WAIT)
            release_mat.set()
            _join_ok(t_5m, out_5m)
        finally:
            release_mat.set()
            t_5m.join(_JOIN_TIMEOUT)
        _join_ok(t_mat, out_mat)
    finally:
        release_mat.set()
        t_mat.join(_JOIN_TIMEOUT)

    with Cache(db_path, registry=registry) as check_cache:
        bars_39m = check_cache.get_bars(_NS, symbol, Timeframe.MIN39, 0, datetime_to_ms(now))
    assert any(bar.timestamp < _et(day2, 9, 30) for bar in bars_39m)


def test_sync_group_follows_provider_native_timeframe(tmp_path: Path) -> None:
    registry = _registry()
    db_path = _seeded_db(tmp_path, "native-1m.db", registry)
    symbol = "DIA"
    day1 = date(2026, 11, 2)
    now = _et(day1, 16, 30)
    bars_1m = _session_1m_bars(day1, price=100.0)

    entered_39 = threading.Event()
    release_39 = threading.Event()
    entered_1m = threading.Event()

    def on_39(_sym: str, _tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        entered_39.set()
        assert release_39.wait(_JOIN_TIMEOUT)
        return None

    def on_1m(_sym: str, _tf: Timeframe, _start: datetime, _end: datetime) -> list[Bar] | None:
        entered_1m.set()
        return None

    agg_39 = _equity_aggregator(
        _StubProvider({Timeframe.MIN1: bars_1m}, native=[Timeframe.MIN1], on_fetch=on_39),
    )
    agg_1m = _equity_aggregator(
        _StubProvider({Timeframe.MIN1: bars_1m}, native=[Timeframe.MIN1], on_fetch=on_1m),
    )

    def run_39() -> OHLCVSeries:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_synthesized_series(
                agg_39, cache, _NS, symbol, Timeframe.MIN39, _et(day1, 9, 30), now,
            )

    def run_1m() -> bool:
        with Cache(db_path, registry=registry) as cache:
            return bar_sync.fetch_and_cache_bars(
                agg_1m,
                cache,
                _NS,
                symbol,
                Timeframe.MIN1,
                _et(day1, 9, 30),
                now + timedelta(days=1),
            )

    t_39, out_39 = _run_in_thread(run_39)
    try:
        assert entered_39.wait(_JOIN_TIMEOUT)
        t_1m, out_1m = _run_in_thread(run_1m)
        try:
            with Cache(db_path, registry=registry) as probe:
                _wait_for_waiters(probe, _NS, symbol, "1m", 1)
            assert not entered_1m.wait(_NO_ENTRY_WAIT)
            release_39.set()
            _join_ok(t_1m, out_1m)
        finally:
            release_39.set()
            t_1m.join(_JOIN_TIMEOUT)
        _join_ok(t_39, out_39)
    finally:
        release_39.set()
        t_39.join(_JOIN_TIMEOUT)


def test_fifo_lock_serves_multiple_waiters_strictly_in_arrival_order(tmp_path: Path) -> None:
    db_path = str(tmp_path / "fifo-strict.db")
    registry = _registry()
    with Cache(db_path, registry=registry) as cache:
        lock = bar_sync._get_sync_lock(cache, _NS, "ORCL", "5m")
        lock.acquire(None)
        order: list[int] = []
        threads: list[tuple[threading.Thread, dict[str, Any]]] = []

        def make_waiter(idx: int) -> Callable[[], None]:
            def waiter() -> None:
                lock.acquire(None)
                try:
                    order.append(idx)
                finally:
                    lock.release()
            return waiter

        try:
            for idx in (1, 2, 3):
                threads.append(_run_in_thread(make_waiter(idx)))
                _wait_for_waiters(cache, _NS, "ORCL", "5m", idx)
        finally:
            lock.release()
        for thread, outcome in threads:
            _join_ok(thread, outcome)
    assert order == [1, 2, 3]
