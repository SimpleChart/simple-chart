from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any, ClassVar, Self
from zoneinfo import ZoneInfo

import pytest
from alpaca.data.requests import StockBarsRequest

import app.controller as controller_module
import app.extension_runtime as extension_runtime_module
from app.bar_comparison import BarComparisonRowKind, BarComparisonService
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.state import ChartExtensionState
from data import history_policy
from data.aggregator import Aggregator, resample
from data.bar_sync import (
    fetch_and_cache_bars as _fetch_and_cache_bars,
    fetch_series as _fetch_series,
)
from data.cache import Cache
from data.history_policy import live_refresh_due as _live_refresh_due
from data.models import Bar, BarCorrection, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.credentials import (
    CredentialStore,
    CredentialStoreAccess,
    ProviderCredentials,
    UnavailableCredentialStore,
)
from data.provider.registry import ProviderRegistry
from data.provider.spec import CredentialField
from data.session import (
    daily_session_is_settled,
    expected_last_session_bar_start,
    is_regular_session_timestamp,
    latest_expected_regular_session,
    regular_session_settled_at,
)
from data.trading_hours import US_EQUITY
from provider_support import alpaca_paper_connection, startup_registry, yfinance_connection
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID, MarketDataFeed
from providers.alpaca.implementation import AlpacaProvider
from providers.yahoo import PROVIDER as YAHOO


_ET = ZoneInfo("America/New_York")
_YAHOO_NS = yfinance_connection().cache_namespace
_ALPACA_NS = alpaca_paper_connection(MarketDataFeed.IEX).cache_namespace

_JULY3_EARLY = date(2025, 7, 3)
_NOV25_FULL = date(2026, 11, 25)
_NOV27_EARLY = date(2026, 11, 27)
_NOV30_FULL = date(2026, 11, 30)
_DEC24_EARLY = date(2026, 12, 24)


def _et(day: date, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=_ET)


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def _bar(timestamp: datetime, price: float, volume: int = 100) -> Bar:
    return Bar(
        timestamp=timestamp.astimezone(UTC),
        open=price,
        high=price + 1.0,
        low=price - 1.0,
        close=price + 0.5,
        volume=volume,
    )


def _session_bars(
    day: date,
    minutes: int,
    end_time: time,
    base_price: float = 100.0,
) -> list[Bar]:
    bars: list[Bar] = []
    slot = _et(day, 9, 30)
    end = _et(day, end_time.hour, end_time.minute)
    step = timedelta(minutes=minutes)
    while slot < end:
        bars.append(_bar(slot, base_price + len(bars) * 0.25, volume=100 + len(bars)))
        slot += step
    return bars


@dataclass
class _FakeAlpacaBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None


@dataclass
class _FakeAlpacaBarSet:
    data: dict[str, list[_FakeAlpacaBar]]


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class _FakeAlpacaClient:
    def __init__(self, bars: dict[str, list[_FakeAlpacaBar]]) -> None:
        self._bars = bars

    def get_stock_bars(self, request_params: StockBarsRequest) -> _FakeAlpacaBarSet:
        symbol = str(request_params.symbol_or_symbols)
        start = _as_utc(request_params.start if isinstance(request_params.start, datetime) else None)
        end = _as_utc(request_params.end if isinstance(request_params.end, datetime) else None)
        filtered = [
            bar
            for bar in self._bars.get(symbol, [])
            if (start is None or bar.timestamp >= start)
            and (end is None or bar.timestamp <= end)
        ]
        return _FakeAlpacaBarSet({symbol: filtered})

    def get_stock_snapshot(self, request_params: object) -> dict[str, Any]:
        return {}


class _MemoryProvider(DataProvider):
    def __init__(self, bars_by_tf: dict[Timeframe, list[Bar]]) -> None:
        self._bars_by_tf = bars_by_tf
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []
        self._lock = threading.Lock()

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.calls.append((symbol, timeframe, start, end))
        return [
            bar
            for bar in self._bars_by_tf.get(timeframe, [])
            if start <= bar.timestamp <= end
        ]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        return end - timedelta(days=55) if timeframe.is_intraday else None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN1,
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]


class _FixedDateTime(datetime):
    frozen: ClassVar[datetime] = datetime.fromtimestamp(0, UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        return cls.fromtimestamp(cls.frozen.timestamp(), tz=tz)


class _ConfiguredCredentialStore:
    def get(self, connection_id: str) -> ProviderCredentials | None:
        if connection_id == ALPACA_PAPER_CONNECTION_ID:
            return ProviderCredentials({"api_key_id": "test-key", "api_secret": "test-secret"})
        return None

    def read(
        self,
        connection_id: str,
        fields: tuple[CredentialField, ...],
        display_name: str,
    ) -> ProviderCredentials | None:
        if connection_id == ALPACA_PAPER_CONNECTION_ID:
            return ProviderCredentials({"api_key_id": "test-key", "api_secret": "test-secret"})
        return None

    def put(self, connection_id: str, credentials: ProviderCredentials) -> None:
        raise NotImplementedError

    def delete(self, connection_id: str) -> None:
        raise NotImplementedError


def _dump(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    with closing(sqlite3.connect(db_path)) as conn:
        tables = sorted(
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        )
        return {
            table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall())
            for table in tables
        }


def _prepare_pre_repair_db(db_path: Path) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "DELETE FROM application_settings WHERE setting_key = ?",
            ("early_close_intraday_bars_repaired",),
        )
        conn.execute("DROP TABLE temporary_daily_bars")


def _open_window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: DataProvider,
    now: datetime,
) -> tuple[MainWindow, list[str]]:
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(
            UnavailableCredentialStore("test"), False, "test",
        ),
    )
    monkeypatch.setattr(
        ProviderRegistry,
        "create_provider",
        staticmethod(lambda _connection, _store: provider),
    )
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    monkeypatch.setattr(controller_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(extension_runtime_module, "datetime", _FixedDateTime)
    warnings: list[str] = []
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, message: warnings.append(f"{title}: {message}"),
    )
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(db_path), provider_registry=provider_registry)
    qtbot.addWidget(window)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    return window, warnings


def _load_symbol(
    qtbot: Any,
    window: MainWindow,
    symbol: str,
    timeframe: Timeframe,
) -> tuple[list[OHLCVSeries], list[str]]:
    delivered: list[OHLCVSeries] = []
    errors: list[str] = []
    production_done = window._single_pane._on_chart_fetch_done
    production_error = window._single_pane._on_chart_fetch_error

    def record_done(request: Any, series: OHLCVSeries) -> None:
        delivered.append(series)
        production_done(request, series)

    def record_error(request: Any, message: str) -> None:
        errors.append(message)
        production_error(request, message)

    window._single_pane._on_chart_fetch_done = record_done  # type: ignore[method-assign]
    window._single_pane._on_chart_fetch_error = record_error  # type: ignore[method-assign]
    window._single_pane._state.symbol = symbol
    window._single_pane._state.timeframe = timeframe
    window._single_pane._load()
    request = window._single_pane._load_state.current_request
    assert request is not None
    qtbot.waitUntil(
        lambda: window._single_pane._load_state.is_terminal(request)
        and window._single_pane._load_state.pending_request is None
        and not window._chart_load_tasks,
        timeout=10_000,
    )
    return delivered, errors


@pytest.mark.parametrize("day", [_JULY3_EARLY, _NOV27_EARLY, _DEC24_EARLY])
def test_early_close_session_helpers_on_us_half_days(day: date) -> None:
    assert US_EQUITY.close_on(day) == time(13, 0)

    assert is_regular_session_timestamp(_et(day, 9, 29)) is False
    assert is_regular_session_timestamp(_et(day, 9, 30)) is True
    assert is_regular_session_timestamp(_et(day, 12, 59)) is True
    assert is_regular_session_timestamp(_et(day, 13, 0)) is False
    assert is_regular_session_timestamp(_et(day, 15, 55)) is False

    assert latest_expected_regular_session(_et(day, 12, 59)) == (day, True)
    assert latest_expected_regular_session(_et(day, 13, 0)) == (day, False)
    assert latest_expected_regular_session(_et(day, 14, 0)) == (day, False)

    assert daily_session_is_settled(_et(day, 13, 4, 59)) is False
    assert daily_session_is_settled(_et(day, 13, 5)) is True
    assert daily_session_is_settled(_et(day, 14, 0)) is True

    assert _live_refresh_due(US_EQUITY, _et(day, 13, 5)) is True
    assert _live_refresh_due(US_EQUITY, _et(day, 13, 6)) is False
    assert _live_refresh_due(US_EQUITY, _et(day, 14, 0)) is False

    expected_last = {
        Timeframe.MIN1: _et(day, 12, 59),
        Timeframe.MIN5: _et(day, 12, 55),
        Timeframe.MIN15: _et(day, 12, 45),
        Timeframe.MIN30: _et(day, 12, 30),
        Timeframe.MIN39: _et(day, 12, 45),
        Timeframe.MIN65: _et(day, 12, 45),
        Timeframe.DAILY: _et(day, 0, 0),
    }
    for timeframe, expected in expected_last.items():
        assert expected_last_session_bar_start(timeframe, day, _ET) == expected
        settled = regular_session_settled_at(timeframe, day, _ET)
        expected_settled = (
            _et(day + timedelta(days=1), 0, 0)
            if timeframe == Timeframe.DAILY
            else _et(day, 13, 0)
        )
        assert settled == expected_settled


@pytest.mark.parametrize("day", [_NOV25_FULL, _NOV30_FULL, date(2026, 7, 3)])
def test_full_days_and_non_regular_symbols_unchanged(day: date) -> None:
    assert US_EQUITY.close_on(day) == time(16, 0)
    assert is_regular_session_timestamp(_et(day, 13, 0)) is True
    assert is_regular_session_timestamp(_et(day, 15, 59)) is True
    assert is_regular_session_timestamp(_et(day, 16, 0)) is False
    assert latest_expected_regular_session(_et(day, 14, 0)) == (day, True)
    assert latest_expected_regular_session(_et(day, 16, 0)) == (day, False)
    assert daily_session_is_settled(_et(day, 14, 0)) is False
    assert daily_session_is_settled(_et(day, 16, 5)) is True
    assert _live_refresh_due(US_EQUITY, _et(day, 14, 0)) is True
    assert _live_refresh_due(US_EQUITY, _et(day, 16, 5)) is True
    assert _live_refresh_due(US_EQUITY, _et(day, 16, 6)) is False
    assert expected_last_session_bar_start(Timeframe.MIN39, day, _ET) == _et(day, 15, 21)
    assert expected_last_session_bar_start(Timeframe.MIN65, day, _ET) == _et(day, 14, 55)
    assert regular_session_settled_at(Timeframe.MIN5, day, _ET) == _et(day, 16, 0)
    assert regular_session_settled_at(Timeframe.DAILY, day, _ET) == _et(day + timedelta(days=1), 0, 0)

    for symbol in ("GC=F", "BTC-USD", "VOD.L", "^GSPC", "UNKNOWN_999"):
        assert _live_refresh_due(YAHOO.trading_hours(symbol), _et(_NOV27_EARLY, 14, 0)) is True


def test_alpaca_adapter_filters_half_days_and_keeps_adjacent_full_days() -> None:
    days_and_expected = [
        (_JULY3_EARLY, time(13, 0)),
        (_NOV25_FULL, time(16, 0)),
        (_NOV27_EARLY, time(13, 0)),
        (_NOV30_FULL, time(16, 0)),
        (_DEC24_EARLY, time(13, 0)),
    ]
    raw_bars: list[_FakeAlpacaBar] = []
    expected_timestamps: list[datetime] = []
    for day, close_time in days_and_expected:
        for slot_time in (time(9, 15), time(9, 30), time(12, 45), time(13, 0), time(13, 15), time(15, 45), time(16, 0)):
            stamp = _et(day, slot_time.hour, slot_time.minute).astimezone(UTC)
            raw_bars.append(_FakeAlpacaBar(stamp, 100.0, 101.0, 99.0, 100.5, 500))
            if time(9, 30) <= slot_time < close_time:
                expected_timestamps.append(stamp)

    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.IEX,
        client=_FakeAlpacaClient({"SPY": raw_bars}),
    )
    bars = provider.fetch_bars(
        "SPY",
        Timeframe.MIN15,
        _et(_JULY3_EARLY, 0, 0).astimezone(UTC),
        _et(_DEC24_EARLY, 23, 59).astimezone(UTC),
    )

    assert [bar.timestamp for bar in bars] == expected_timestamps


@pytest.mark.parametrize(
    ("timeframe", "expected_half_day_times", "expected_full_day_count", "expected_full_last"),
    [
        (
            Timeframe.MIN39,
            [time(9, 30), time(10, 10), time(10, 50), time(11, 30), time(12, 10), time(12, 45)],
            10,
            time(15, 25),
        ),
        (
            Timeframe.MIN65,
            [time(9, 30), time(10, 35), time(11, 40), time(12, 45)],
            6,
            time(14, 55),
        ),
    ],
    ids=["39m", "65m"],
)
def test_synthesized_39m_and_65m_half_day_last_buckets_and_adjacent_full_days(
    tmp_path: Path,
    timeframe: Timeframe,
    expected_half_day_times: list[time],
    expected_full_day_count: int,
    expected_full_last: time,
) -> None:
    nov25_5m = _session_bars(_NOV25_FULL, 5, time(16, 0), 100.0)
    nov27_clean_5m = _session_bars(_NOV27_EARLY, 5, time(13, 0), 200.0)
    nov27_post_5m = [
        _bar(_et(_NOV27_EARLY, 13, 0), 900.0, volume=50_000),
        _bar(_et(_NOV27_EARLY, 13, 15), 950.0, volume=60_000),
        _bar(_et(_NOV27_EARLY, 13, 50), 990.0, volume=70_000),
    ]
    nov30_5m = _session_bars(_NOV30_FULL, 5, time(16, 0), 300.0)
    provider = _MemoryProvider({Timeframe.MIN5: [*nov25_5m, *nov27_clean_5m, *nov27_post_5m, *nov30_5m]})
    registry = startup_registry()
    aggregator = Aggregator(provider, YAHOO.trading_hours)

    with Cache(str(tmp_path / "synth.db"), registry=registry) as cache:
        series = _fetch_series(
            aggregator,
            cache,
            _YAHOO_NS,
            "SPY",
            timeframe,
            _et(_NOV30_FULL, 17, 0).astimezone(UTC),
            history_start=_et(_NOV25_FULL, 0, 0).astimezone(UTC),
        )

    by_day: dict[date, list[Bar]] = {_NOV25_FULL: [], _NOV27_EARLY: [], _NOV30_FULL: []}
    for bar in series.bars:
        local_day = bar.timestamp.astimezone(_ET).date()
        if local_day in by_day:
            by_day[local_day].append(bar)

    nov27_bars = by_day[_NOV27_EARLY]
    assert [bar.timestamp.astimezone(_ET).time() for bar in nov27_bars] == expected_half_day_times

    expected_last_bucket = resample(nov27_clean_5m, timeframe, US_EQUITY)[-1]
    assert nov27_bars[-1] == expected_last_bucket
    assert nov27_bars[-1].high < 300.0

    for full_day in (_NOV25_FULL, _NOV30_FULL):
        assert len(by_day[full_day]) == expected_full_day_count
        assert by_day[full_day][-1].timestamp.astimezone(_ET).time() == expected_full_last

    with Cache(str(tmp_path / "synth.db"), registry=registry) as cache:
        refreshed_1255 = _bar(_et(_NOV27_EARLY, 12, 55), 250.0, volume=777)
        cache.refresh_provider_bar(
            _YAHOO_NS,
            "SPY",
            Timeframe.MIN5,
            refreshed_1255.timestamp,
            refreshed_1255,
            synthesized_timeframes=(timeframe,),
            hours=US_EQUITY,
        )
        rebuilt_nov27 = [
            bar
            for bar in cache.get_raw_bars(_YAHOO_NS, "SPY", timeframe, _ms(_et(_NOV27_EARLY, 0, 0)), _ms(_et(_NOV27_EARLY, 23, 59)))
        ]
        assert [bar.timestamp.astimezone(_ET).time() for bar in rebuilt_nov27] == expected_half_day_times
        assert rebuilt_nov27[-1].close == refreshed_1255.close
        assert rebuilt_nov27[-1].high < 300.0


@pytest.mark.live_polling
def test_warm_cache_main_window_half_day_afternoon_load_and_live_poll(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "warm.db"
    nov25_5m = _session_bars(_NOV25_FULL, 5, time(16, 0), 100.0)
    nov27_5m = _session_bars(_NOV27_EARLY, 5, time(13, 0), 120.0)
    all_5m = [*nov25_5m, *nov27_5m]
    all_39m = resample(all_5m, Timeframe.MIN39, US_EQUITY)
    all_65m = resample(all_5m, Timeframe.MIN65, US_EQUITY)
    daily_bars = [
        _bar(_et(_NOV25_FULL), 100.0, volume=10_000),
        _bar(_et(_NOV27_EARLY), 120.0, volume=8_000),
    ]
    start_ms = _ms(_et(date(2026, 9, 1)))
    daily_start_ms = _ms(history_policy.DAILY_HISTORY_START)

    with Cache(str(db_path), registry=provider_registry) as cache:
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.MIN5, all_5m)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN5, start_ms, _ms(_et(_NOV27_EARLY, 13, 0)))
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.MIN39, all_39m)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN39, start_ms, _ms(_et(_NOV27_EARLY, 13, 0)))
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.MIN65, all_65m)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN65, start_ms, _ms(_et(_NOV27_EARLY, 13, 0)))
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.DAILY, daily_bars)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.DAILY, daily_start_ms, _ms(_et(_NOV27_EARLY)))

    provider = _MemoryProvider({Timeframe.MIN5: all_5m, Timeframe.DAILY: daily_bars})
    window, warnings = _open_window(
        provider_registry,
        qtbot,
        db_path,
        monkeypatch,
        provider,
        _et(_NOV27_EARLY, 13, 5),
    )

    delivered, errors = _load_symbol(qtbot, window, "SPY", Timeframe.MIN5)
    assert errors == [] and warnings == []
    assert delivered[0].bars[-1].timestamp == _et(_NOV27_EARLY, 12, 55).astimezone(UTC)
    assert sorted(tf.value for _sym, tf, _s, _e in provider.calls) == ["5m", "daily"]

    with Cache(str(db_path), registry=provider_registry) as cache:
        min5_cov = cache.get_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN5)
        daily_cov = cache.get_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.DAILY)
        assert min5_cov is not None and min5_cov[1] == _ms(_et(_NOV27_EARLY, 13, 5))
        assert daily_cov is not None and daily_cov[1] == _ms(_et(date(2026, 11, 28)))

    provider.calls.clear()
    window._refresh_live_bars()
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=10_000)
    assert provider.calls == []

    for timeframe in (Timeframe.MIN5, Timeframe.DAILY):
        delivered, errors = _load_symbol(qtbot, window, "SPY", timeframe)
        assert errors == [] and len(delivered) == 1
    assert provider.calls == []

    monkeypatch.setattr(_FixedDateTime, "frozen", _et(_NOV27_EARLY, 14, 0))
    for timeframe in (Timeframe.MIN39, Timeframe.MIN65, Timeframe.MIN39, Timeframe.MIN65, Timeframe.DAILY, Timeframe.MIN5):
        delivered, errors = _load_symbol(qtbot, window, "SPY", timeframe)
        assert errors == [] and len(delivered) == 1
        if timeframe in (Timeframe.MIN39, Timeframe.MIN65):
            assert delivered[0].bars[-1].timestamp == _et(_NOV27_EARLY, 12, 45).astimezone(UTC)
    assert provider.calls == []

    with Cache(str(db_path), registry=provider_registry) as cache:
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN5, start_ms, _ms(_et(_NOV27_EARLY, 12, 55)))
    window._refresh_live_bars()
    assert not window._chart_load_tasks
    assert provider.calls == []

    monkeypatch.setattr(_FixedDateTime, "frozen", _et(_NOV27_EARLY, 13, 5))
    window._refresh_live_bars()
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=10_000)
    assert [tf for _sym, tf, _s, _e in provider.calls] == [Timeframe.MIN5]


def test_basis_validation_with_contaminated_half_day_cache_does_not_reset(
    tmp_path: Path,
) -> None:
    registry = startup_registry()
    nov25_15m = _session_bars(_NOV25_FULL, 15, time(16, 0), 100.0)
    nov27_clean_15m = _session_bars(_NOV27_EARLY, 15, time(13, 0), 110.0)
    nov27_post_15m = [
        _bar(_et(_NOV27_EARLY, 13, 0), 114.0),
        _bar(_et(_NOV27_EARLY, 13, 15), 114.5),
        _bar(_et(_NOV27_EARLY, 15, 30), 115.0),
    ]
    nov30_15m = _session_bars(_NOV30_FULL, 15, time(16, 0), 120.0)

    provider = _MemoryProvider({Timeframe.MIN15: [*nov25_15m, *nov27_clean_15m, *nov30_15m]})
    aggregator = Aggregator(provider, YAHOO.trading_hours)

    with Cache(str(tmp_path / "basis.db"), registry=registry) as cache:
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, [*nov25_15m, *nov27_clean_15m, *nov27_post_15m])
        cache.replace_bar_fetch_coverage(
            _ALPACA_NS,
            "SPY",
            Timeframe.MIN15,
            _ms(_et(_NOV25_FULL, 0, 0)),
            _ms(_et(_NOV27_EARLY, 16, 0)),
        )
        reset = _fetch_and_cache_bars(
            aggregator,
            cache,
            _ALPACA_NS,
            "SPY",
            Timeframe.MIN15,
            _et(_NOV25_FULL, 0, 0).astimezone(UTC),
            _et(_NOV30_FULL, 17, 0).astimezone(UTC),
        )
        assert reset is False
        assert cache.get_basis_changes(_ALPACA_NS, "SPY") == []
        cached = cache.get_raw_bars(
            _ALPACA_NS,
            "SPY",
            Timeframe.MIN15,
            _ms(_et(_NOV25_FULL, 0, 0)),
            _ms(_et(_NOV30_FULL, 23, 59)),
        )
        assert cached[0].timestamp == nov25_15m[0].timestamp
        assert cached[-1].timestamp == nov30_15m[-1].timestamp


def test_repair_deletes_rebuilds_cuts_coverage_and_keeps_unrelated_data(
    tmp_path: Path,
) -> None:
    registry = startup_registry()
    db_path = tmp_path / "repair.db"

    july3_5m = _session_bars(_JULY3_EARLY, 5, time(13, 0), 90.0)
    nov25_5m = _session_bars(_NOV25_FULL, 5, time(16, 0), 100.0)
    nov27_5m = _session_bars(_NOV27_EARLY, 5, time(13, 0), 110.0)
    nov30_5m = _session_bars(_NOV30_FULL, 5, time(16, 0), 120.0)
    dec24_5m = _session_bars(_DEC24_EARLY, 5, time(13, 0), 130.0)

    post_5m_july3 = [_bar(_et(_JULY3_EARLY, 13, 0), 900.0, 9_000)]
    post_5m_nov27 = [
        _bar(_et(_NOV27_EARLY, 13, 0), 910.0, 9_000),
        _bar(_et(_NOV27_EARLY, 13, 15), 920.0, 9_000),
        _bar(_et(_NOV27_EARLY, 13, 50), 930.0, 9_000),
    ]
    post_5m_dec24 = [_bar(_et(_DEC24_EARLY, 13, 0), 940.0, 9_000)]

    contaminated_5m = [
        *july3_5m, *post_5m_july3,
        *nov25_5m,
        *nov27_5m, *post_5m_nov27,
        *nov30_5m,
        *dec24_5m, *post_5m_dec24,
    ]
    contaminated_39m = resample(contaminated_5m, Timeframe.MIN39, US_EQUITY)
    contaminated_65m = resample(contaminated_5m, Timeframe.MIN65, US_EQUITY)

    nov27_15m_clean = _session_bars(_NOV27_EARLY, 15, time(13, 0), 110.0)
    nov27_15m_post = [_bar(_et(_NOV27_EARLY, 13, 0), 115.0), _bar(_et(_NOV27_EARLY, 13, 15), 116.0)]
    daily_bars = [_bar(_et(day), 100.0) for day in (_JULY3_EARLY, _NOV25_FULL, _NOV27_EARLY, _NOV30_FULL, _DEC24_EARLY)]
    weekly_bars = [_bar(_et(date(2026, 11, 23)), 105.0)]
    full_cov = (_ms(_et(_JULY3_EARLY, 0, 0)), _ms(_et(_DEC24_EARLY, 16, 0)))

    with Cache(str(db_path), registry=registry) as cache:
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN1, [_bar(_et(_NOV27_EARLY, 12, 59), 110.0), _bar(_et(_NOV27_EARLY, 13, 0), 111.0)])
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN5, contaminated_5m)
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, [*nov27_15m_clean, *nov27_15m_post])
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN30, [_bar(_et(_NOV27_EARLY, 12, 30), 111.0), _bar(_et(_NOV27_EARLY, 13, 0), 112.0)])
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN39, contaminated_39m)
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN65, contaminated_65m)
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.DAILY, daily_bars)
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.WEEKLY, weekly_bars)
        for tf in (Timeframe.MIN1, Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.MIN39, Timeframe.MIN65, Timeframe.DAILY, Timeframe.WEEKLY):
            cache.replace_bar_fetch_coverage(_ALPACA_NS, "SPY", tf, *full_cov)

        cache.put_bar_correction(BarCorrection(_ALPACA_NS, "SPY", Timeframe.MIN15, _et(_NOV27_EARLY, 13, 15).astimezone(UTC), close=116.25))
        cache.put_bar_correction(BarCorrection(_ALPACA_NS, "SPY", Timeframe.MIN39, _et(_NOV27_EARLY, 12, 45).astimezone(UTC), high=999.0))
        cache.put_extension_record("avwap.anchors", "SPY", _ms(_et(_NOV27_EARLY, 13, 15)), {"label": "removed", "color": "#ff0000", "line_width": 1.0, "line_style": "solid", "show_anchor": True})

        qqq_39m = resample([*nov25_5m, *nov27_5m, *post_5m_nov27, *nov30_5m], Timeframe.MIN39, US_EQUITY)
        qqq_65m = resample([*nov25_5m, *nov27_5m, *post_5m_nov27, *nov30_5m], Timeframe.MIN65, US_EQUITY)
        cache.put_bars(_YAHOO_NS, "QQQ", Timeframe.MIN39, qqq_39m)
        cache.put_bars(_YAHOO_NS, "QQQ", Timeframe.MIN65, qqq_65m)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "QQQ", Timeframe.MIN39, _ms(_et(_NOV25_FULL, 0, 0)), _ms(_et(_NOV30_FULL, 16, 0)))
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "QQQ", Timeframe.MIN65, _ms(_et(_NOV27_EARLY, 0, 0)), _ms(_et(_NOV30_FULL, 16, 0)))

        cache.put_bars(_ALPACA_NS, "IWM", Timeframe.MIN5, [_bar(_et(_NOV27_EARLY, 8, 0), 200.0)])
        cache.put_bars(_ALPACA_NS, "IWM", Timeframe.MIN39, [_bar(_et(_NOV27_EARLY, 12, 45), 200.0), _bar(_et(_NOV27_EARLY, 13, 25), 201.0)])
        cache.replace_bar_fetch_coverage(_ALPACA_NS, "IWM", Timeframe.MIN39, _ms(_et(_NOV25_FULL, 0, 0)), _ms(_et(_NOV27_EARLY, 16, 0)))

        non_regular_bars = [_bar(_et(_NOV27_EARLY, 12, 45), 50.0), _bar(_et(_NOV27_EARLY, 13, 0), 51.0), _bar(_et(_NOV27_EARLY, 15, 30), 52.0)]
        for namespace, symbol in (
            (_YAHOO_NS, "GC=F"),
            (_YAHOO_NS, "BTC-USD"),
            (_YAHOO_NS, "VOD.L"),
            (_YAHOO_NS, "^GSPC"),
            (_YAHOO_NS, "UNKNOWN_999"),
            ("custom:unknown", "SPY"),
        ):
            cache.put_bars(namespace, symbol, Timeframe.MIN15, non_regular_bars)

    _prepare_pre_repair_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        corrections_before = conn.execute("SELECT * FROM bar_corrections ORDER BY cache_namespace, symbol, timeframe, timestamp").fetchall()
        extensions_before = conn.execute("SELECT * FROM extension_records ORDER BY record_id").fetchall()

    with Cache(str(db_path), registry=registry) as cache:
        expected_clean_5m = [*july3_5m, *nov25_5m, *nov27_5m, *nov30_5m, *dec24_5m]
        assert [b.timestamp for b in cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN1, 0, 2**62)] == [_et(_NOV27_EARLY, 12, 59).astimezone(UTC)]
        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN5, 0, 2**62) == expected_clean_5m
        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, 0, 2**62) == nov27_15m_clean
        assert [b.timestamp for b in cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN30, 0, 2**62)] == [_et(_NOV27_EARLY, 12, 30).astimezone(UTC)]

        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN39, 0, 2**62) == resample(expected_clean_5m, Timeframe.MIN39, US_EQUITY)
        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN65, 0, 2**62) == resample(expected_clean_5m, Timeframe.MIN65, US_EQUITY)

        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.DAILY, 0, 2**62) == daily_bars
        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.WEEKLY, 0, 2**62) == weekly_bars
        for tf in (Timeframe.MIN1, Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.MIN39, Timeframe.MIN65, Timeframe.DAILY, Timeframe.WEEKLY):
            assert cache.get_bar_fetch_coverage(_ALPACA_NS, "SPY", tf) == full_cov

        # Without 5m bars only the last bar is dropped; the morning is kept.
        last_bar_at = _ms(_et(_NOV27_EARLY, 12, 45))
        for tf, original in ((Timeframe.MIN39, qqq_39m), (Timeframe.MIN65, qqq_65m)):
            assert cache.get_raw_bars(_YAHOO_NS, "QQQ", tf, 0, 2**62) == [
                bar for bar in original
                if bar.timestamp.astimezone(_ET).date() != _NOV27_EARLY or _ms(bar.timestamp) < last_bar_at
            ]
        assert cache.get_bar_fetch_coverage(_YAHOO_NS, "QQQ", Timeframe.MIN39) == (
            _ms(_et(_NOV25_FULL, 0, 0)), last_bar_at,
        )
        assert cache.get_bar_fetch_coverage(_YAHOO_NS, "QQQ", Timeframe.MIN65) == (
            _ms(_et(_NOV27_EARLY, 0, 0)), last_bar_at,
        )

        rebuild_provider = _MemoryProvider({Timeframe.MIN5: [*nov25_5m, *nov27_5m, *nov30_5m]})
        rebuilt_qqq = _fetch_series(
            Aggregator(rebuild_provider, YAHOO.trading_hours),
            cache,
            _YAHOO_NS,
            "QQQ",
            Timeframe.MIN39,
            _et(_NOV30_FULL, 17, 0).astimezone(UTC),
            history_start=_et(_NOV25_FULL, 0, 0).astimezone(UTC),
        )
        assert _NOV27_EARLY in {b.timestamp.astimezone(_ET).date() for b in rebuilt_qqq.bars}

        assert cache.get_raw_bars(_ALPACA_NS, "IWM", Timeframe.MIN39, 0, 2**62) == []
        assert cache.get_bar_fetch_coverage(_ALPACA_NS, "IWM", Timeframe.MIN39) == (
            _ms(_et(_NOV25_FULL, 0, 0)), last_bar_at,
        )

        for namespace, symbol in (
            (_YAHOO_NS, "GC=F"),
            (_YAHOO_NS, "BTC-USD"),
            (_YAHOO_NS, "VOD.L"),
            (_YAHOO_NS, "^GSPC"),
            (_YAHOO_NS, "UNKNOWN_999"),
            ("custom:unknown", "SPY"),
        ):
            assert cache.get_raw_bars(namespace, symbol, Timeframe.MIN15, 0, 2**62) == non_regular_bars

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT * FROM bar_corrections ORDER BY cache_namespace, symbol, timeframe, timestamp").fetchall() == corrections_before
        assert conn.execute("SELECT * FROM extension_records ORDER BY record_id").fetchall() == extensions_before


def test_repair_keeps_morning_bars_when_the_5m_day_is_incomplete(tmp_path: Path) -> None:
    registry = startup_registry()
    db_path = tmp_path / "partial.db"
    day_5m = _session_bars(_NOV27_EARLY, 5, time(13, 0), 110.0)
    late = _bar(_et(_NOV27_EARLY, 13, 5), 900.0)
    saved = {tf: resample([*day_5m, late], tf, US_EQUITY) for tf in (Timeframe.MIN39, Timeframe.MIN65)}
    with Cache(str(db_path), registry=registry) as cache:
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN5, [*day_5m[-3:], late])
        for tf, bars in saved.items():
            cache.put_bars(_ALPACA_NS, "SPY", tf, bars)
    _prepare_pre_repair_db(db_path)
    with Cache(str(db_path), registry=registry) as cache:
        for tf in saved:
            assert cache.get_raw_bars(_ALPACA_NS, "SPY", tf, 0, 2**62) == resample(day_5m, tf, US_EQUITY)


def test_repair_runs_once_only(tmp_path: Path) -> None:
    registry = startup_registry()
    db_path = tmp_path / "once.db"
    late_bar = _bar(_et(_NOV27_EARLY, 13, 15), 115.0)

    with Cache(str(db_path), registry=registry) as cache:
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, [late_bar])
    _prepare_pre_repair_db(db_path)

    with Cache(str(db_path), registry=registry) as cache:
        assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, 0, 2**62) == []
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, [late_bar])

    with closing(sqlite3.connect(db_path)) as observer:
        version_before = observer.execute("PRAGMA data_version").fetchone()
        with Cache(str(db_path), registry=registry) as cache:
            assert observer.execute("PRAGMA data_version").fetchone() == version_before
            assert cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, 0, 2**62) == [late_bar]


def test_failed_early_close_repair_leaves_database_unchanged(tmp_path: Path) -> None:
    registry = startup_registry()
    db_path = tmp_path / "failed_repair.db"
    late_bar = _bar(_et(_NOV27_EARLY, 13, 15), 115.0)

    with Cache(str(db_path), registry=registry) as cache:
        cache.put_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, [_bar(_et(_NOV27_EARLY, 12, 45), 110.0), late_bar])
    _prepare_pre_repair_db(db_path)

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER fail_early_close_repair BEFORE INSERT ON application_settings "
            "WHEN NEW.setting_key = 'early_close_intraday_bars_repaired' "
            "BEGIN SELECT RAISE(ABORT, 'repair interrupted'); END"
        )
    before = _dump(db_path)

    with pytest.raises(sqlite3.IntegrityError, match="repair interrupted"):
        Cache(str(db_path), registry=registry)
    assert _dump(db_path) == before
    assert "temporary_daily_bars" not in before

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DROP TRIGGER fail_early_close_repair")
    with Cache(str(db_path), registry=registry) as cache:
        assert [b.timestamp for b in cache.get_raw_bars(_ALPACA_NS, "SPY", Timeframe.MIN15, 0, 2**62)] == [
            _et(_NOV27_EARLY, 12, 45).astimezone(UTC)
        ]


def test_repair_preserves_anchor_and_drawing_on_removed_candle_and_chart_renders(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "anchor_drawing.db"
    nov25_15m = _session_bars(_NOV25_FULL, 15, time(16, 0), 100.0)
    nov27_15m = _session_bars(_NOV27_EARLY, 15, time(13, 0), 110.0)
    removed_ts = _et(_NOV27_EARLY, 13, 15)
    removed_bar = _bar(removed_ts, 115.0)
    nov30_15m = _session_bars(_NOV30_FULL, 15, time(16, 0), 120.0)
    daily_bars = [_bar(_et(day), 100.0) for day in (_NOV25_FULL, _NOV27_EARLY, _NOV30_FULL)]
    start_ms = _ms(_et(date(2026, 9, 1)))
    end_ms = _ms(_et(_NOV30_FULL, 17, 0))

    with Cache(str(db_path), registry=provider_registry) as cache:
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.MIN15, [*nov25_15m, *nov27_15m, removed_bar, *nov30_15m])
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.MIN15, start_ms, end_ms)
        cache.put_bars(_YAHOO_NS, "SPY", Timeframe.DAILY, daily_bars)
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SPY", Timeframe.DAILY, _ms(history_policy.DAILY_HISTORY_START), _ms(_et(date(2026, 12, 1))))
        cache.put_extension_record(
            "avwap.anchors",
            "SPY",
            _ms(removed_ts),
            {
                "label": "Nov 27 13:15",
                "color": "#ff9900",
                "line_width": 1.5,
                "line_style": "solid",
                "show_anchor": True,
            },
        )
        cache.put_extension_record(
            "vertical_line.lines",
            "SPY",
            _ms(removed_ts),
            {
                "timeframe": Timeframe.MIN15.value,
                "color": "#8b5a2b",
                "line_width": 1.0,
                "line_style": "solid",
                "persist_across_timeframes": True,
                "persist_across_sessions": True,
                "updated_at_ms": _ms(removed_ts),
                "age_off_days": 60.0,
            },
        )
    _prepare_pre_repair_db(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        records_before = conn.execute(
            "SELECT record_id, store_key, symbol, sort_key, payload FROM extension_records ORDER BY record_id"
        ).fetchall()

    provider = _MemoryProvider({Timeframe.MIN15: [*nov25_15m, *nov27_15m, *nov30_15m], Timeframe.DAILY: daily_bars})
    window, warnings = _open_window(
        provider_registry,
        qtbot,
        db_path,
        monkeypatch,
        provider,
        _et(_NOV30_FULL, 17, 0),
    )
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute(
            "SELECT record_id, store_key, symbol, sort_key, payload FROM extension_records ORDER BY record_id"
        ).fetchall() == records_before

    window._single_pane._state.extensions = [
        ChartExtensionState("avwap", {"anchors": []}),
        ChartExtensionState("vertical_line", {"lines": []}),
    ]
    delivered, errors = _load_symbol(qtbot, window, "SPY", Timeframe.MIN15)

    assert errors == [] and warnings == []
    assert len(delivered) == 1
    assert removed_ts.astimezone(UTC) not in [bar.timestamp for bar in delivered[0].bars]
    plot_manager = window._single_pane._chart.plot_manager
    assert plot_manager._bar_timestamps_ns is not None
    assert len(plot_manager._bar_timestamps_ns) == len(delivered[0].bars)
    assert any(key.startswith("vertical_line_") for key in plot_manager._drawn)

    with closing(sqlite3.connect(db_path)) as conn:
        records_after = conn.execute(
            "SELECT record_id, store_key, symbol, sort_key, payload FROM extension_records "
            "WHERE store_key IN ('avwap.anchors', 'vertical_line.lines') ORDER BY record_id"
        ).fetchall()
    assert records_after == records_before
    assert json.loads(records_after[0][4])["label"] == "Nov 27 13:15"


def test_compare_bars_on_removed_half_day_timestamp_reports_no_matching_bar() -> None:
    registry = startup_registry()
    raw_alpaca = [
        _FakeAlpacaBar(_et(_NOV27_EARLY, 12, 45).astimezone(UTC), 110.0, 111.0, 109.0, 110.5, 500),
        _FakeAlpacaBar(_et(_NOV27_EARLY, 13, 0).astimezone(UTC), 110.5, 111.5, 110.0, 111.0, 200),
        _FakeAlpacaBar(_et(_NOV27_EARLY, 13, 15).astimezone(UTC), 111.0, 112.0, 110.5, 111.5, 100),
    ]
    alpaca_client = _FakeAlpacaClient({"SPY": raw_alpaca})

    def provider_factory(connection: ProviderConnection, _store: CredentialStore) -> DataProvider:
        if connection.provider_name == "alpaca":
            feed = MarketDataFeed(dict(connection.options)["feed"])
            return AlpacaProvider("key", "secret", feed, client=alpaca_client)
        return _MemoryProvider({Timeframe.MIN15: [_bar(_et(_NOV27_EARLY, 12, 45), 110.0)]})

    service = BarComparisonService(
        credential_store=_ConfiguredCredentialStore(),
        provider_connections=(
            yfinance_connection(),
            alpaca_paper_connection(MarketDataFeed.IEX),
        ),
        provider_availability={
            "yfinance": ProviderAvailability(True, None),
            "alpaca": ProviderAvailability(True, None),
        },
        provider_factory=provider_factory,
        preferred_connection_id=ALPACA_PAPER_CONNECTION_ID,
        registry=registry,
    )

    removed_result = service.compare(
        _ALPACA_NS,
        "SPY",
        Timeframe.MIN15,
        _bar(_et(_NOV27_EARLY, 13, 15), 111.0),
    )
    refreshed = next(row for row in removed_result.rows if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN)
    assert refreshed.bar is None
    assert refreshed.error == "No matching bar was returned."

    surviving_result = service.compare(
        _ALPACA_NS,
        "SPY",
        Timeframe.MIN15,
        _bar(_et(_NOV27_EARLY, 12, 45), 110.0),
    )
    surviving_refreshed = next(row for row in surviving_result.rows if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN)
    assert surviving_refreshed.bar is not None
    assert surviving_refreshed.bar.timestamp == _et(_NOV27_EARLY, 12, 45).astimezone(UTC)
