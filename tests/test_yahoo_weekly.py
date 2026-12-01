from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
import yfinance as yf
from yfinance.data import YfData

from app import controller
from data.aggregator import Aggregator
from data.cache import Cache
from data.models import Bar, BarCorrection, Timeframe
from data.provider.registry import ProviderRegistry
from data.session import daily_bar_date
from providers.yahoo import PROVIDER as YAHOO
from providers.yahoo.implementation import YFinanceProvider
from test_yahoo_history_integration import _Response


_ET = ZoneInfo("America/New_York")
_TOKYO = ZoneInfo("Asia/Tokyo")
_LONDON = ZoneInfo("Europe/London")
_DAY = timedelta(days=1)


def _at(day: date, clock: time, zone: tzinfo) -> datetime:
    return datetime.combine(day, clock, zone).astimezone(UTC)


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


class _DailyChartTransport:
    def __init__(self) -> None:
        self.rows: list[Bar] = []
        self.timezone: str = "America/New_York"
        self.instrument_type: str = "EQUITY"
        self.regular_market_time: datetime | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def request(self, url: str, params: dict[str, Any]) -> _Response:
        recorded = dict(params)
        self.calls.append((url, recorded))
        period1 = recorded.get("period1")
        period2 = recorded.get("period2")
        selected = [
            bar for bar in self.rows
            if (period1 is None or int(bar.timestamp.timestamp()) >= int(period1))
            and (period2 is None or int(bar.timestamp.timestamp()) < int(period2))
        ]
        meta: dict[str, Any] = {
            "instrumentType": self.instrument_type,
            "exchangeTimezoneName": self.timezone,
            "currency": "USD",
            "validRanges": ["1d", "5d", "1y", "max"],
        }
        if self.regular_market_time is not None:
            meta["regularMarketTime"] = int(self.regular_market_time.timestamp())
        return _Response({"chart": {"error": None, "result": [{
            "meta": meta,
            "timestamp": [int(bar.timestamp.timestamp()) for bar in selected],
            "indicators": {
                "quote": [{
                    "open": [bar.open for bar in selected],
                    "high": [bar.high for bar in selected],
                    "low": [bar.low for bar in selected],
                    "close": [bar.close for bar in selected],
                    "volume": [bar.volume for bar in selected],
                }],
                "adjclose": [{"adjclose": [bar.close for bar in selected]}],
            },
        }]}})


@pytest.fixture
def weekly_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[_DailyChartTransport]:
    transport = _DailyChartTransport()
    debug = dict(yf.config.debug.data)
    network = dict(yf.config.network.data)

    class _ZoneCache:
        def lookup(self, symbol: str) -> str:
            return transport.timezone

        def store(self, symbol: str, timezone: str | None) -> None:
            pass

    def get(
        data: YfData,
        url: str,
        params: dict[str, Any] | None = None,
        timeout: float = 30,
    ) -> _Response:
        return transport.request(url, params or {})

    monkeypatch.setattr(YfData, "get", get)
    monkeypatch.setattr(YfData, "cache_get", get)
    monkeypatch.setattr("yfinance.cache.get_tz_cache", _ZoneCache)
    try:
        yield transport
    finally:
        yf.config.debug.data.clear()
        yf.config.debug.data.update(debug)
        yf.config.network.data.clear()
        yf.config.network.data.update(network)


def _daily_row(
    stamp: datetime,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: int,
) -> Bar:
    return Bar(stamp, open_, high, low, close, volume)


def test_us_stock_weekly_bars_from_daily_midweek_start_and_forming_week(
    weekly_transport: _DailyChartTransport,
) -> None:
    week1 = date(2026, 6, 8)
    week2 = date(2026, 6, 15)
    prior_friday = _daily_row(_at(date(2026, 6, 5), time(9, 30), _ET), 90, 91, 89, 90, 500)
    w1_rows = [
        _daily_row(_at(week1 + i * _DAY, time(9, 30), _ET), 100 + i, 105 + i, 98 - i, 101 + i, 1000 + i * 100)
        for i in range(5)
    ]
    w2_rows = [
        _daily_row(_at(week2 + i * _DAY, time(9, 30), _ET), 120 + i, 126 + i, 118 - i, 122 + i, 2000 + i * 100)
        for i in range(3)
    ]
    weekly_transport.rows = [prior_friday, *w1_rows, *w2_rows]

    bars = YFinanceProvider().fetch_bars(
        "SPY",
        Timeframe.WEEKLY,
        _at(week1 + 2 * _DAY, time(12), _ET),
        _at(week2 + 2 * _DAY, time(16), _ET),
    )

    assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
    assert bars == [
        Bar(_at(week1, time.min, _ET), 100.0, 109.0, 94.0, 105.0, 6000),
        Bar(_at(week2, time.min, _ET), 120.0, 128.0, 116.0, 124.0, 6300),
    ]
    assert len({bar.timestamp for bar in bars}) == len(bars)


def test_tokyo_stock_holiday_monday_stamped_at_local_monday_midnight(
    weekly_transport: _DailyChartTransport,
) -> None:
    weekly_transport.timezone = "Asia/Tokyo"
    holiday_monday = date(2026, 5, 4)
    next_monday = date(2026, 5, 11)
    weekly_transport.rows = [
        _daily_row(_at(date(2026, 5, 7), time(9), _TOKYO), 2500.0, 2560.0, 2490.0, 2540.0, 4000),
        _daily_row(_at(date(2026, 5, 8), time(9), _TOKYO), 2545.0, 2590.0, 2530.0, 2580.0, 5500),
        _daily_row(_at(next_monday, time(9), _TOKYO), 2600.0, 2620.0, 2595.0, 2610.0, 3000),
    ]

    bars = YFinanceProvider().fetch_bars(
        "7203.T",
        Timeframe.WEEKLY,
        _at(date(2026, 5, 7), time(12), _TOKYO),
        _at(next_monday, time(16), _TOKYO),
    )

    assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
    assert bars == [
        Bar(_at(holiday_monday, time.min, _TOKYO), 2500.0, 2590.0, 2490.0, 2580.0, 9500),
        Bar(_at(next_monday, time.min, _TOKYO), 2600.0, 2620.0, 2595.0, 2610.0, 3000),
    ]
    hours = YAHOO.trading_hours("7203.T")
    assert [daily_bar_date(bar.timestamp, hours) for bar in bars] == [holiday_monday, next_monday]


def test_futures_sunday_evening_row_belongs_to_new_week(
    weekly_transport: _DailyChartTransport,
) -> None:
    weekly_transport.instrument_type = "FUTURE"
    week1 = date(2026, 10, 19)
    sunday = date(2026, 10, 25)
    week2 = date(2026, 10, 26)
    weekly_transport.regular_market_time = _at(sunday, time(19), _ET)
    weekly_transport.rows = [
        _daily_row(_at(week1, time(10), _ET), 2700.0, 2730.0, 2690.0, 2720.0, 1000),
        _daily_row(_at(date(2026, 10, 23), time(10), _ET), 2725.0, 2750.0, 2710.0, 2740.0, 1500),
        _daily_row(_at(sunday, time(18), _ET), 2745.0, 2765.0, 2740.0, 2760.0, 400),
    ]

    bars = YFinanceProvider().fetch_bars(
        "GC=F",
        Timeframe.WEEKLY,
        _at(date(2026, 10, 21), time(12), _ET),
        _at(sunday, time(20), _ET),
    )

    assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
    assert bars == [
        Bar(_at(week1, time.min, _ET), 2700.0, 2750.0, 2690.0, 2740.0, 2500),
        Bar(_at(week2, time.min, _ET), 2745.0, 2765.0, 2740.0, 2760.0, 400),
    ]


def test_crypto_seven_day_week_monday_to_sunday(
    weekly_transport: _DailyChartTransport,
) -> None:
    weekly_transport.timezone = "UTC"
    weekly_transport.instrument_type = "CRYPTOCURRENCY"
    week1 = date(2026, 6, 8)
    week2 = date(2026, 6, 15)
    weekly_transport.rows = [
        _daily_row(
            _at(week1 + i * _DAY, time.min, UTC),
            60_000.0 + i * 100,
            60_500.0 + i * 100,
            59_800.0 - i * 50,
            60_100.0 + i * 100,
            100 + i,
        )
        for i in range(7)
    ] + [
        _daily_row(_at(week2, time.min, UTC), 61_000.0, 61_400.0, 60_900.0, 61_200.0, 500),
        _daily_row(_at(week2 + _DAY, time.min, UTC), 61_200.0, 61_800.0, 61_100.0, 61_700.0, 600),
    ]

    bars = YFinanceProvider().fetch_bars(
        "BTC-USD",
        Timeframe.WEEKLY,
        _at(week1 + 3 * _DAY, time(12), UTC),
        _at(week2 + 2 * _DAY, time.min, UTC),
    )

    assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
    assert bars == [
        Bar(_at(week1, time.min, UTC), 60_000.0, 61_100.0, 59_500.0, 60_700.0, 721),
        Bar(_at(week2, time.min, UTC), 61_000.0, 61_800.0, 60_900.0, 61_700.0, 1100),
    ]


@pytest.mark.parametrize(("symbol", "tz_name", "zone", "first_monday", "second_monday"), [
    pytest.param("SPY", "America/New_York", _ET, date(2026, 3, 2), date(2026, 3, 9), id="us-spring"),
    pytest.param("SPY", "America/New_York", _ET, date(2026, 10, 26), date(2026, 11, 2), id="us-autumn"),
    pytest.param("VOD.L", "Europe/London", _LONDON, date(2026, 3, 23), date(2026, 3, 30), id="london-spring"),
    pytest.param("VOD.L", "Europe/London", _LONDON, date(2026, 10, 19), date(2026, 10, 26), id="london-autumn"),
])
def test_weekly_stamps_follow_local_monday_midnight_across_clock_changes(
    weekly_transport: _DailyChartTransport,
    symbol: str,
    tz_name: str,
    zone: tzinfo,
    first_monday: date,
    second_monday: date,
) -> None:
    weekly_transport.timezone = tz_name
    weekly_transport.rows = [
        _daily_row(_at(first_monday, time(10), zone), 100.0, 102.0, 99.0, 101.0, 1000),
        _daily_row(_at(first_monday + 4 * _DAY, time(10), zone), 101.0, 104.0, 100.0, 103.0, 1200),
        _daily_row(_at(second_monday, time(10), zone), 104.0, 106.0, 103.0, 105.0, 1300),
        _daily_row(_at(second_monday + 4 * _DAY, time(10), zone), 105.0, 108.0, 104.0, 107.0, 1400),
    ]

    bars = YFinanceProvider().fetch_bars(
        symbol,
        Timeframe.WEEKLY,
        _at(first_monday, time.min, zone),
        _at(second_monday + 5 * _DAY, time.min, zone),
    )

    expected_first = _at(first_monday, time.min, zone)
    expected_second = _at(second_monday, time.min, zone)
    assert expected_first.utcoffset() == UTC.utcoffset(expected_first)
    assert (expected_second - expected_first) != timedelta(days=7)
    assert [bar.timestamp for bar in bars] == [expected_first, expected_second]
    hours = YAHOO.trading_hours(symbol)
    assert [daily_bar_date(bar.timestamp, hours) for bar in bars] == [first_monday, second_monday]


def test_unknown_hours_uses_eastern_monday_midnight(
    weekly_transport: _DailyChartTransport,
) -> None:
    monday = date(2026, 6, 8)
    assert YAHOO.trading_hours("^TNX") is None
    weekly_transport.rows = [
        _daily_row(_at(monday, time(10), _ET), 4.1, 4.2, 4.0, 4.15, 100),
        _daily_row(_at(monday + 2 * _DAY, time(10), _ET), 4.15, 4.3, 4.1, 4.25, 200),
    ]

    bars = YFinanceProvider().fetch_bars(
        "^TNX",
        Timeframe.WEEKLY,
        _at(monday + _DAY, time(12), _ET),
        _at(monday + 3 * _DAY, time(12), _ET),
    )

    assert bars == [Bar(_at(monday, time.min, _ET), 4.1, 4.3, 4.0, 4.25, 300)]


def test_cached_friday_grid_weekly_history_replaced_once_preserving_other_data(
    weekly_transport: _DailyChartTransport,
    tmp_path: Path,
    provider_registry: ProviderRegistry,
) -> None:
    symbol = "SPY"
    mondays = [date(2026, 10, 5) + timedelta(weeks=i) for i in range(4)]
    daily_rows = [
        _daily_row(
            _at(monday + offset * _DAY, time(9, 30), _ET),
            500.0 + week_idx * 10 + offset,
            505.0 + week_idx * 10 + offset,
            498.0 + week_idx * 10 + offset,
            502.0 + week_idx * 10 + offset,
            1000 + week_idx * 100 + offset,
        )
        for week_idx, monday in enumerate(mondays)
        for offset in (0, 2, 4)
    ]
    weekly_transport.rows = daily_rows

    fridays = [monday - 3 * _DAY for monday in mondays]
    stale_weekly = [
        Bar(_at(day, time.min, _ET), 490.0, 495.0, 485.0, 492.0, 999)
        for day in (*fridays, mondays[-1])
    ]
    daily_bar = Bar(_at(mondays[0], time.min, _ET), 500.0, 505.0, 498.0, 502.0, 1000)
    intraday_bar = Bar(_at(mondays[0], time(9, 30), _ET), 500.0, 501.0, 499.0, 500.5, 250)
    other_symbol_weekly = Bar(_at(fridays[0], time.min, _ET), 400.0, 405.0, 395.0, 402.0, 888)
    other_namespace_weekly = Bar(_at(fridays[0], time.min, _ET), 500.0, 505.0, 495.0, 502.0, 777)

    now = _at(date(2026, 10, 30), time(17), _ET)
    next_poll = _at(date(2026, 10, 31), time(12), _ET)
    aggregator = Aggregator(YFinanceProvider(), YAHOO.trading_hours)

    with Cache(str(tmp_path / "weekly.db"), registry=provider_registry) as cache:
        cache.put_bars("yfinance", symbol, Timeframe.WEEKLY, stale_weekly)
        cache.extend_bar_fetch_coverage(
            "yfinance", symbol, Timeframe.WEEKLY,
            _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(_at(mondays[-1], time.min, _ET)),
        )
        cache.put_bars("yfinance", symbol, Timeframe.DAILY, [daily_bar])
        cache.extend_bar_fetch_coverage(
            "yfinance", symbol, Timeframe.DAILY,
            _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(daily_bar.timestamp),
        )
        cache.put_bars("yfinance", symbol, Timeframe.MIN5, [intraday_bar])
        cache.extend_bar_fetch_coverage(
            "yfinance", symbol, Timeframe.MIN5,
            _ms(intraday_bar.timestamp), _ms(intraday_bar.timestamp),
        )
        cache.put_bars("yfinance", "QQQ", Timeframe.WEEKLY, [other_symbol_weekly])
        cache.put_bars("alpaca:iex", symbol, Timeframe.WEEKLY, [other_namespace_weekly])

        anchor = cache.put_extension_record(
            "avwap.anchors", symbol, _ms(daily_bar.timestamp),
            {"anchor_ts_ms": _ms(daily_bar.timestamp), "label": mondays[0].isoformat()},
        )
        daily_correction = BarCorrection("yfinance", symbol, Timeframe.DAILY, daily_bar.timestamp, volume=1234)
        weekly_correction = BarCorrection("yfinance", symbol, Timeframe.WEEKLY, stale_weekly[0].timestamp, close=493.0)
        cache.put_bar_correction(daily_correction)
        cache.put_bar_correction(weekly_correction)

        first = controller._fetch_series(aggregator, cache, "yfinance", symbol, Timeframe.WEEKLY, now)

        assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
        first_period1 = int(weekly_transport.calls[0][1]["period1"])
        assert first_period1 == int(datetime(2015, 12, 28, tzinfo=UTC).timestamp())
        assert [bar.timestamp for bar in first.bars] == [_at(monday, time.min, _ET) for monday in mondays]
        assert [daily_bar_date(bar.timestamp, YAHOO.trading_hours(symbol)) for bar in first.bars] == mondays
        assert len({bar.timestamp for bar in first.bars}) == len(mondays)
        assert cache.bar_timestamps("yfinance", symbol, Timeframe.WEEKLY) == [
            _ms(bar.timestamp) for bar in first.bars
        ]

        assert cache.get_raw_bars("yfinance", symbol, Timeframe.DAILY, 0, _ms(now)) == [daily_bar]
        assert cache.get_raw_bars("yfinance", symbol, Timeframe.MIN5, 0, _ms(now)) == [intraday_bar]
        assert cache.get_bar_fetch_coverage("yfinance", symbol, Timeframe.DAILY) == (
            _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(daily_bar.timestamp),
        )
        assert cache.get_bar_fetch_coverage("yfinance", symbol, Timeframe.MIN5) == (
            _ms(intraday_bar.timestamp), _ms(intraday_bar.timestamp),
        )
        assert cache.get_raw_bars("yfinance", "QQQ", Timeframe.WEEKLY, 0, _ms(now)) == [other_symbol_weekly]
        assert cache.get_raw_bars("alpaca:iex", symbol, Timeframe.WEEKLY, 0, _ms(now)) == [other_namespace_weekly]

        assert cache.get_extension_records("avwap.anchors", symbol) == [anchor]
        inspection = cache.get_bar_inspection("yfinance", symbol, Timeframe.DAILY, daily_bar.timestamp)
        assert inspection is not None and inspection.correction == daily_correction
        weekly_correction_rows = cache._conn.execute(
            "SELECT timestamp, close FROM bar_corrections WHERE cache_namespace = 'yfinance' "
            "AND symbol = ? AND timeframe = 'weekly'",
            (symbol,),
        ).fetchall()
        assert [(row["timestamp"], row["close"]) for row in weekly_correction_rows] == [
            (_ms(stale_weekly[0].timestamp), 493.0),
        ]

        weekly_transport.calls.clear()
        second = controller._fetch_series(aggregator, cache, "yfinance", symbol, Timeframe.WEEKLY, next_poll)
        assert second.bars == first.bars
        assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
        second_period1 = int(weekly_transport.calls[0][1]["period1"])
        assert second_period1 == int(datetime(2026, 10, 5, tzinfo=UTC).timestamp())


def test_cached_monday_grid_kept_and_basis_validation_passes_on_matching_built_weeks(
    weekly_transport: _DailyChartTransport,
    tmp_path: Path,
    provider_registry: ProviderRegistry,
) -> None:
    symbol = "SPY"
    mondays = [date(2026, 9, 14) + timedelta(weeks=i) for i in range(7)]
    daily_rows = [
        _daily_row(
            _at(monday + offset * _DAY, time(9, 30), _ET),
            500.0 + week_idx * 5 + offset,
            504.0 + week_idx * 5 + offset,
            499.0 + week_idx * 5 + offset,
            501.0 + week_idx * 5 + offset,
            1000,
        )
        for week_idx, monday in enumerate(mondays)
        for offset in (0, 2, 4)
    ]
    weekly_transport.rows = [row for row in daily_rows if row.timestamp >= _at(mondays[1], time.min, _ET)]

    cached_yahoo_mondays = [
        Bar(
            _at(monday, time.min, _ET),
            500.0 + week_idx * 5,
            508.0 + week_idx * 5,
            499.0 + week_idx * 5,
            505.0 + week_idx * 5,
            3000,
        )
        for week_idx, monday in enumerate(mondays[:6])
    ]
    aggregator = Aggregator(YFinanceProvider(), YAHOO.trading_hours)
    now = _at(date(2026, 10, 30), time(17), _ET)

    with Cache(str(tmp_path / "monday.db"), registry=provider_registry) as cache:
        cache.put_bars("yfinance", symbol, Timeframe.WEEKLY, cached_yahoo_mondays)
        cache.extend_bar_fetch_coverage(
            "yfinance", symbol, Timeframe.WEEKLY,
            _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(_at(mondays[5], time.min, _ET)),
        )

        loaded = controller._fetch_series(aggregator, cache, "yfinance", symbol, Timeframe.WEEKLY, now)

        assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
        period1 = int(weekly_transport.calls[0][1]["period1"])
        assert period1 == int(datetime(2026, 9, 21, tzinfo=UTC).timestamp())
        assert cache.get_basis_changes("yfinance", symbol) == []
        assert loaded.bars[0] == cached_yahoo_mondays[0]
        assert [bar.timestamp for bar in loaded.bars] == [_at(monday, time.min, _ET) for monday in mondays]
        assert loaded.bars[-1] == Bar(_at(mondays[6], time.min, _ET), 530.0, 538.0, 529.0, 535.0, 3000)


def test_cached_tokyo_monday_grid_is_not_rewound(
    weekly_transport: _DailyChartTransport,
    tmp_path: Path,
    provider_registry: ProviderRegistry,
) -> None:
    symbol = "7203.T"
    weekly_transport.timezone = "Asia/Tokyo"
    mondays = [date(2026, 6, 1), date(2026, 6, 8)]
    cached = [
        Bar(_at(mondays[0], time.min, _TOKYO), 2500.0, 2550.0, 2480.0, 2530.0, 5000),
        Bar(_at(mondays[1], time.min, _TOKYO), 2540.0, 2580.0, 2520.0, 2570.0, 4000),
    ]
    weekly_transport.rows = [
        _daily_row(_at(mondays[1], time(9), _TOKYO), 2540.0, 2580.0, 2520.0, 2570.0, 4000),
    ]
    aggregator = Aggregator(YFinanceProvider(), YAHOO.trading_hours)
    now = _at(date(2026, 6, 10), time(16), _TOKYO)

    with Cache(str(tmp_path / "tokyo-monday.db"), registry=provider_registry) as cache:
        cache.put_bars("yfinance", symbol, Timeframe.WEEKLY, cached)
        cache.extend_bar_fetch_coverage(
            "yfinance", symbol, Timeframe.WEEKLY,
            _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(_at(mondays[1], time.min, _ET)),
        )

        loaded = controller._fetch_series(aggregator, cache, "yfinance", symbol, Timeframe.WEEKLY, now)

        assert loaded.bars == cached
        assert [params["interval"] for _, params in weekly_transport.calls] == ["1d"]
        period1 = int(weekly_transport.calls[0][1]["period1"])
        assert period1 == int(_at(mondays[0], time.min, _TOKYO).timestamp())


class _WeeklySource:
    """Weekly bars stamped at local Monday midnight, the current week at a moving price."""

    def __init__(self, zone: tzinfo, mondays: list[date]) -> None:
        self.zone = zone
        self.mondays = mondays
        self.price = 100.0

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.DAILY, Timeframe.WEEKLY]

    def fetch_bars(
        self, _symbol: str, _timeframe: Timeframe, start: datetime, _end: datetime,
    ) -> list[Bar]:
        bars = []
        for monday in self.mondays:
            price = self.price if monday == self.mondays[-1] else 90.0
            if _at(monday + 7 * _DAY, time.min, self.zone) > start:
                bars.append(Bar(_at(monday, time.min, self.zone), price, price, price, price, 1))
        return bars

    def earliest_history_start(self, *_args: Any) -> None:
        return None

    def latest_history_end(self, _timeframe: Timeframe, endpoint: datetime) -> datetime:
        return endpoint

    def history_page_span(self, _timeframe: Timeframe) -> None:
        return None


@pytest.mark.parametrize("symbol", [
    "SPY", "^GSPC", "GC=F", "BTC-USD", "VOD.L", "SAP.DE", "7203.T", "CBA.AX", "EURUSD=X",
])
@pytest.mark.parametrize("old_boundary", [False, True])
def test_current_week_keeps_refreshing_in_every_time_zone(
    tmp_path: Path, provider_registry: ProviderRegistry, symbol: str, old_boundary: bool,
) -> None:
    hours = YAHOO.trading_hours(symbol)
    assert hours is not None
    monday = date(2026, 11, 30)
    source = _WeeklySource(hours.timezone, [monday - 7 * _DAY * i for i in range(8, -1, -1)])
    aggregator = Aggregator(source, YAHOO.trading_hours)  # type: ignore[arg-type]
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        for step, price in enumerate((100.0, 105.0, 110.0)):
            source.price = price
            now = datetime(2026, 12, 1 + step, 8, tzinfo=UTC)
            bars = controller._fetch_series(
                aggregator, cache, "yfinance", symbol, Timeframe.WEEKLY, now,
            ).bars
            assert daily_bar_date(bars[-1].timestamp, hours) == monday
            assert bars[-1].close == price
            if old_boundary and step == 0:
                # Coverage saved before the fix ended at Monday midnight Eastern.
                cache.replace_bar_fetch_coverage(
                    "yfinance", symbol, Timeframe.WEEKLY,
                    _ms(datetime(2016, 1, 1, tzinfo=UTC)), _ms(_at(monday, time.min, _ET)),
                )


def test_new_futures_week_shows_on_sunday_evening(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    monday = date(2026, 12, 7)
    source = _WeeklySource(_ET, [monday - 14 * _DAY, monday - 7 * _DAY, monday])
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        bars = controller._fetch_series(
            Aggregator(source, YAHOO.trading_hours), cache,  # type: ignore[arg-type]
            "yfinance", "GC=F", Timeframe.WEEKLY, _at(monday - _DAY, time(19), _ET),
        ).bars
    assert daily_bar_date(bars[-1].timestamp, YAHOO.trading_hours("GC=F")) == monday
    assert [bar.close for bar in bars] == [90.0, 90.0, 100.0]
