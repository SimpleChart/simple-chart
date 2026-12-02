from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path

import numpy as np
import pytest

from app import extension_runtime
from data.history_policy import recent_history_start as _recent_history_start
from app.extension_runtime import ChartExtensionRuntime
from app.extension_store import ChartExtensionStore
from app.state import ChartExtensionState, State
from data.cache import Cache
from data.provider.registry import ProviderRegistry
from data.session import MARKET_TIMEZONE as ET, session_dates, wall_times
from providers.yahoo import PROVIDER as YAHOO
from indicators.ema import EMAIndicator
from indicators.five_day_marker import FiveDayMarkerIndicator
from indicators.pivot_points import PivotPointsIndicator
from indicators.rsi import RSIIndicator
from indicators.sma import SMAIndicator
from simplechart.api import (
    Bar,
    OHLCVSeries,
    Timeframe,
    bars_for_n_days,
    intraday_session_dates,
    series_arrays,
)
from simplechart.extensions import _period


def _bar(stamp: datetime, close: float) -> Bar:
    return Bar(stamp.astimezone(UTC), close, close + 3, close - 3, close, 100)


def _daily(days: list[date]) -> list[Bar]:
    return [
        _bar(datetime.combine(day, time.min, UTC), [19, 12, 16, 9, 17, 13, 14][i % 7])
        for i, day in enumerate(days)
    ]


def _at(day: date, hour: int, minute: int = 0, zone: tzinfo = ET) -> datetime:
    return datetime.combine(day, time(hour, minute), zone).astimezone(UTC)


def _date_array(days: list[date]) -> np.ndarray:
    return np.array(days, dtype="datetime64[D]")


def _independent_values(prices: list[float], period: int) -> tuple[float, float, float]:
    sma = sum(prices[-period:]) / period
    ema = sum(prices[:period]) / period
    for price in prices[period:]:
        ema = ((period - 1) * ema + 2 * price) / (period + 1)

    changes = [b - a for a, b in zip(prices, prices[1:])]
    gains = [max(change, 0) for change in changes]
    losses = [max(-change, 0) for change in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:], strict=True):
        avg_gain = ((period - 1) * avg_gain + gain) / period
        avg_loss = ((period - 1) * avg_loss + loss) / period
    rsi = 100 - 100 / (1 + avg_gain / avg_loss) if avg_loss else 100.0
    return sma, ema, rsi


def _expected(
    daily: list[Bar], bars: list[Bar], assigned: list[date],
) -> np.ndarray:
    return np.array([
        _independent_values(
            [row.close for row in daily if row.timestamp.date() < day] + [bar.close], 3,
        )
        for bar, day in zip(bars, assigned, strict=True)
    ]).T


def _values(series: OHLCVSeries, daily: list[Bar], *, smooth: bool = False) -> np.ndarray:
    return np.array([
        indicator.compute(series, indicator.default_params() | {
            "days": 3, "_daily_bars": daily, "smooth_intraday": smooth,
        })[f"{indicator.name()}_3"]
        for indicator in (SMAIndicator(), EMAIndicator(), RSIIndicator())
    ])


def _assigned(series: OHLCVSeries, daily: list[Bar]) -> np.ndarray:
    return intraday_session_dates(series_arrays(series).timestamps_ms, series.hours, daily)


@pytest.mark.parametrize(("sunday", "utc_hour"), [
    (date(2026, 3, 8), 22), (date(2026, 11, 1), 23),
])
@pytest.mark.parametrize("frame", [
    Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.MIN39, Timeframe.MIN65,
])
def test_futures_dst_boundary_and_full_week(
    sunday: date, utc_hour: int, frame: Timeframe,
) -> None:
    minutes = frame.minutes
    assert minutes is not None
    monday = sunday + timedelta(days=1)
    week = [monday + timedelta(days=i) for i in range(5)]
    prior = [sunday - timedelta(days=i) for i in (6, 5, 4, 3, 2)]
    daily = _daily(prior + week)
    sunday_start = _at(sunday, utc_hour, zone=UTC)
    just_before = _bar(sunday_start - timedelta(milliseconds=1), 11)
    assert just_before.timestamp.astimezone(ET).time() == time(17, 59, 59, 999000)
    bars = [
        _bar(stamp, 20 + i * 3 + j)
        for i, day in enumerate(week)
        for j, stamp in enumerate((
            _at(day - timedelta(days=1), 18),
            _at(day, 9, 30),
            _at(day, 17) - timedelta(minutes=minutes),
        ))
    ]
    assert bars[0].timestamp == sunday_start
    forming = week[-1] + timedelta(days=3)
    bars.append(_bar(_at(forming - timedelta(days=1), 18), 23))
    series = OHLCVSeries("  gc=f  ", frame, bars, hours=YAHOO.trading_hours("  gc=f  "))
    assigned = [day for day in week for _ in range(3)] + [forming]
    dates = _date_array(assigned)
    np.testing.assert_array_equal(_assigned(series, daily), dates)
    hours = series.hours
    assert hours is not None
    local_times = wall_times(hours, np.array(
        [int(bar.timestamp.timestamp() * 1000) for bar in (just_before, bars[0])],
    ))
    np.testing.assert_array_equal(session_dates(hours, local_times), _date_array([sunday, monday]))
    assert [hours.session_date(bar.timestamp) for bar in (just_before, bars[0])] == [sunday, monday]
    np.testing.assert_array_equal(_values(series, daily), _expected(daily, bars, assigned))


@pytest.mark.parametrize(("symbol", "closure", "target"), [
    ("GC=F", date(2026, 11, 26), date(2026, 11, 27)),
    ("CL=F", date(2026, 4, 3), date(2026, 4, 6)),
    ("BTC=F", date(2026, 3, 7), date(2026, 3, 9)),
    ("BTC=F", date(2026, 10, 31), date(2026, 11, 2)),
])
def test_futures_roll_closures_and_blend_through_early_end(
    symbol: str, closure: date, target: date,
) -> None:
    prior = [closure - timedelta(days=i) for i in (8, 7, 6, 5, 1)]
    daily = _daily(prior + [target, target + timedelta(days=1)])
    start = _at(closure - timedelta(days=1), 18)
    end = _at(target, 13)
    bars = [_bar(start, 22), _bar(start + timedelta(hours=5), 18)]
    if closure.weekday() == 5:
        # Daytime weekend bars qualify as a closure even when actively traded.
        bars += [_bar(_at(closure, 11), 24), _bar(_at(closure + timedelta(days=1), 11), 23)]
    bars += [_bar(_at(target - timedelta(days=1), 18), 25), _bar(end - timedelta(minutes=15), 21)]
    series = OHLCVSeries(symbol, Timeframe.MIN15, bars, hours=YAHOO.trading_hours(symbol))
    assigned = [target] * len(bars)
    np.testing.assert_array_equal(_assigned(series, daily), _date_array(assigned))
    live = _expected(daily, bars, assigned)
    np.testing.assert_array_equal(_values(series, daily), live)
    anchor = np.array(_independent_values([bar.close for bar in daily[:len(prior)]], 3))
    fractions = np.array([
        (bar.timestamp + timedelta(minutes=15) - start) / (end - start) for bar in bars
    ])
    expected_smoothed = anchor[:2, None] + fractions * (live[:2] - anchor[:2, None])
    np.testing.assert_allclose(_values(series, daily, smooth=True)[:2], expected_smoothed, rtol=1e-13)
    np.testing.assert_array_equal(_values(series, daily, smooth=True)[:2, -1], _values(series, daily)[:2, -1])

    # A slice ending before the assigned date cannot observe its early close.
    partial = OHLCVSeries(symbol, Timeframe.MIN15, bars[:2], hours=series.hours)
    scheduled_end = _at(target, 17)
    fraction = timedelta(minutes=15) / (scheduled_end - start)
    np.testing.assert_allclose(
        _values(partial, daily, smooth=True)[:2, 0],
        anchor[:2] + fraction * (live[:2, 0] - anchor[:2]),
        rtol=1e-13,
    )

    pivot = PivotPointsIndicator()
    render = pivot.render(series, pivot.default_params() | {"_daily_bars": daily, "periods": 2})
    level = next(segment for segment in render.segments if segment.key.endswith("_p"))
    assert (level.x_start, level.x_end, level.y_value) == (0, len(bars), daily[len(prior) - 1].close)


def test_weekend_futures_bars_keep_their_day_when_mondays_row_arrives() -> None:
    friday, monday = date(2026, 11, 20), date(2026, 11, 23)
    prior = [friday - timedelta(days=i) for i in (4, 3, 2, 1, 0)]
    saturday = friday + timedelta(days=1)
    bars = [_bar(_at(saturday, 11), 20), _bar(_at(saturday + timedelta(days=1), 11), 24)]
    series = OHLCVSeries("BTC=F", Timeframe.MIN15, bars, hours=YAHOO.trading_hours("BTC=F"))
    before, after = _daily(prior), _daily(prior + [monday])
    np.testing.assert_array_equal(_assigned(series, before), _date_array([monday] * 2))
    np.testing.assert_array_equal(_assigned(series, []), _date_array([monday] * 2))
    np.testing.assert_array_equal(
        _values(series, before, smooth=True), _values(series, after, smooth=True),
    )


@pytest.mark.parametrize(("symbol", "missing", "zone"), [
    ("ES=F", date(2026, 11, 24), ET),
    ("BTC-USD", date(2026, 11, 28), UTC),
])
def test_observed_missing_session_blocks_later_values(
    symbol: str, missing: date, zone: tzinfo,
) -> None:
    prior = [missing - timedelta(days=i) for i in (7, 6, 5, 4, 1)]
    next_day = missing + timedelta(days=1)
    forming = missing + timedelta(days=2)
    daily = _daily(prior + [next_day])
    bars = [_bar(_at(day, 9, 30, zone), 20) for day in (missing, next_day, forming)]
    series = OHLCVSeries(symbol, Timeframe.MIN15, bars, hours=YAHOO.trading_hours(symbol))
    np.testing.assert_array_equal(_assigned(series, daily), _date_array([next_day, next_day, forming]))
    actual = _values(series, daily)
    np.testing.assert_array_equal(actual[:, :1], _expected(daily, bars[:1], [next_day]))
    assert np.isnan(actual[:, 1:]).all()

    restored = _daily(prior + [missing, next_day])
    expected = _expected(restored, bars, [missing, next_day, forming])
    np.testing.assert_array_equal(_values(series, restored), expected)


@pytest.mark.parametrize(("symbol", "day_offset", "nominal_bars"), [
    ("BRK-B", -1, 130), ("BF-B", -1, 130), ("BAC-PL", -1, 130),
    ("7203.T", 0, 130), ("EURUSD=X", 0, 480), ("BTC-USDT", -1, 130),
])
def test_symbol_families_use_declared_dates(
    symbol: str, day_offset: int, nominal_bars: int,
) -> None:
    day = date(2026, 5, 5)
    after_utc_midnight = _bar(_at(day, 1, zone=UTC), 1)
    daily = _daily([day])
    series = OHLCVSeries(symbol, Timeframe.MIN15, [after_utc_midnight], hours=YAHOO.trading_hours(symbol))
    np.testing.assert_array_equal(_assigned(series, daily), _date_array([day + timedelta(days=day_offset)]))
    assert bars_for_n_days(5, Timeframe.MIN15, series.hours) == nominal_bars


@pytest.mark.parametrize("quote", ["USD", "EUR", "GBP", "JPY", "CAD", "AUD"])
def test_crypto_quotes_use_utc_dates_and_full_days(quote: str) -> None:
    symbol = f"  eth-{quote.lower()}  "
    day = date(2026, 5, 5)
    after_utc_midnight = _bar(_at(day, 1, zone=UTC), 1)
    series = OHLCVSeries(symbol, Timeframe.MIN15, [after_utc_midnight], hours=YAHOO.trading_hours(symbol))
    np.testing.assert_array_equal(_assigned(series, []), _date_array([day]))
    assert bars_for_n_days(5, Timeframe.MIN15, series.hours) == 480
    assert bars_for_n_days(4, Timeframe.MIN39, series.hours) == 147
    assert bars_for_n_days(6, Timeframe.DAILY, series.hours) == 6
    assert bars_for_n_days(6, Timeframe.WEEKLY, series.hours) == 1


def test_future_bar_counts_round_down_once_for_full_window() -> None:
    hours = YAHOO.trading_hours("ES=F")
    assert bars_for_n_days(5, Timeframe.MIN39, hours) == 176
    assert bars_for_n_days(5, Timeframe.MIN65, hours) == 106
    assert bars_for_n_days(6, Timeframe.DAILY, hours) == 6
    assert bars_for_n_days(6, Timeframe.WEEKLY, hours) == 2


@pytest.mark.parametrize("frame", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_daily_and_weekly_values_are_independent_of_symbol_kind(frame: Timeframe) -> None:
    start = date(2026, 3, 2)
    daily = _daily([start + timedelta(days=i) for i in range(28)])
    chart = daily if frame == Timeframe.DAILY else daily[::7]
    baseline = _values(OHLCVSeries("SPY", frame, chart), daily, smooth=True)
    for symbol in ("ES=F", "BTC-USD"):
        np.testing.assert_array_equal(
            _values(OHLCVSeries(symbol, frame, chart, hours=YAHOO.trading_hours(symbol)), daily, smooth=True), baseline,
        )


@pytest.mark.parametrize(("symbol", "opening_hour", "zone", "period"), [
    ("NQ=F", 18, ET, 460), ("BTC-USD", 0, UTC, 480),
])
def test_runtime_renders_symbol_sessions_and_invalidates_only_used_daily_references(
    symbol: str, opening_hour: int, zone: tzinfo, period: int,
    tmp_path: Path, provider_registry: ProviderRegistry, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A Monday after the March DST change. Crypto also uses the two prior
    # weekend days. Include one forming row at the end to test the cutoff.
    monday = date(2026, 3, 9)
    days = [monday + timedelta(days=i) for i in range(-17, 2)]
    if zone == ET:
        days = [day for day in days if day.weekday() < 5]
    daily = _daily(days)
    length = 92 if zone == ET else 96
    step = timedelta(minutes=15)
    per_day = [
        [_bar(
            _at(day - timedelta(days=1 if zone == ET else 0), opening_hour, zone=zone) + i * step,
            20 + i / 8,
        ) for i in range(length)]
        for day in days[3:]
    ]
    # The latest date is still forming, so the legacy pivot window excludes it
    # when its reference row is absent. Its opening bar must use Monday's close.
    bars = [bar for group in per_day[:-1] for bar in group] + per_day[-1][:1]
    now = bars[-1].timestamp + timedelta(hours=4)

    class MarketClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "MarketClock":
            converted = now.astimezone(tz)
            return cls(
                converted.year, converted.month, converted.day,
                converted.hour, converted.minute, converted.second,
                converted.microsecond, converted.tzinfo,
            )

    monkeypatch.setattr(_period, "datetime", MarketClock)
    monkeypatch.setattr(extension_runtime, "datetime", MarketClock)
    series = OHLCVSeries(symbol, Timeframe.MIN15, bars, hours=YAHOO.trading_hours(symbol))
    assigned = [day for day in days[3:-1] for _ in range(length)] + days[-1:]
    expected = _expected(daily, bars, assigned)
    state = State(symbol=symbol, timeframe=Timeframe.MIN15, extensions=[
        ChartExtensionState(indicator.name(), indicator.default_params() | params)
        for indicator, params in (
            (SMAIndicator(), {"days": 3, "smooth_intraday": True}),
            (EMAIndicator(), {"days": 3, "smooth_intraday": False}),
            (RSIIndicator(), {"days": 3}),
            (PivotPointsIndicator(), {"periods": 1}),
            (FiveDayMarkerIndicator(), {}),
        )
    ])
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        cache.put_bars("yfinance", symbol, Timeframe.DAILY, daily[:-1], hours=series.hours)
        runtime = ChartExtensionRuntime(state, cache, ChartExtensionStore(state, cache, []), 600)
        rendered = {result.state.name: result.render for result in runtime.render_all(series, history_complete=False)}
        assert not runtime.daily_references_changed(series)
        cache.put_bars("yfinance", symbol, Timeframe.DAILY, daily[-1:], hours=series.hours)
        assert not runtime.daily_references_changed(series)
        cache.put_bars("yfinance", symbol, Timeframe.DAILY, [_bar(daily[-2].timestamp, 60)], hours=series.hours)
        assert runtime.daily_references_changed(series)

    np.testing.assert_array_equal(rendered["ema"].series[0].values, expected[1])
    np.testing.assert_array_equal(rendered["rsi"].series[0].values, expected[2])
    anchor = [sum([row.close for row in daily if row.timestamp.date() < day][-3:]) / 3 for day in assigned]
    fraction = np.array([(i % length + 1) / length for i in range(len(bars))])
    np.testing.assert_allclose(
        rendered["sma"].series[0].values,
        anchor + fraction * (expected[0] - anchor),
        rtol=1e-13,
    )
    pivot = next(segment for segment in rendered["pivot_points"].segments if segment.key.endswith("_p"))
    assert (pivot.x_start, pivot.x_end, pivot.y_value) == (
        len(bars) - 1 - length, len(bars) - 1, daily[-3].close,
    )
    assert rendered["five_day_marker"].vertical_lines[0].x_index == len(bars) - period
    assert bars_for_n_days(5, Timeframe.MIN15, series.hours) == period
    recent_start = _recent_history_start(
        Timeframe.MIN15, daily[0].timestamp, bars[-1].timestamp, hours=series.hours,
    )
    assert sum(bar.timestamp >= recent_start for bar in bars) >= period


def test_smoothing_stays_finite_when_a_past_day_has_bars_only_before_the_open() -> None:
    hours = YAHOO.trading_hours("7203.T")
    assert hours is not None
    days = [date(2026, 5, 11) + timedelta(days=i) for i in range(4)]
    bars = [_bar(_at(days[-1], 8, 45, hours.timezone), 20)]
    series = OHLCVSeries("7203.T", Timeframe.MIN15, bars, hours)
    with np.errstate(all="raise"):
        assert np.isfinite(_values(series, _daily(days), smooth=True)[:2]).all()
