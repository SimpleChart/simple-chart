from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QDate
from pytestqt.qtbot import QtBot

from app.chart_events import CHART_EVENT_PREFIX
from data.history_policy import live_refresh_due as _live_refresh_due
from app.data_quality import DataQualityTab
from app.state import ChartExtensionState
from chart.plot_manager import _bar_timestamps_ms
from data.cache import Cache, TemporaryDailyBar
from data.calendar import bar_session_key
from data.models import BarCorrection, OHLCVSeries, Timeframe
from data.provider.registry import ProviderRegistry
from data.session import daily_bar_date, daily_date_start, intraday_session_dates
from data.trading_hours import US_EQUITY
from indicators.pivot_points import PivotPointsIndicator
from providers.alpaca import PROVIDER as ALPACA
from providers.yahoo import PROVIDER as YAHOO
from providers.yahoo import implementation as yahoo
from simplechart.api import get_extension, series_arrays
from test_bar_comparison import _Provider, _ProviderFactory, _row, _service
from test_basis_change import _FixedDateTime, _ms, _window
from test_day_based_indicators_integration import _capture_plots, _configure, _indicator_values
from test_symbol_trading_days import _independent_values
from test_temporary_daily import (
    _SessionSource, _bar, _fetch_daily, _five_minutes, _independent_daily, _load, _poll,
)
import tools.vertical_line  # noqa: F401


_DAY = timedelta(days=1)
_TOKYO = ZoneInfo("Asia/Tokyo")
_LONDON = ZoneInfo("Europe/London")
_WEDNESDAY = date(2026, 6, 10)


def _at(day: date, clock: time, zone: tzinfo) -> datetime:
    return datetime.combine(day, clock, zone).astimezone(UTC)


def _bar_dates(series: OHLCVSeries) -> list[date]:
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return [(epoch + timedelta(milliseconds=int(ms))).date() for ms in _bar_timestamps_ms(series)]


@pytest.mark.parametrize(("symbol", "zone"), [
    ("7203.T", _TOKYO),
    ("VOD.L", _LONDON),
    ("BHP.AX", ZoneInfo("Australia/Sydney")),
    ("RY.TO", ZoneInfo("America/Toronto")),
    ("BTC-USD", UTC),
    ("^TNX", ZoneInfo("America/New_York")),
])
def test_daily_and_weekly_dates_for_both_midnight_styles_and_dst(
    symbol: str, zone: tzinfo,
) -> None:
    hours = YAHOO.trading_hours(symbol)
    first = date(2026, 1, 1)
    days = [first + timedelta(days=offset) for offset in range(365)]
    for stamp_zone in (zone, UTC):
        stamps = [_at(day, time.min, stamp_zone) for day in days]
        bars = [_bar(stamp) for stamp in stamps]
        vector = daily_bar_date(np.array([_ms(stamp) for stamp in stamps]), hours)
        np.testing.assert_array_equal(vector, np.array(days, dtype="datetime64[D]"))
        np.testing.assert_array_equal(daily_bar_date(bars, hours), vector)
        for stamp, day in zip(stamps, days, strict=True):
            assert daily_bar_date(stamp, hours) == day
            assert bar_session_key(stamp, Timeframe.DAILY, hours) == day
            assert bar_session_key(stamp, Timeframe.WEEKLY, hours) == day - timedelta(days=day.weekday())
            assert daily_date_start(day, hours) <= stamp < daily_date_start(day + _DAY, hours)
        for frame in (Timeframe.DAILY, Timeframe.WEEKLY):
            assert _bar_dates(OHLCVSeries(symbol, frame, bars, hours)) == days


@pytest.mark.parametrize("day", [date(2026, 10, 23), date(2026, 10, 26)])
@pytest.mark.parametrize("provider_uses_utc", [False, True])
def test_london_temporary_daily_replacement_both_sides_of_dst(
    tmp_path: Path, provider_registry: ProviderRegistry, day: date, provider_uses_utc: bool,
) -> None:
    symbol = "VOD.L"
    hours = YAHOO.trading_hours(symbol)
    assert hours is not None
    prior = day - timedelta(days=3 if day.weekday() == 0 else 1)
    prior_provider = _bar(_at(prior, time.min, UTC))
    slot_rows = _five_minutes(_at(day, time(8), _LONDON), _at(day, time(16, 30), _LONDON))
    local_stamp = _at(day, time.min, _LONDON)
    now = _at(day, time(16, 45), _LONDON)
    source = _SessionSource([prior_provider], slot_rows)
    with Cache(str(tmp_path / "london.db"), registry=provider_registry) as cache:
        rows = _fetch_daily(cache, source, symbol, now)
        assert rows[0] == prior_provider
        assert len(rows) == 2 and isinstance(rows[1], TemporaryDailyBar)
        assert rows[1].timestamp == local_stamp
        source.daily.append(_independent_daily(
            _at(day, time.min, UTC) if provider_uses_utc else local_stamp, slot_rows,
        ))
        assert _fetch_daily(cache, source, symbol, now) == source.daily
        assert cache.deferred_temporary_daily_dates("yfinance", symbol, _ms(now), hours) == set()


def test_fx_weekend_rolls_forward_and_smoothing_keeps_daily_history() -> None:
    symbol = "EURUSD=X"
    hours = YAHOO.trading_hours(symbol)
    friday = date(2026, 7, 10)
    monday = friday + timedelta(days=3)
    dates = [friday - timedelta(days=step) for step in range(4, -1, -1)] + [monday]
    daily = [_bar(_at(day, time.min, _LONDON), p) for day, p in zip(dates, (10, 9, 12, 11, 13, 14), strict=True)]
    stamps = [_at(day, time(22), _LONDON) for day in (friday, monday - _DAY, monday)]
    bars = [_bar(stamp, 14) for stamp in stamps]
    series = OHLCVSeries(symbol, Timeframe.MIN30, bars, hours)
    assigned = intraday_session_dates(series_arrays(series).timestamps_ms, hours, daily)
    np.testing.assert_array_equal(assigned, np.array([friday, monday, monday], dtype="datetime64[D]"))
    sma = get_extension("sma")
    params = sma.default_params() | {"days": 3, "_daily_bars": daily}
    raw = sma.compute(series, params | {"smooth_intraday": False})["sma_3"]
    np.testing.assert_allclose(raw, [(13 + 12 + 15) / 3, (12 + 14 + 15) / 3, (12 + 14 + 15) / 3])
    assert np.isfinite(sma.compute(series, params | {"smooth_intraday": True})["sma_3"]).all()


def test_class_shares_have_equity_hours_and_polling() -> None:
    for symbol, spec in (("BRK-B", YAHOO), ("BRK.B", ALPACA)):
        assert spec.trading_hours(symbol) is US_EQUITY
        assert not _live_refresh_due(spec.trading_hours(symbol), datetime(2026, 6, 10, 13, tzinfo=UTC))


def test_vix_early_session_and_us_index_polling(
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    chicago = ZoneInfo("America/Chicago")
    day = _WEDNESDAY
    early = _at(day, time(2), chicago)
    close = _at(day, time(15, 15), chicago)
    rows = _five_minutes(early, close)
    prior = _bar(_at(day - _DAY, time.min, chicago))
    hours = YAHOO.trading_hours("^VIX")
    source = _SessionSource([prior], rows)
    with Cache(str(tmp_path / "index.db"), registry=provider_registry) as cache:
        actual = _fetch_daily(cache, source, "^VIX", close + timedelta(minutes=15))
        assert len(actual) == 2 and isinstance(actual[-1], TemporaryDailyBar)
        assert actual[-1].timestamp == _at(day, time.min, chicago)
        assert actual[-1].open == rows[0].open and actual[-1].close == rows[-1].close
    assert _live_refresh_due(hours, early)
    gspc = YAHOO.trading_hours("^GSPC")
    assert gspc is not None and (gspc.open, gspc.close) == (US_EQUITY.open, US_EQUITY.close)
    assert _live_refresh_due(gspc, early)
    assert YAHOO.trading_hours("^TNX") is None


def test_compare_bars_matches_tokyo_midnight_styles_and_skips_alpaca() -> None:
    stamp = _at(_WEDNESDAY, time.min, _TOKYO)
    official = _bar(_at(_WEDNESDAY, time.min, UTC))
    provider = _Provider([official])
    factory = _ProviderFactory({"yfinance": provider})
    result = _service(factory).compare("yfinance", "7203.T", Timeframe.DAILY, _bar(stamp))
    assert len(result.rows) == 2
    assert _row(result, "yfinance", refreshed=True).bar == official
    assert provider.calls == [("7203.T", Timeframe.DAILY, stamp, stamp + _DAY)]


class _TokyoSource(_SessionSource):
    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        return yahoo.YFinanceProvider().fetch_past_earnings(symbol)

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        return yahoo.YFinanceProvider().fetch_dividend_dates(symbol)


@pytest.mark.live_polling
def test_tokyo_mainwindow_daily_weekly_intraday_and_persisted_instants(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    symbol = "7203.T"
    day = _WEDNESDAY
    monday = day - 2 * _DAY
    date_closes = [(day - i * _DAY, close) for i, close in ((8, 10), (7, 9), (6, 12), (5, 11), (2, 13), (1, 12))]
    history = [
        _bar(_at(d, time.min, UTC if d == day - _DAY else _TOKYO), close - 1)
        for d, close in date_closes
    ]
    rows = _five_minutes(_at(day, time(9), _TOKYO), _at(day, time(15, 30), _TOKYO))
    temp_stamp = _at(day, time.min, _TOKYO)
    prior_week = monday - 7 * _DAY
    source = _TokyoSource(history.copy(), rows)
    source.weekly = [_bar(_at(d, time.min, _TOKYO)) for d in (prior_week, monday)]
    window = _window(qtbot, tmp_path / "tokyo.db", monkeypatch, source)
    window._live_refresh_timer.stop()
    now = _at(day, time(16), _TOKYO)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)

    event_stamp = _at(monday, time(8), _TOKYO)

    class Ticker:
        def __init__(self, _symbol: str) -> None:
            pass

        def get_earnings_dates(self, *, limit: int) -> pd.DataFrame:
            return pd.DataFrame({"Reported EPS": [2.0]}, index=pd.DatetimeIndex([event_stamp]))

        def get_dividends(self, *, period: str) -> pd.Series:
            return pd.Series([1.0], index=pd.DatetimeIndex([event_stamp]))

    monkeypatch.setattr(getattr(yahoo, "yf"), "Ticker", Ticker)
    window._cache.set_chart_event_visibility(True, True)
    values = _capture_plots(window, monkeypatch)
    daily = _load(qtbot, window, symbol, Timeframe.DAILY)
    _configure(window, 3)
    pivot = PivotPointsIndicator()
    window._single_pane._state.extensions.append(ChartExtensionState(pivot.name(), pivot.default_params()))
    window._single_pane._reload_extensions(draw_bars=False)

    assert daily[:-1] == history
    assert isinstance(daily[-1], TemporaryDailyBar) and daily[-1].timestamp == temp_stamp
    full_closes = [close for _, close in date_closes] + [rows[-1].close]
    expected_daily = _independent_values(full_closes, 3)
    np.testing.assert_allclose(_indicator_values(values, 3)[:, -1], expected_daily)
    marker_key = f"{CHART_EVENT_PREFIX}{monday.isoformat()}"
    qtbot.waitUntil(lambda: marker_key in window._single_pane._chart.plot_manager.active_marker_keys())
    assert window._earnings.history == ((monday,), (monday,))

    runtime = window._single_pane._extension_runtime
    series = window._single_pane._current_series
    assert series is not None
    anchor_index = len(history) - 2
    anchor_bar = daily[anchor_index]
    event = runtime.chart_event(series, float(anchor_index))
    assert event.timestamp_ms == _ms(anchor_bar.timestamp)
    action = get_extension("avwap").apply_action(series, {"anchors": []}, "add_anchor", event)
    assert action is not None and action.payload["label"] == monday.isoformat()
    window._single_pane._extension_store.apply(action)
    assert runtime.start_drawing("vertical_line", series, event).done
    runtime.render_all(series)
    drawing = runtime.config_request("vertical_line_-1")
    assert drawing is not None
    runtime.apply_config("vertical_line_-1", drawing.params | {"persist_across_sessions": True})
    correction = BarCorrection("yfinance", symbol, Timeframe.DAILY, anchor_bar.timestamp, volume=123)
    window._cache.put_bar_correction(correction)

    def saved_rows() -> list[tuple[object, ...]]:
        return [tuple(row) for row in window._cache._conn.execute(
            """SELECT * FROM extension_records WHERE symbol = ?
               AND store_key IN ('avwap.anchors', 'vertical_line.lines') ORDER BY record_id""",
            (symbol,),
        )]

    saved = saved_rows()
    assert {row[1] for row in saved} == {"avwap.anchors", "vertical_line.lines"}
    official = _independent_daily(_at(day, time.min, UTC), rows)
    source.daily.append(official)
    _poll(qtbot, window)
    current = window._single_pane._current_series
    assert current is not None and current.bars[-1] == official and len(current.bars) == len(daily)
    rendered = {item.state.name: item.render for item in runtime.render_all(current)}
    assert rendered["vertical_line"].vertical_lines[0].x_index == anchor_index
    assert np.flatnonzero(np.isfinite(rendered["avwap"].series[0].values))[0] == anchor_index
    assert current.bars[anchor_index].timestamp == anchor_bar.timestamp

    quality = DataQualityTab(
        window._cache, initial_cache_namespace="yfinance", initial_symbol=symbol,
        initial_timeframe=Timeframe.DAILY,
    )
    qtbot.addWidget(quality)
    quality._date.setDate(QDate(monday.year, monday.month, monday.day))
    quality._load_date()
    assert quality._bars.rowCount() == 1
    date_cell = quality._bars.item(0, 0)
    assert date_cell is not None and date_cell.text() == monday.isoformat()

    values.clear()
    weekly = _load(qtbot, window, symbol, Timeframe.WEEKLY)
    assert weekly == source.weekly
    np.testing.assert_allclose(_indicator_values(values, 3)[:, -1], expected_daily)
    current = window._single_pane._current_series
    assert current is not None and _bar_dates(current) == [prior_week, monday]

    values.clear()
    intraday = _load(qtbot, window, symbol, Timeframe.MIN30)
    assert intraday
    expected = [_independent_values(full_closes[:-1] + [bar.close], 3) for bar in intraday]
    np.testing.assert_allclose(_indicator_values(values, 3), np.array(expected).T)
    current = window._single_pane._current_series
    assert current is not None
    pivots = next(item.render for item in runtime.render_all(current) if item.state.name == pivot.name())
    level = next(segment for segment in pivots.segments if segment.key.endswith(f"_{day.isoformat()}_p"))
    assert level.x_start == 0
    prior = history[-1]
    assert level.y_value == pytest.approx((prior.high + prior.low + prior.close) / 3)
    assert saved_rows() == saved
    inspection = window._cache.get_bar_inspection("yfinance", symbol, Timeframe.DAILY, anchor_bar.timestamp)
    assert inspection is not None and inspection.correction == correction
