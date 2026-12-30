import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import yfinance as yf
from yfinance.data import YfData

from data.models import Bar, Timeframe
from data.session import daily_bar_date, daily_date_start, intraday_session_dates
from data.trading_hours import US_EQUITY, TradingHours, default_trading_hours
from fixtures.providers.sixday import PROVIDER as SIXDAY
from fixtures.providers.sixday import SIX_DAY_HOURS, SIX_DAY_TIMEZONE
from fixtures.providers.sixday.implementation import SixDaySource
from providers.alpaca import PROVIDER as ALPACA
from providers.alpaca import MarketDataFeed
from providers.alpaca.implementation import AlpacaProvider
from providers.yahoo import PROVIDER as YAHOO
from providers.yahoo.implementation import YFinanceProvider
from test_yahoo_history_integration import _Response
from trading_hours_conformance import CompleteSession, TradingHoursFacts, check_trading_hours


_YAHOO_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trading_hours" / "yahoo"
_INTERVAL_TO_TF = {"1m": Timeframe.MIN1, "5m": Timeframe.MIN5, "15m": Timeframe.MIN15, "30m": Timeframe.MIN30}
_ET = ZoneInfo("America/New_York")
_MON_FRI = frozenset(range(5))
_ALL_DAYS = frozenset(range(7))
_FUTURES_CORE = (time(9, 30), time(16, 0))
_NON_US_STOCK_PROBES = ("GC=F", "BTC-USD", "EURUSD=X", "7203.T", "VOD.L", "^VIX")
_STRUCTURAL_SYMBOLS = (
    "SPY", "BRK-B", "BRK.B", "GC=F", "BTC-USD", "EURUSD=X",
    "7203.T", "VOD.L", "^VIX", "^TNX", "SIX1", "UNKNOWN_999",
)
_GUIDE_SECTION = "docs/skills/data-provider.md (Trading hours)"


def _t(iso: str) -> datetime:
    return datetime.fromisoformat(iso).replace(tzinfo=UTC)


def _d(*isos: str) -> tuple[date, ...]:
    return tuple(date.fromisoformat(s) for s in isos)


def _s(day: str, open_u: str, close_u: str, last_u: str | None = None, *, early: bool = False) -> CompleteSession:
    return CompleteSession(date.fromisoformat(day), _t(open_u), _t(close_u), early, _t(last_u) if last_u else None)


def _p(instant_u: str, session_day: str) -> tuple[datetime, date]:
    return (_t(instant_u), date.fromisoformat(session_day))


def _bar(ts: datetime, price: float = 100.0) -> Bar:
    return Bar(ts, price, price + 0.5, price - 0.5, price + 0.1, 100)


@dataclass(frozen=True, slots=True)
class ConformanceSample:
    provider: str
    name: str
    symbol: str
    facts: TradingHoursFacts
    fetch: Callable[[pytest.MonkeyPatch], tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]]


@contextmanager
def _yahoo_shim(
    monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any],
) -> Iterator[list[tuple[str, dict[str, Any]]]]:
    symbol = str(recording["symbol"])
    intraday_interval = str(recording["intraday_interval"])
    tz_name = str(recording["daily"]["chart"]["result"][0]["meta"]["exchangeTimezoneName"])
    requests: list[tuple[str, dict[str, Any]]] = []

    class _ZoneCache:
        def lookup(self, _symbol: str) -> str:
            return tz_name

        def store(self, _symbol: str, _timezone: str | None) -> None:
            pass

    def get(
        _data: YfData, url: str, params: dict[str, Any] | None = None, timeout: float = 30,
    ) -> _Response:
        del timeout
        recorded = dict(params or {})
        requests.append((url, recorded))
        assert unquote(urlsplit(url).path).endswith(f"/v8/finance/chart/{symbol}"), url
        assert recorded.get("includePrePost") is False
        interval = recorded.get("interval")
        if interval == "1d":
            return _Response(recording["daily"])
        if interval == intraday_interval:
            return _Response(recording["intraday"])
        raise AssertionError(f"unexpected Yahoo interval {interval!r} for {symbol}")

    debug, network = dict(yf.config.debug.data), dict(yf.config.network.data)
    monkeypatch.setattr(YfData, "get", get)
    monkeypatch.setattr(YfData, "cache_get", get)
    monkeypatch.setattr("yfinance.cache.get_tz_cache", _ZoneCache)
    try:
        yield requests
    finally:
        yf.config.debug.data.clear()
        yf.config.debug.data.update(debug)
        yf.config.network.data.clear()
        yf.config.network.data.update(network)


def _fetch_yahoo_recording(
    monkeypatch: pytest.MonkeyPatch, name: str,
) -> tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]:
    recording = json.loads((_YAHOO_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    symbol, intraday_interval = str(recording["symbol"]), str(recording["intraday_interval"])
    hours = YAHOO.trading_hours(symbol)
    assert hours is not None
    tf = _INTERVAL_TO_TF[intraday_interval]
    start, end = _t(str(recording["start"])), _t(str(recording["end"]))
    with _yahoo_shim(monkeypatch, recording) as requests:
        provider = YFinanceProvider()
        daily = provider.fetch_bars(symbol, Timeframe.DAILY, start, end)
        weekly = provider.fetch_bars(symbol, Timeframe.WEEKLY, start, end)
        intraday = provider.fetch_bars(symbol, tf, start, end)

    start_day = daily_bar_date(start, hours)
    weekly_start = daily_date_start(start_day - timedelta(days=start_day.weekday()), hours)
    expected_calls = [
        ("1d", int(start.timestamp()), int(end.timestamp())),
        ("1d", int(weekly_start.timestamp()), int(end.timestamp())),
        (intraday_interval, int(start.timestamp()), int(end.timestamp())),
    ]
    actual_calls = [(p["interval"], int(p["period1"]), int(p["period2"])) for _u, p in requests]
    assert actual_calls == expected_calls, f"{name}: {actual_calls} != {expected_calls}"
    return hours, daily, weekly, intraday, tf


def _yahoo_sample(name: str, symbol: str, facts: TradingHoursFacts) -> ConformanceSample:
    def fetch(
        mp: pytest.MonkeyPatch,
    ) -> tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]:
        return _fetch_yahoo_recording(mp, name)

    return ConformanceSample("yfinance", name, symbol, facts, fetch)


def _quarter_hours(start_h: int, start_m: int, end_h: int, end_m: int) -> list[time]:
    return [time(m // 60, m % 60) for m in range(start_h * 60 + start_m, end_h * 60 + end_m, 15)]


def _alpaca_bar(ts: datetime, price: float) -> Any:
    return SimpleNamespace(
        timestamp=ts, open=price, high=price + 0.5, low=price - 0.5, close=price + 0.1, volume=100.0, vwap=price,
    )


def _alpaca_session_15m(day: date, clocks: list[time], base: float) -> list[Any]:
    return [_alpaca_bar(datetime.combine(day, c, tzinfo=_ET).astimezone(UTC), base + i * 0.25) for i, c in enumerate(clocks)]


def _run_alpaca_sample(
    daily_days: list[date], weekly_days: list[date], raw_intraday: list[Any],
) -> tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]:
    hours = ALPACA.trading_hours("SPY")
    assert hours is not None
    bars_by_tf = {
        "1Day": [_alpaca_bar(datetime.combine(d, time.min, tzinfo=_ET).astimezone(UTC), 100.0 + i) for i, d in enumerate(daily_days)],
        "1Week": [_alpaca_bar(datetime.combine(d, time.min, tzinfo=_ET).astimezone(UTC), 100.0 + i) for i, d in enumerate(weekly_days)],
        "15Min": raw_intraday,
    }
    client = SimpleNamespace(
        get_stock_bars=lambda req: SimpleNamespace(data={str(req.symbol_or_symbols): list(bars_by_tf.get(str(req.timeframe), []))}),
        get_stock_snapshot=lambda _req: {},
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)
    start, end = _t("2026-11-23"), _t("2026-11-28")
    return (
        hours,
        provider.fetch_bars("SPY", Timeframe.DAILY, start, end),
        provider.fetch_bars("SPY", Timeframe.WEEKLY, start, end),
        provider.fetch_bars("SPY", Timeframe.MIN15, start, end),
        Timeframe.MIN15,
    )


def _fetch_alpaca_normal(_mp: pytest.MonkeyPatch) -> tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]:
    day = date(2026, 11, 25)
    raw = _alpaca_session_15m(day, [time(8, 0), time(9, 15), *_quarter_hours(9, 30, 16, 0), time(16, 0), time(17, 0)], 100.0)
    return _run_alpaca_sample([day], [date(2026, 11, 23)], raw)


def _fetch_sixday(_mp: pytest.MonkeyPatch) -> tuple[TradingHours, list[Bar], list[Bar], list[Bar], Timeframe]:
    hours = SIXDAY.trading_hours("SIX1")
    assert hours is not None
    source, start, end = SixDaySource(), _t("2026-11-15T18:00"), _t("2026-11-29")
    return (
        hours,
        source.fetch_bars("SIX1", Timeframe.DAILY, start, end),
        source.fetch_bars("SIX1", Timeframe.WEEKLY, start, end),
        source.fetch_bars("SIX1", Timeframe.MIN30, start, end),
        Timeframe.MIN30,
    )


# ------------------------------------------------------------------
# Single registry of conformance samples keyed by provider
# ------------------------------------------------------------------


SAMPLES_BY_PROVIDER: dict[str, tuple[ConformanceSample, ...]] = {
    "yfinance": (
        _yahoo_sample("spy_half_day", "SPY", TradingHoursFacts(
            _MON_FRI, True, True, None,
            (_s("2026-11-23", "2026-11-23T14:30", "2026-11-23T21:00", "2026-11-23T20:45"),
             _s("2026-11-27", "2026-11-27T14:30", "2026-11-27T18:00", "2026-11-27T17:45", early=True)),
            _d("2026-11-26"),
            (_p("2026-11-24T04:30", "2026-11-23"), _p("2026-11-24T05:30", "2026-11-24"), _p("2026-11-24T06:30", "2026-11-24"),
             _p("2026-07-01T03:30", "2026-06-30"), _p("2026-07-01T04:30", "2026-07-01")),
            _d("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27"),
        )),
        _yahoo_sample("tokyo_holiday_week", "7203.T", TradingHoursFacts(
            _MON_FRI, True, False, None,
            (_s("2026-11-24", "2026-11-24T00:00", "2026-11-24T06:30", "2026-11-24T06:15"),
             _s("2026-11-27", "2026-11-27T00:00", "2026-11-27T06:30")),
            _d("2026-11-23"),
            (_p("2026-11-23T14:30", "2026-11-23"), _p("2026-11-23T15:30", "2026-11-24"), _p("2026-11-23T16:30", "2026-11-24")),
            _d("2026-11-20", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"),
        )),
        _yahoo_sample("hong_kong_week", "0700.HK", TradingHoursFacts(
            _MON_FRI, True, False, None,
            (_s("2026-11-16", "2026-11-16T01:30", "2026-11-16T08:10", "2026-11-16T08:00"),
             _s("2026-11-20", "2026-11-20T01:30", "2026-11-20T08:10")),
            (),
            (_p("2026-11-16T15:30", "2026-11-16"), _p("2026-11-16T16:30", "2026-11-17"), _p("2026-11-16T17:30", "2026-11-17")),
            _d("2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"),
        )),
        _yahoo_sample("london_clock_change", "VOD.L", TradingHoursFacts(
            _MON_FRI, True, False, None,
            (_s("2026-10-23", "2026-10-23T07:00", "2026-10-23T15:30", "2026-10-23T15:15"),
             _s("2026-10-26", "2026-10-26T08:00", "2026-10-26T16:30", "2026-10-26T16:15")),
            _d("2026-10-24", "2026-10-25"),
            (_p("2026-10-22T22:30", "2026-10-22"), _p("2026-10-22T23:30", "2026-10-23"),
             _p("2026-10-25T23:30", "2026-10-25"), _p("2026-10-26T00:30", "2026-10-26"), _p("2026-10-26T01:30", "2026-10-26")),
            _d("2026-10-21", "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29"),
        )),
        _yahoo_sample("vix_week", "^VIX", TradingHoursFacts(
            _MON_FRI, False, False, None,
            (_s("2026-11-16", "2026-11-16T08:00", "2026-11-16T21:15", "2026-11-16T21:00"),
             _s("2026-11-23", "2026-11-23T08:00", "2026-11-23T21:15")),
            _d("2026-11-21", "2026-11-22"),
            (_p("2026-11-17T05:30", "2026-11-16"), _p("2026-11-17T06:30", "2026-11-17"), _p("2026-11-17T07:30", "2026-11-17")),
            _d("2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"),
        )),
        _yahoo_sample("gold_thanksgiving", "GC=F", TradingHoursFacts(
            _MON_FRI, False, False, _FUTURES_CORE,
            (_s("2026-11-24", "2026-11-23T23:00", "2026-11-24T22:00", "2026-11-24T21:45"),
             _s("2026-11-30", "2026-11-29T23:00", "2026-11-30T22:00")),
            _d("2026-11-21", "2026-11-22", "2026-11-26"),
            (_p("2026-11-23T22:30", "2026-11-23"), _p("2026-11-23T23:30", "2026-11-24"), _p("2026-11-25T23:30", "2026-11-26")),
            _d("2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30"),
            assigned_dates=(_p("2026-11-25T23:30", "2026-11-27"),),
        )),
        _yahoo_sample("bitcoin_futures_weekend", "BTC=F", TradingHoursFacts(
            _MON_FRI, False, False, _FUTURES_CORE,
            (_s("2026-11-19", "2026-11-18T23:00", "2026-11-19T22:00", "2026-11-19T22:45"),
             _s("2026-11-24", "2026-11-23T23:00", "2026-11-24T22:00")),
            _d("2026-11-21", "2026-11-22"),
            (_p("2026-11-18T22:30", "2026-11-18"), _p("2026-11-18T23:30", "2026-11-19"), _p("2026-11-21T17:00", "2026-11-21")),
            _d("2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"),
            assigned_dates=(_p("2026-11-21T17:00", "2026-11-23"),),
        )),
        _yahoo_sample("bitcoin_weekend", "BTC-USD", TradingHoursFacts(
            _ALL_DAYS, False, False, None,
            (_s("2026-11-21", "2026-11-21T00:00", "2026-11-22T00:00", "2026-11-21T23:45"),
             _s("2026-11-22", "2026-11-22T00:00", "2026-11-23T00:00")),
            (),
            (_p("2026-11-20T23:30", "2026-11-20"), _p("2026-11-21T00:30", "2026-11-21"), _p("2026-11-21T01:30", "2026-11-21"),
             _p("2026-07-01T23:30", "2026-07-01")),
            _d("2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24"),
        )),
        _yahoo_sample("euro_weekend", "EURUSD=X", TradingHoursFacts(
            _MON_FRI, False, False, None,
            (_s("2026-11-19", "2026-11-19T00:00", "2026-11-20T00:00", "2026-11-19T23:45"),
             _s("2026-11-23", "2026-11-23T00:00", "2026-11-24T00:00")),
            _d("2026-11-21", "2026-11-22"),
            (_p("2026-11-18T23:30", "2026-11-18"), _p("2026-11-19T00:30", "2026-11-19"), _p("2026-11-19T01:30", "2026-11-19"),
             _p("2026-07-01T23:30", "2026-07-02")),
            _d("2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"),
        )),
    ),
    "alpaca": (
        ConformanceSample("alpaca", "alpaca_normal_day", "SPY", TradingHoursFacts(
            _MON_FRI, True, True, None,
            (_s("2026-11-25", "2026-11-25T14:30", "2026-11-25T21:00", "2026-11-25T20:45"),),
            (),
            (_p("2026-11-25T04:30", "2026-11-24"), _p("2026-11-25T05:30", "2026-11-25"), _p("2026-11-25T06:30", "2026-11-25")),
            _d("2026-11-25"),
        ), _fetch_alpaca_normal),
    ),
    "sixday": (
        ConformanceSample("sixday", "sixday_window", "SIX1", TradingHoursFacts(
            frozenset(range(6)), False, False, (time(8, 0), time(16, 0)),
            (_s("2026-11-23", "2026-11-22T18:00", "2026-11-23T15:00", "2026-11-23T14:30"),
             _s("2026-11-28", "2026-11-27T18:00", "2026-11-28T15:00", "2026-11-28T14:30")),
            _d("2026-11-22"),
            (_p("2026-11-22T17:30", "2026-11-22"), _p("2026-11-22T18:30", "2026-11-23")),
            _d("2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21",
               "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28"),
        ), _fetch_sixday),
    ),
}

_ALL_SAMPLES = tuple(s for group in SAMPLES_BY_PROVIDER.values() for s in group)
SAMPLES_BY_PROVIDER["combined"] = SAMPLES_BY_PROVIDER["yfinance"]


def test_all_yahoo_recordings_are_registered() -> None:
    assert sorted(s.name for s in SAMPLES_BY_PROVIDER["yfinance"]) == sorted(p.stem for p in _YAHOO_FIXTURES.glob("*.json"))


@pytest.mark.parametrize("sample", _ALL_SAMPLES, ids=lambda s: f"{s.provider}-{s.name}")
def test_registered_samples_conform(monkeypatch: pytest.MonkeyPatch, sample: ConformanceSample) -> None:
    hours, daily, weekly, intraday, tf = sample.fetch(monkeypatch)
    assert check_trading_hours(hours, sample.facts, daily, weekly, intraday, tf) == []


def test_yahoo_30m_requests_15m_wire_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    recording = json.loads((_YAHOO_FIXTURES / "spy_half_day.json").read_text(encoding="utf-8"))
    start, end = _t("2026-11-23"), _t("2026-11-28")
    with _yahoo_shim(monkeypatch, recording) as requests:
        bars = YFinanceProvider().fetch_bars("SPY", Timeframe.MIN30, start, end)
    assert [(p["interval"], int(p["period1"]), int(p["period2"])) for _u, p in requests] == [
        ("15m", int(start.timestamp()), int(end.timestamp())),
    ]
    assert [bars[0].timestamp, bars[1].timestamp] == [_t("2026-11-23T14:30"), _t("2026-11-23T15:00")]


# ------------------------------------------------------------------
# Targeted mutations tied to each sample's facts (zero skips)
# ------------------------------------------------------------------


def _shift(clock: time, minutes: int) -> time:
    total = (clock.hour * 60 + clock.minute + minutes) % 1440
    return time(total // 60, total % 60)


def _targeted_mutations(hours: TradingHours, facts: TradingHoursFacts) -> list[tuple[str, TradingHours]]:
    muts: list[tuple[str, TradingHours]] = []
    offsets = {s.open_utc.astimezone(hours.timezone).utcoffset() for s in facts.complete_sessions}
    if len(offsets) > 1:
        muts.append(("tz_clock_change_winter_only", replace(hours, timezone=ZoneInfo("Atlantic/Reykjavik"))))
        muts.append(("tz_fixed_offset_summer_only", replace(hours, timezone=timezone(timedelta(hours=1)))))
    else:
        muts.append(("tz_fixed_offset", replace(hours, timezone=timezone(timedelta(hours=2)))))
    for dm in (-30, -15, 15, 30):
        muts.append((f"open_{dm:+d}m", replace(hours, open=_shift(hours.open, dm))))
        muts.append((f"close_{dm:+d}m", replace(hours, close=_shift(hours.close, dm))))
    muts.append(("close_+30m_gap_30m", replace(hours, close=_shift(hours.close, 30), closing_gap=timedelta(minutes=30))))
    muts.append(("closing_gap_6h", replace(hours, closing_gap=timedelta(hours=6))))
    if any(s.early for s in facts.complete_sessions):
        orig = hours.early_close
        muts.append(("no_early_close", replace(hours, early_close=lambda _d: None)))
        for dm in (-15, 15):
            def shifted(d: date, fn: Callable[[date], time | None] = orig, delta: int = dm) -> time | None:
                t = fn(d)
                return None if t is None else _shift(t, delta)

            muts.append((f"early_close_{dm:+d}m", replace(hours, early_close=shifted)))
    muts.append(("rollover_-1h", replace(hours, rollover=_shift(hours.rollover, -60))))
    muts.append(("rollover_+1h", replace(hours, rollover=_shift(hours.rollover, 60))))
    muts.append(("weekday_removed", replace(hours, weekdays=hours.weekdays - {min(hours.weekdays)})))
    if not {5, 6}.issubset(facts.weekdays):
        muts.append(("weekend_added", replace(hours, weekdays=hours.weekdays | {5, 6})))
    muts.append(("core_moved", replace(hours, core=(time(11, 0), time(12, 0)) if facts.core else _FUTURES_CORE)))
    if facts.core is not None:
        muts.append(("core_removed", replace(hours, core=None)))
    muts.append(("stock_session_flipped", replace(hours, stock_session=not hours.stock_session)))
    muts.append(("regular_session_only_flipped", replace(hours, regular_session_only=not hours.regular_session_only)))
    muts.append(("open_previous_day_flipped", replace(hours, open_previous_day=not hours.open_previous_day)))
    return muts


@pytest.mark.parametrize("sample", _ALL_SAMPLES, ids=lambda s: f"{s.provider}-{s.name}")
def test_targeted_mutations_caught(monkeypatch: pytest.MonkeyPatch, sample: ConformanceSample) -> None:
    hours, daily, weekly, intraday, tf = sample.fetch(monkeypatch)
    uncaught = [
        label for label, mutated in _targeted_mutations(hours, sample.facts)
        if not check_trading_hours(mutated, sample.facts, daily, weekly, intraday, tf)
    ]
    assert not uncaught, f"{sample.name}: uncaught mutations {uncaught}"


# ------------------------------------------------------------------
# Honest-data cases: no false rejects
# ------------------------------------------------------------------


def test_honest_data_produces_no_problems() -> None:
    mon, tue, wed, fri = _d("2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27")

    def dbar(day: date) -> Bar:
        return _bar(datetime.combine(day, time.min, tzinfo=_ET).astimezone(UTC))

    def s15(day: date, h0: int, m0: int, h1: int, m1: int) -> list[Bar]:
        return [_bar(datetime.combine(day, c, tzinfo=_ET).astimezone(UTC)) for c in _quarter_hours(h0, m0, h1, m1)]

    weekly = [dbar(mon)]
    mon_bars = s15(mon, 9, 30, 16, 0)
    base = TradingHoursFacts(
        _MON_FRI, True, True, None,
        (_s("2026-11-23", "2026-11-23T14:30", "2026-11-23T21:00", "2026-11-23T20:45"),),
        daily_dates=(mon, tue),
    )

    assert check_trading_hours(US_EQUITY, base, [dbar(mon), dbar(tue)], weekly, [*mon_bars, *s15(tue, 10, 15, 16, 0)], Timeframe.MIN15) == []
    assert check_trading_hours(US_EQUITY, base, [dbar(mon), dbar(tue)], weekly, [*mon_bars, *s15(tue, 9, 30, 15, 30)], Timeframe.MIN15) == []
    gapped = [b for b in mon_bars if not (_t("2026-11-23T16:00") <= b.timestamp < _t("2026-11-23T18:00"))]
    assert check_trading_hours(US_EQUITY, replace(base, daily_dates=(mon,)), [dbar(mon)], weekly, gapped, Timeframe.MIN15) == []
    assert check_trading_hours(
        US_EQUITY, replace(base, daily_dates=(mon, wed)), [dbar(mon), dbar(wed)], weekly,
        [*mon_bars, *s15(tue, 9, 30, 16, 0), *s15(wed, 9, 30, 16, 0)], Timeframe.MIN15,
    ) == []
    partial_fri = s15(fri, 9, 30, 11, 0)
    assert check_trading_hours(US_EQUITY, replace(base, daily_dates=(mon,)), [dbar(mon)], weekly, [*mon_bars, *partial_fri], Timeframe.MIN15) == []
    assert check_trading_hours(US_EQUITY, replace(base, daily_dates=(mon, fri)), [dbar(mon), dbar(fri)], weekly, [*mon_bars, *partial_fri], Timeframe.MIN15) == []
    assert check_trading_hours(US_EQUITY, TradingHoursFacts(_MON_FRI, True, True, None, closed_dates=_d("2026-11-26")), [], [], [], Timeframe.MIN15) == []

    overnight = TradingHours(_ET, time(1, 30), time(4, 0), False, _ALL_DAYS, time.min, None, True, stock_session=False)
    fallback_bars = [_bar(_t(s)) for s in ("2026-11-01T05:30", "2026-11-01T05:45", "2026-11-01T06:00", "2026-11-01T08:45")]
    fallback_facts = TradingHoursFacts(
        _ALL_DAYS, False, True, None,
        (_s("2026-11-01", "2026-11-01T05:30", "2026-11-01T09:00", "2026-11-01T08:45"),),
        daily_dates=_d("2026-11-01"),
    )
    assert check_trading_hours(overnight, fallback_facts, [_bar(_t("2026-11-01T04:00"))], [_bar(_t("2026-10-26T04:00"))], fallback_bars, Timeframe.MIN15) == []


# ------------------------------------------------------------------
# Alpaca half-day defect regression (kept failing until fixed)
# ------------------------------------------------------------------


def test_alpaca_nov27_half_day_with_out_of_session_bars_conforms() -> None:
    normal_day, half_day = date(2026, 11, 25), date(2026, 11, 27)
    raw = [
        *_alpaca_session_15m(normal_day, [time(8, 0), time(9, 15), *_quarter_hours(9, 30, 16, 0), time(16, 0), time(17, 0)], 100.0),
        *_alpaca_session_15m(half_day, [time(8, 0), time(9, 15), *_quarter_hours(9, 30, 13, 0), time(13, 0), time(13, 15), time(15, 30), time(16, 0), time(17, 0)], 110.0),
    ]
    hours, daily, weekly, intraday, tf = _run_alpaca_sample([normal_day, half_day], [date(2026, 11, 23)], raw)
    expected_surviving = [_t("2026-11-27T14:30") + timedelta(minutes=15 * i) for i in range(14)]
    expected_rejected = [_t(s) for s in (
        "2026-11-27T13:00", "2026-11-27T14:15", "2026-11-27T18:00", "2026-11-27T18:15",
        "2026-11-27T20:30", "2026-11-27T21:00", "2026-11-27T22:00",
    )]
    nov27 = [b.timestamp for b in intraday if b.timestamp >= _t("2026-11-27")]
    leaked = [ts for ts in expected_rejected if ts in nov27]
    facts = TradingHoursFacts(
        _MON_FRI, True, True, None,
        (_s("2026-11-25", "2026-11-25T14:30", "2026-11-25T21:00", "2026-11-25T20:45"),
         _s("2026-11-27", "2026-11-27T14:30", "2026-11-27T18:00", "2026-11-27T17:45", early=True)),
        _d("2026-11-26"), daily_dates=(normal_day, half_day),
    )
    assert (nov27, leaked, check_trading_hours(hours, facts, daily, weekly, intraday, tf)) == (expected_surviving, [], [])


# ------------------------------------------------------------------
# Structural regression check for every discovered provider (-I -B)
# ------------------------------------------------------------------


def _discovered_provider_packages() -> tuple[str, ...]:
    from fixtures.providers import __path__ as fixture_path
    from providers import __path__ as builtin_path
    from test_data_provider_boundaries import _provider_packages

    return _provider_packages(builtin_path, "providers.") + _provider_packages(fixture_path, "fixtures.providers.")


def _assert_provider_has_conformance_sample(spec: Any) -> None:
    serves_beyond_us_stocks = any(spec.serves_symbol(sym) for sym in _NON_US_STOCK_PROBES)
    if (spec.trading_hours is default_trading_hours and not serves_beyond_us_stocks) or SAMPLES_BY_PROVIDER.get(spec.name):
        return
    pytest.fail(
        f"Provider {spec.name!r} must register an offline conformance sample in SAMPLES_BY_PROVIDER "
        f"(serves_beyond_us_stocks={serves_beyond_us_stocks}); see {_GUIDE_SECTION}."
    )


@pytest.mark.parametrize("package", _discovered_provider_packages())
def test_discovered_provider_trading_hours_regression_check(package: str) -> None:
    """Isolated-process regression check (not a sandboxing proof) for discovery and lookup."""
    from importlib import import_module

    spec = import_module(package).PROVIDER
    blocked = [module for module, _dist in spec.required_modules] + [f"{package}.implementation"]
    if package == "providers.combined":
        blocked += ["providers.yahoo.implementation", "providers.alpaca.implementation", "alpaca"]
    symbols = list(dict.fromkeys([*(s.symbol for s in SAMPLES_BY_PROVIDER.get(spec.name, ())), *_STRUCTURAL_SYMBOLS]))
    script = """
import datetime as dt, importlib, json, socket, sys
root, tests_dir, package, blocked_json, symbols_json = sys.argv[1:]
sys.path[:0] = [root, tests_dir]
blocked, symbols = tuple(json.loads(blocked_json)), json.loads(symbols_json)
class _Block:
    def find_spec(self, name, path=None, target=None):
        if any(name == p or name.startswith(p + ".") for p in blocked):
            raise AssertionError(f"forbidden import: {name}")
def _no_net(*_a, **_k): raise AssertionError("network access during trading_hours check")
sys.meta_path.insert(0, _Block())
socket.socket = socket.create_connection = socket.getaddrinfo = _no_net
from data.provider.registry import discover_providers
from data.trading_hours import TradingHours
notices = []
reg = discover_providers("providers", "fixtures.providers", notify=notices.append)
assert not notices, notices
spec = importlib.import_module(package).PROVIDER
assert reg.providers[spec.name] is spec
dates = (dt.date(2026, 7, 3), dt.date(2026, 11, 23), dt.date(2026, 11, 26), dt.date(2026, 11, 27), dt.date(2026, 12, 24))
for sym in symbols:
    a, b, c = spec.trading_hours(sym), spec.trading_hours(sym), spec.trading_hours(f"  {sym.lower()}  ")
    assert (a is None or type(a) is TradingHours) and a == b == c
    if a is not None:
        for d in dates:
            e1, e2 = a.early_close(d), a.early_close(d)
            assert e1 == e2 and (e1 is None or (type(e1) is dt.time and e1.tzinfo is None))
"""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(root), str(root / "tests"), package, json.dumps(blocked), json.dumps(symbols)],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    if package.startswith("providers.") or spec.trading_hours is not default_trading_hours:
        _assert_provider_has_conformance_sample(spec)


def test_sample_requirement_enforces_custom_and_non_us_default_providers() -> None:
    for spec in (
        replace(ALPACA, name="unregistered_custom", trading_hours=lambda _s: US_EQUITY),
        replace(ALPACA, name="broad_default", serves_symbol=lambda _s: True, trading_hours=default_trading_hours),
    ):
        with pytest.raises(pytest.fail.Exception) as exc:
            _assert_provider_has_conformance_sample(spec)
        assert spec.name in str(exc.value) and "docs/skills/data-provider.md" in str(exc.value)
    _assert_provider_has_conformance_sample(replace(ALPACA, name="us_only_default", trading_hours=default_trading_hours))


# ------------------------------------------------------------------
# Invented six-day source through MainWindow
# ------------------------------------------------------------------


@pytest.mark.live_polling
def test_sixday_provider_works_through_mainwindow(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.controller as controller_module
    import app.extension_runtime as extension_runtime_module
    from app.controller import MainWindow
    from app.state import ChartExtensionState
    from chart.window import ChartWidget
    from data.cache import TemporaryDailyBar
    from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
    from data.provider.registry import discover_providers
    from indicators.five_day_marker import FiveDayMarkerIndicator
    from indicators.pivot_points import PivotPointsIndicator
    from providers.yahoo import implementation as yahoo_impl
    from test_basis_change import _FixedDateTime
    from test_day_based_indicators_integration import _capture_plots, _configure, _indicator_values
    from test_symbol_trading_days import _independent_values
    from test_temporary_daily import _load, _poll

    registry = discover_providers("providers", "fixtures.providers")
    assert "sixday" in registry.providers
    monkeypatch.setattr(_FixedDateTime, "frozen", _t("2026-11-28T18:15"))
    monkeypatch.setattr(controller_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(extension_runtime_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _s: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _s: None)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _c: 0)
    monkeypatch.setattr(
        controller_module, "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test"),
    )
    monkeypatch.setattr(controller_module, "show_warning", lambda _p, t, m: pytest.fail(f"{t}: {m}"))
    for attr, fn in (
        ("fetch_bars", lambda _p, _s, tf, _a, _b: [_bar(_t("2026-11-27T14:30") if tf.is_intraday else _t("2026-11-23T05:00"))]),
        ("fetch_snapshots", lambda _s, _syms: {}),
        ("fetch_level1", lambda _s, _sym: None),
        ("fetch_upcoming_earnings", lambda _s, _sym: None),
        ("fetch_past_earnings", lambda _s, _sym: ()),
        ("fetch_dividend_dates", lambda _s, _sym: ()),
    ):
        monkeypatch.setattr(yahoo_impl.YFinanceProvider, attr, fn)
    monkeypatch.setattr(SixDaySource, "published_through", date(2026, 11, 27))

    window = MainWindow(str(tmp_path / "sixday.db"), provider_registry=registry)
    window._live_refresh_timer.stop()

    def idle() -> bool:
        return window._single_pane._load_state.pending_request is None and not window._data_workers_busy()

    try:
        qtbot.waitUntil(idle, timeout=5000)
        btn39, btn65 = window._symbol_bar._tf_buttons[Timeframe.MIN39], window._symbol_bar._tf_buttons[Timeframe.MIN65]
        assert btn39.isEnabled() and btn65.isEnabled()
        btn39.click()
        qtbot.waitUntil(idle, timeout=5000)
        assert window._single_pane._state.timeframe == Timeframe.MIN39

        window._request_provider_activation("sixday")
        qtbot.waitUntil(
            lambda: window._provider_session._validation_thread is None
            and window._provider_session._pending_route is None
            and idle(),
            timeout=5000,
        )
        assert window._cache.get_active_provider_connection_id() == "sixday"
        assert not btn39.isEnabled() and not btn65.isEnabled() and window._single_pane._state.timeframe == Timeframe.MIN30  # type: ignore[comparison-overlap]
        assert window._single_pane._current_series is not None and window._single_pane._current_series.hours == SIX_DAY_HOURS

        values = _capture_plots(window, monkeypatch)
        daily = _load(qtbot, window, "SIX1", Timeframe.DAILY)
        _configure(window, 3)
        pivot, marker = PivotPointsIndicator(), FiveDayMarkerIndicator()
        for ext, params in ((pivot, pivot.default_params() | {"periods": 6}), (marker, marker.default_params())):
            if not any(e.name == ext.name() for e in window._single_pane._state.extensions):
                window._single_pane._state.extensions.append(ChartExtensionState(ext.name(), params))
        window._single_pane._reload_extensions(draw_bars=False)

        sat_temp = daily[-1]
        assert isinstance(sat_temp, TemporaryDailyBar)
        assert sat_temp.timestamp == _t("2026-11-27T20:00")
        assert daily_bar_date(sat_temp.timestamp, SIX_DAY_HOURS) == date(2026, 11, 28)
        assert (sat_temp.open, sat_temp.high, sat_temp.low, sat_temp.close, sat_temp.volume) == (
            92.625, 96.175, 92.125, 95.675, 32760,
        )
        daily_closes = [bar.close for bar in daily]
        np.testing.assert_allclose(_indicator_values(values, 3)[:, -1], _independent_values(daily_closes, 3))
        assert window._single_pane._current_series is not None
        daily_renders = {i.state.name: i.render for i in window._single_pane._extension_runtime.render_all(window._single_pane._current_series)}
        assert [line.x_index for line in daily_renders[marker.name()].vertical_lines] == [float(len(daily) - 5)]

        monkeypatch.setattr(SixDaySource, "published_through", date(2026, 11, 28))
        _poll(qtbot, window)
        replaced = window._single_pane._current_series
        assert replaced is not None and len(replaced.bars) == len(daily)
        assert not isinstance(replaced.bars[-1], TemporaryDailyBar)
        assert replaced.bars[-1] == Bar(_t("2026-11-27T20:00"), 92.625, 96.175, 92.125, 95.675, 32760)

        values.clear()
        weekly = _load(qtbot, window, "SIX1", Timeframe.WEEKLY)
        assert [b.timestamp for b in weekly] == [_t(s) for s in ("2026-11-01T20:00", "2026-11-08T20:00", "2026-11-15T20:00", "2026-11-22T20:00")]
        assert [daily_bar_date(b.timestamp, SIX_DAY_HOURS) for b in weekly] == list(_d("2026-11-02", "2026-11-09", "2026-11-16", "2026-11-23"))
        expected_weekly = np.array([_independent_values(daily_closes[: 6 * (i + 1)], 3) for i in range(4)]).T
        np.testing.assert_allclose(_indicator_values(values, 3), expected_weekly)
        assert window._single_pane._current_series is not None
        weekly_renders = {i.state.name: i.render for i in window._single_pane._extension_runtime.render_all(window._single_pane._current_series)}
        assert weekly_renders[marker.name()].vertical_lines == []

        values.clear()
        intraday = _load(qtbot, window, "SIX1", Timeframe.MIN30)
        assert not btn39.isEnabled() and not btn65.isEnabled()
        mon_open, sat_open = _t("2026-11-22T18:00"), _t("2026-11-27T18:00")
        assert all(not (time(19, 0) <= b.timestamp.astimezone(SIX_DAY_TIMEZONE).time() < time(22, 0)) for b in intraday)
        intraday_ms = np.array([int(b.timestamp.timestamp() * 1000) for b in intraday], dtype=np.int64)
        assigned = intraday_session_dates(intraday_ms, SIX_DAY_HOURS, replaced.bars).tolist()
        mon_idx = next(i for i, b in enumerate(intraday) if b.timestamp == mon_open)
        sat_idx = next(i for i, b in enumerate(intraday) if b.timestamp == sat_open)
        assert (assigned[mon_idx], assigned[sat_idx]) == (date(2026, 11, 23), date(2026, 11, 28))

        daily_by_date = {daily_bar_date(b.timestamp, SIX_DAY_HOURS): b for b in replaced.bars}
        expected_intraday = [
            _independent_values([r.close for d, r in sorted(daily_by_date.items()) if d < sday] + [b.close], 3)
            for b, sday in zip(intraday, assigned, strict=True)
        ]
        np.testing.assert_allclose(_indicator_values(values, 3), np.array(expected_intraday).T)

        assert window._single_pane._current_series is not None
        renders = {i.state.name: i.render for i in window._single_pane._extension_runtime.render_all(window._single_pane._current_series)}
        assert [line.x_index for line in renders[marker.name()].vertical_lines] == [float(len(intraday) - 5 * 42)]
        pivots = renders[pivot.name()]
        for suffix, idx, prior_day in (("_2026-11-23_p", mon_idx, date(2026, 11, 21)), ("_2026-11-28_p", sat_idx, date(2026, 11, 27))):
            seg = next(s for s in pivots.segments if s.key.endswith(suffix))
            prior = daily_by_date[prior_day]
            assert seg.x_start == idx and seg.y_value == pytest.approx((prior.high + prior.low + prior.close) / 3)
    finally:
        window.close()
        qtbot.waitUntil(lambda: window._close_finalized, timeout=5000)
        window.deleteLater()
