from datetime import date, datetime
from pathlib import Path

import pytest
import yfinance as yf

from app import controller
from data.aggregator import Aggregator
from data.cache import Cache, TemporaryDailyBar
from data.models import Bar, Timeframe
from data.provider.registry import ProviderRegistry
from providers.yahoo.implementation import YFinanceProvider
from test_basis_change import ET
from test_temporary_daily import _DAY, _SessionSource, _et, _futures, _independent_daily, _ohlcv
from test_yahoo_history_integration import _Response, _YahooTransport
from test_yahoo_history_integration import yahoo_transport as _yahoo_transport


_FRIDAY = date(2026, 10, 23)
_SUNDAY = _FRIDAY + 2 * _DAY
_MONDAY = _FRIDAY + 3 * _DAY
_TUESDAY = _MONDAY + _DAY
yahoo_transport = _yahoo_transport


def _payload(rows: list[datetime], trade: datetime | None) -> _Response:
    meta: dict[str, object] = {
        "instrumentType": "FUTURE",
        "exchangeTimezoneName": "America/New_York",
        "currency": "USD",
        "validRanges": ["1d", "5d", "1y"],
    }
    if trade is not None:
        meta["regularMarketTime"] = int(trade.timestamp())
    close = [100.0 + i * 10 for i in range(len(rows))]
    return _Response({"chart": {"error": None, "result": [{
        "meta": meta,
        "timestamp": [int(stamp.timestamp()) for stamp in rows],
        "indicators": {"quote": [{
            "open": close, "high": [value + 1 for value in close],
            "low": [value - 1 for value in close], "close": close, "volume": [1000] * len(close),
        }]},
    }]}})


@pytest.mark.parametrize(("symbol", "rows", "end", "trade", "expected", "integer"), [
    pytest.param("GC=F", [_et(_FRIDAY, 10), _et(_FRIDAY, 16, 55)],
                 _et(_FRIDAY, 19), _et(_FRIDAY, 16, 55), _FRIDAY, False, id="friday-closed"),
    pytest.param("GC=F", [_et(_MONDAY, 10), _et(_MONDAY, 17)],
                 _et(_MONDAY, 18, 9), _et(_MONDAY, 17), _MONDAY, False, id="delayed-trade-before-18"),
    pytest.param("GC=F", [_et(_MONDAY, 10), _et(_MONDAY, 18)],
                 _et(_MONDAY, 18, 10), _et(_MONDAY, 18), _TUESDAY, False, id="delayed-trade-at-18"),
    pytest.param("GC=F", [_et(_MONDAY, 10), _et(_MONDAY, 18)],
                 _et(_MONDAY, 18, 10), _et(_MONDAY, 18), _TUESDAY, True, id="integer-regular-market-time"),
    pytest.param("GC=F", [_et(_MONDAY, 10), _et(_MONDAY, 18)],
                 _et(_MONDAY, 18, 10), None, _MONDAY, False, id="missing-regular-market-time"),
    pytest.param("GC=F", [_et(_MONDAY, 10), _et(_MONDAY, 18)],
                 _et(_TUESDAY, 0, 20), _et(_TUESDAY, 0, 10), _MONDAY, False, id="trade-on-other-date"),
    pytest.param("GC=F", [_et(_FRIDAY, 10), _et(_SUNDAY, 18)],
                 _et(_SUNDAY, 20), _et(_SUNDAY, 19), _MONDAY, False, id="sunday-without-last-trade"),
    pytest.param("GC=F", [_et(_FRIDAY, 10), _et(_SUNDAY - _DAY, 18)],
                 _et(_SUNDAY, 12), None, _MONDAY, False, id="saturday-without-market-time"),
    pytest.param("XBI", [_et(_MONDAY, 10), _et(_MONDAY, 18)],
                 _et(_MONDAY, 18, 10), _et(_MONDAY, 18), _MONDAY, False, id="non-futures"),
])
def test_yfinance_last_daily_row_is_redated_only_for_its_futures_session(
    monkeypatch: pytest.MonkeyPatch, yahoo_transport: _YahooTransport,
    symbol: str, rows: list[datetime], end: datetime, trade: datetime | None, expected: date, integer: bool,
) -> None:
    monkeypatch.setattr(yahoo_transport, "request", lambda _url: _payload(rows, trade))
    if integer:
        original = yf.Ticker.get_history_metadata

        def integer_metadata(ticker: yf.Ticker) -> dict[str, object]:
            metadata = original(ticker)
            return {"lastTrade": metadata.get("lastTrade"),
                    "regularMarketTime": int(metadata["regularMarketTime"].timestamp())}

        monkeypatch.setattr(yf.Ticker, "get_history_metadata", integer_metadata)

    bars = YFinanceProvider().fetch_bars(symbol, Timeframe.DAILY, rows[0] - _DAY, end)
    # yfinance drops the first row of a same-day pair before the provider sees it.
    same_day = rows[0].astimezone(ET).date() == rows[1].astimezone(ET).date()
    assert [bar.close for bar in bars] == ([110] if same_day else [100, 110])
    assert bars[-1].timestamp == _et(expected)


class _YahooDailySource(_SessionSource):
    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.DAILY:
            self.calls.append((timeframe, start, end))
            return YFinanceProvider().fetch_bars(symbol, timeframe, start, end)
        return super().fetch_bars(symbol, timeframe, start, end)


def test_yfinance_drops_finished_row_in_evening_and_official_row_replaces_it_after_midnight(
    monkeypatch: pytest.MonkeyPatch, yahoo_transport: _YahooTransport,
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    symbol = "GC=F"
    bars = _futures(_MONDAY)
    source = _YahooDailySource([], bars)
    evening = _et(_MONDAY, 19)
    midnight = _et(_TUESDAY, 0, 20)
    earlier = [
        _et(_MONDAY - i * _DAY, 10)
        for i in reversed(range(1, 8))
        if (_MONDAY - i * _DAY).weekday() < 5
    ]
    rows = [*earlier, _et(_MONDAY, 10), _et(_MONDAY, 18)]
    trade = _et(_MONDAY, 18, 50)

    def request(_url: str) -> _Response:
        return _payload(rows, trade)

    monkeypatch.setattr(yahoo_transport, "request", request)
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        first = controller._fetch_series(
            Aggregator(source, provider_registry.fallback_provider.trading_hours), cache, "yfinance", symbol, Timeframe.DAILY, evening,
        ).bars
        temporary, forming = first[-2:]
        assert isinstance(temporary, TemporaryDailyBar)
        assert temporary.timestamp == _et(_MONDAY)
        assert _ohlcv(temporary) == _ohlcv(_independent_daily(_et(_MONDAY), bars))
        assert forming.timestamp == _et(_TUESDAY) > evening
        assert forming.close == 160

        rows[-1] = _et(_TUESDAY, 0, 5)
        trade = _et(_TUESDAY, 0, 10)
        second = controller._fetch_series(
            Aggregator(source, provider_registry.fallback_provider.trading_hours), cache, "yfinance", symbol, Timeframe.DAILY, midnight,
        ).bars
        assert second[-2].timestamp == temporary.timestamp
        assert second[-2].close == 150
        assert second[-1] == forming
        assert [row.timestamp.date() for row in second] == sorted({row.timestamp.date() for row in second})
        assert [timeframe for timeframe, _, _ in source.calls] == [Timeframe.DAILY, Timeframe.MIN5, Timeframe.DAILY]
