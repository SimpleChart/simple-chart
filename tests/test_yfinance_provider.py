import gc
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.util import module_from_spec
from pathlib import Path
from threading import Barrier, Thread, current_thread

import pandas as pd
import pytest
from yfinance import cache as yf_cache
from yfinance.data import YfData
from yfinance.exceptions import YFPricesMissingError

from data.models import Timeframe
from data.provider.base import HistoryUnavailableError
from providers.yahoo import implementation
from providers.yahoo.implementation import (
    YFinanceProvider,
    _level1_from_info,
    _rows_to_bars,
    _snapshot_from_daily_history,
    _snapshots_from_downloaded_history,
    _snapshot_from_fast_info,
    _snapshot_from_price_fields,
)
from test_yahoo_history_integration import _Response, _YahooTransport


@pytest.fixture
def isolated_tz_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    cache_dir = tmp_path / "yfinance"
    with monkeypatch.context() as patch:
        patch.setattr(yf_cache._TzDBManager, "_db", None)
        patch.setattr(yf_cache._TzDBManager, "_cache_dir", str(cache_dir))
        patch.setattr(yf_cache._TzCacheManager, "_tz_cache", None)
        patch.setattr(yf_cache.tz_db_proxy, "obj", None)
        spec = implementation.__spec__
        assert spec is not None and spec.loader is not None
        try:
            spec.loader.exec_module(module_from_spec(spec))
            yield cache_dir
        finally:
            yf_cache._TzDBManager.close_db()
            gc.collect()


@pytest.fixture
def cache_fd_dir() -> Iterator[Path]:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("/proc/self/fd is unavailable")

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield fd_dir
    finally:
        if gc_was_enabled:
            gc.enable()


def _open_tz_cache_files(fd_dir: Path, cache_dir: Path) -> list[str]:
    cache_files = {cache_dir / f"tkr-tz.db{suffix}" for suffix in ("", "-wal", "-shm")}
    open_cache_files: list[str] = []
    for fd in fd_dir.iterdir():
        try:
            target = fd.readlink()
        except FileNotFoundError:
            continue
        if target in cache_files:
            open_cache_files.append(target.name)
    return open_cache_files


def test_tz_cache_is_installed_without_opening_database(isolated_tz_cache: Path) -> None:
    assert yf_cache._TzDBManager._db is None
    assert not isolated_tz_cache.exists()
    cache = yf_cache.get_tz_cache()
    assert type(cache).__module__ == implementation.__name__
    assert cache is yf_cache._TzCacheManager._tz_cache


def test_tz_cache_reads_updates_and_deletes_shared_values(isolated_tz_cache: Path) -> None:
    cache = yf_cache.get_tz_cache()
    cache.store("SPY", "America/New_York")
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(cache.lookup, "SPY").result(timeout=5) == "America/New_York"
        worker.submit(cache.store, "SPY", "America/Chicago").result(timeout=5)
        assert cache.lookup("SPY") == "America/Chicago"
        worker.submit(cache.store, "SPY", None).result(timeout=5)
        assert cache.lookup("SPY") is None


def test_tz_cache_concurrent_first_use(isolated_tz_cache: Path, cache_fd_dir: Path) -> None:
    cache_type = type(yf_cache.get_tz_cache())
    worker_count = 14
    open_cache_files: list[str] = []
    errors: list[BaseException] = []

    def use_cache(index: int) -> None:
        key = f"TEST{index}"
        barrier.wait(timeout=5)
        if index % 2:
            assert cache.lookup(key) is None
        cache.store(key, "America/New_York")
        assert cache.lookup(key) == "America/New_York"

    for attempt in range(16):
        cache_dir = isolated_tz_cache / str(attempt)
        cache_dir.mkdir(parents=True)
        yf_cache._TzDBManager._db = None
        yf_cache._TzDBManager._cache_dir = str(cache_dir)
        yf_cache.tz_db_proxy.initialize(None)
        cache = cache_type()
        barrier = Barrier(worker_count)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(use_cache, index) for index in range(worker_count)]
            for future in futures:
                if (error := future.exception(timeout=5)) is not None:
                    errors.append(error)
        open_cache_files.extend(_open_tz_cache_files(cache_fd_dir, cache_dir))

    assert not open_cache_files and not errors, (
        f"{len(open_cache_files)} open handles and {len(errors)} worker errors: {errors[:3]!r}"
    )


@pytest.mark.parametrize("path", ["bars", "snapshots"])
def test_tz_cache_does_not_leave_open_handles(
    path: str, isolated_tz_cache: Path, cache_fd_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _YahooTransport()
    request_threads: set[Thread] = set()

    def get(
        _data: YfData, url: str, params: dict[str, object] | None = None, timeout: float = 30,
    ) -> _Response:
        request_threads.add(current_thread())
        return transport.request(url)

    monkeypatch.setattr(YfData, "get", get)
    monkeypatch.setattr(YfData, "cache_get", get)
    provider = YFinanceProvider()
    start = datetime(2026, 10, 27, tzinfo=UTC)
    end = datetime(2026, 10, 29, tzinfo=UTC)

    def fetch() -> None:
        if path == "bars":
            bars = provider.fetch_bars("SPY", Timeframe.DAILY, start, end)
            assert [bar.close for bar in bars] == [100.0, 110.0]
        else:
            snapshots = provider.fetch_snapshots(["SPY", "QQQ"])
            assert {symbol: row.last_price for symbol, row in snapshots.items()} == {
                "SPY": 110.0, "QQQ": 110.0,
            }

    caller_threads: set[Thread] = set()
    for _ in range(12):
        with ThreadPoolExecutor(max_workers=1) as worker:
            caller_threads.add(worker.submit(current_thread).result(timeout=5))
            worker.submit(fetch).result(timeout=5)

    assert (isolated_tz_cache / "tkr-tz.db").is_file()
    assert len(request_threads) >= 12
    if path == "snapshots":
        assert request_threads.isdisjoint(caller_threads)
    else:
        assert request_threads == caller_threads
    assert _open_tz_cache_files(cache_fd_dir, isolated_tz_cache) == []


def test_fetch_bars_propagates_yahoo_history_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history_arguments: dict[str, object] = {}

    class FailingTicker:
        def history(self, **kwargs: object) -> pd.DataFrame:
            history_arguments.update(kwargs)
            raise RuntimeError("Yahoo request failed")

    monkeypatch.setattr(
        "providers.yahoo.implementation.yf.Ticker",
        lambda symbol: FailingTicker(),
    )
    end = datetime(2026, 8, 30, 12, 0, tzinfo=UTC)

    with pytest.raises(RuntimeError, match="Yahoo request failed"):
        YFinanceProvider().fetch_bars(
            "AAPL",
            Timeframe.MIN30,
            end - timedelta(days=55),
            end,
        )

    assert "raise_errors" not in history_arguments


def test_fetch_bars_translates_exact_missing_prices_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingPricesTicker:
        def history(self, **kwargs: object) -> pd.DataFrame:
            raise YFPricesMissingError(
                "AAPL",
                "(5m 2026-11-04 13:51:00+00:00 -> "
                "2026-11-04 14:07:32+00:00)",
            )

    monkeypatch.setattr(
        "providers.yahoo.implementation.yf.Ticker",
        lambda symbol: MissingPricesTicker(),
    )
    start = datetime(2026, 11, 4, 13, 51, tzinfo=UTC)
    end = datetime(2026, 11, 4, 14, 7, 32, tzinfo=UTC)

    with pytest.raises(
        HistoryUnavailableError,
        match="AAPL.*5m",
    ) as caught:
        YFinanceProvider().fetch_bars(
            "AAPL",
            Timeframe.MIN5,
            start,
            end,
        )

    assert isinstance(caught.value.__cause__, YFPricesMissingError)
    assert "possibly delisted" not in str(caught.value)


def _frame(rows: list[dict[str, float | int | None]]) -> pd.DataFrame:
    index = pd.DatetimeIndex(
        [
            datetime(2026, 4, 8, 14, 30 + offset, tzinfo=UTC)
            for offset in range(len(rows))
        ]
    )
    return pd.DataFrame(rows, index=index)


def test_rows_to_bars_drops_invalid_trailing_row() -> None:
    df = _frame(
        [
            {"Open": 100.0, "High": 101.0, "Low": 99.5, "Close": 100.5, "Volume": 1000},
            {"Open": 100.5, "High": 102.0, "Low": 100.0, "Close": 101.5, "Volume": 1200},
            {"Open": None, "High": None, "Low": None, "Close": None, "Volume": None},
        ]
    )

    bars = _rows_to_bars(df)

    assert len(bars) == 2
    assert bars[-1].close == pytest.approx(101.5)


def test_rows_to_bars_drops_flat_zero_volume_placeholders_when_requested() -> None:
    df = _frame(
        [
            {"Open": 135.0, "High": 135.0, "Low": 135.0, "Close": 135.0, "Volume": 0},
            {"Open": 150.0, "High": 176.52, "Low": 149.34, "Close": 160.95, "Volume": 519_234_800},
        ]
    )

    bars = _rows_to_bars(df, drop_flat_zero_volume_placeholders=True)

    assert len(bars) == 1
    assert bars[0].open == pytest.approx(150.0)
    assert bars[0].close == pytest.approx(160.95)


def test_rows_to_bars_keeps_flat_zero_volume_rows_by_default() -> None:
    df = _frame(
        [
            {"Open": 135.0, "High": 135.0, "Low": 135.0, "Close": 135.0, "Volume": 0},
        ]
    )

    bars = _rows_to_bars(df)

    assert len(bars) == 1
    assert bars[0].volume == 0


def test_rows_to_bars_raises_on_invalid_interior_row() -> None:
    df = _frame(
        [
            {"Open": 100.0, "High": 101.0, "Low": 99.5, "Close": 100.5, "Volume": 1000},
            {"Open": None, "High": 102.0, "Low": 100.0, "Close": 101.5, "Volume": 1200},
            {"Open": 101.5, "High": 103.0, "Low": 101.0, "Close": 102.5, "Volume": 1100},
        ]
    )

    with pytest.raises(ValueError, match="invalid interior bar"):
        _rows_to_bars(df)


def test_snapshot_from_fast_info_computes_change_percent() -> None:
    snapshot = _snapshot_from_fast_info(
        "spy",
        {
            "lastPrice": 105.0,
            "regularMarketPreviousClose": 100.0,
        },
    )

    assert snapshot is not None
    assert snapshot.symbol == "SPY"
    assert snapshot.last_price == pytest.approx(105.0)
    assert snapshot.previous_close == pytest.approx(100.0)
    assert snapshot.change == pytest.approx(5.0)
    assert snapshot.change_percent == pytest.approx(5.0)


def test_snapshot_from_fast_info_falls_back_to_previous_close() -> None:
    snapshot = _snapshot_from_fast_info(
        "QQQ",
        {
            "lastPrice": 98.0,
            "regularMarketPreviousClose": None,
            "previousClose": 100.0,
        },
    )

    assert snapshot is not None
    assert snapshot.change == pytest.approx(-2.0)
    assert snapshot.change_percent == pytest.approx(-2.0)


def test_snapshot_from_price_fields_avoids_zero_previous_close() -> None:
    snapshot = _snapshot_from_price_fields("IWM", 10.0, 0.0, None)

    assert snapshot is not None
    assert snapshot.change == pytest.approx(10.0)
    assert snapshot.change_percent is None


def test_snapshot_from_daily_history_uses_latest_close_vs_previous_close() -> None:
    df = pd.DataFrame(
        [
            {"Close": 100.0},
            {"Close": 110.0},
        ],
        index=pd.DatetimeIndex(
            [
                datetime(2026, 5, 28, tzinfo=UTC),
                datetime(2026, 5, 29, tzinfo=UTC),
            ]
        ),
    )

    snapshot = _snapshot_from_daily_history("SPY", df)

    assert snapshot is not None
    assert snapshot.last_price == pytest.approx(110.0)
    assert snapshot.previous_close == pytest.approx(100.0)
    assert snapshot.change == pytest.approx(10.0)
    assert snapshot.change_percent == pytest.approx(10.0)
    assert snapshot.timestamp == datetime(2026, 5, 29, tzinfo=UTC)


def test_snapshot_from_daily_history_omits_snapshot_when_latest_row_is_nan() -> None:
    df = pd.DataFrame(
        [
            {"Close": 100.0},
            {"Close": 110.0},
            {"Close": float("nan")},
        ],
        index=pd.DatetimeIndex(
            [
                datetime(2026, 6, 5, tzinfo=UTC),
                datetime(2026, 6, 8, tzinfo=UTC),
                datetime(2026, 6, 9, tzinfo=UTC),
            ]
        ),
    )

    assert _snapshot_from_daily_history("SPY", df) is None


def test_snapshots_from_downloaded_history_handles_multi_symbol_frame() -> None:
    columns = pd.MultiIndex.from_product(
        [["SPY", "QQQ"], ["Open", "High", "Low", "Close", "Volume"]]
    )
    df = pd.DataFrame(
        [
            [99.0, 101.0, 98.0, 100.0, 1_000, 198.0, 201.0, 197.0, 200.0, 2_000],
            [109.0, 111.0, 108.0, 110.0, 1_100, 189.0, 191.0, 188.0, 190.0, 2_100],
        ],
        index=pd.DatetimeIndex(
            [
                datetime(2026, 5, 28, tzinfo=UTC),
                datetime(2026, 5, 29, tzinfo=UTC),
            ]
        ),
        columns=columns,
    )

    snapshots = _snapshots_from_downloaded_history(["SPY", "QQQ"], df)

    assert snapshots["SPY"].change_percent == pytest.approx(10.0)
    assert snapshots["QQQ"].change_percent == pytest.approx(-5.0)


def test_level1_from_info_maps_quote_fields() -> None:
    quote = _level1_from_info(
        "NVDA",
        {
            "longName": "NVIDIA Corporation",
            "regularMarketPrice": 208.19,
            "regularMarketPreviousClose": 208.64,
            "regularMarketChange": -0.45,
            "regularMarketChangePercent": -0.2157,
            "bid": 207.21,
            "bidSize": 20,
            "ask": 208.75,
            "askSize": 18,
            "regularMarketOpen": 210.615,
            "regularMarketDayHigh": 211.39,
            "regularMarketDayLow": 199.34,
            "regularMarketVolume": 179_602_708,
        },
    )

    assert quote is not None
    assert quote.company_name == "NVIDIA Corporation"
    assert quote.last_price == pytest.approx(208.19)
    assert quote.change == pytest.approx(-0.45)
    assert quote.change_percent == pytest.approx(-0.2157)
    assert quote.bid == pytest.approx(207.21)
    assert quote.bid_size == 20
    assert quote.ask_size == 18
    assert quote.high == pytest.approx(211.39)
    assert quote.volume == 179_602_708


def test_level1_from_info_computes_change_when_absent() -> None:
    quote = _level1_from_info(
        "SPY",
        {"regularMarketPrice": 110.0, "previousClose": 100.0},
    )

    assert quote is not None
    assert quote.change == pytest.approx(10.0)
    assert quote.change_percent == pytest.approx(10.0)
    assert quote.bid is None
    assert quote.company_name is None


def test_level1_from_info_requires_some_price_data() -> None:
    assert _level1_from_info("SPY", {"longName": "SPDR S&P 500"}) is None


def test_fetch_level1_failure_is_logged_at_debug_without_exception_text(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FailingTicker:
        def __init__(self, symbol: str) -> None:
            pass

        @property
        def info(self) -> dict[str, object]:
            raise RuntimeError("sentinel-text")

    monkeypatch.setattr("providers.yahoo.implementation.yf.Ticker", _FailingTicker)
    caplog.set_level(logging.DEBUG, logger="providers.yahoo.implementation")

    assert YFinanceProvider().fetch_level1("SPY") is None

    records = [r for r in caplog.records if r.name == "providers.yahoo.implementation"]
    assert [r.levelno for r in records] == [logging.DEBUG]
    assert "RuntimeError" in records[0].getMessage()
    assert "sentinel-text" not in caplog.text


def test_fetch_upcoming_earnings_handles_dates_and_unavailable_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    today = datetime.now(UTC).date()
    first = today + timedelta(days=2)
    last = first + timedelta(days=2)
    seen_symbols: list[str] = []
    calendar: dict[str, object] = {
        "Earnings Date": [last, "invalid", first, today - timedelta(days=2)],
    }

    class Ticker:
        def __init__(self, symbol: str) -> None:
            seen_symbols.append(symbol)

        def get_calendar(self) -> dict[str, object]:
            return calendar

    monkeypatch.setattr("providers.yahoo.implementation.yf.Ticker", Ticker)
    provider = YFinanceProvider()
    assert provider.fetch_upcoming_earnings(" aapl ") == (first, last)
    assert seen_symbols == ["AAPL"]
    calendar["Earnings Date"] = [first]
    assert provider.fetch_upcoming_earnings("AAPL") == (first, first)
    calendar["Earnings Date"] = None
    assert provider.fetch_upcoming_earnings("SPY") is None
    calendar.clear()
    assert provider.fetch_upcoming_earnings("SPY") is None

    def unavailable(_ticker: Ticker) -> dict[str, object]:
        raise TimeoutError("request timed out")

    monkeypatch.setattr(Ticker, "get_calendar", unavailable)
    assert provider.fetch_upcoming_earnings("AAPL") is None
