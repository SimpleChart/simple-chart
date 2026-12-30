from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import logging
import math
import threading
import time
from typing import Never, Protocol, cast

from alpaca.common.constants import DEFAULT_RETRY_EXCEPTION_CODES
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame as AlpacaTimeFrame, TimeFrameUnit
from requests import PreparedRequest, Response, Session  # type: ignore[import-untyped]
from requests.adapters import HTTPAdapter  # type: ignore[import-untyped]
from requests.exceptions import (  # type: ignore[import-untyped]
    ConnectionError as RequestsConnectionError,
    InvalidHeader,
    Timeout,
)

from data.errors import http_status
from data.models import Bar, Level1Quote, MarketSnapshot, Timeframe
from data.provider.base import (
    DataProvider,
    MarketDataEntitlementError,
    MissingMarketDataSnapshotError,
    ProviderCredentialsMalformedError,
    ProviderCredentialsRejectedError,
    ProviderRateLimitedError,
    ProviderUnreachableError,
    RequestCancelledError,
    UnsupportedTimeframeError,
    background_request_order,
    is_background_request,
    price_change_fields as _change_fields,
    request_cancellation,
    unique_symbols as _unique_symbols,
)
from data.session import is_regular_session_timestamp as _is_regular_session
from providers.alpaca import MarketDataFeed

_DELAYED_SIP_SAFE_LAG = timedelta(minutes=16)
_SIP_ENTITLEMENT_ERROR_CODE = 40310000
_ALPACA_REQUEST_TIMEOUT = (5.0, 8.0)
# Every Alpaca HTTP attempt from this process (bars, pages, snapshots, Level 1,
# SDK retries) takes one admission in a sliding 60 s window. Any 60 s window
# admits at most 190 requests, staying under Alpaca's 200/minute account limit.
# Background history is admitted only while fewer than 150 admissions sit in
# the current window, keeping 40 admissions available for foreground clicks so
# a large download never makes user actions wait for the window to roll over.
_REQUEST_WINDOW_SECONDS = 60.0
_REQUEST_WINDOW_LIMIT = 190
_BACKGROUND_WINDOW_LIMIT = 150
# Alpaca serves up to 10,000 bars per response page and alpaca-py follows
# next_page_token automatically, so an oversize chunk costs one extra request
# rather than losing bars. Size intraday spans to stay under one page with
# extended hours (5m: ~42 sessions x 192 = ~8,000; 15m: ~124 x 64;
# 30m: ~252 x 32) while minimizing round trips.
_INTRADAY_HISTORY_PAGE_SPANS: dict[Timeframe, timedelta] = {
    Timeframe.MIN1: timedelta(days=30),
    Timeframe.MIN5: timedelta(days=60),
    Timeframe.MIN15: timedelta(days=180),
    Timeframe.MIN30: timedelta(days=365),
}
# Longest a background caller sleeps before re-checking cancellation and
# waiting foreground callers.
_BACKGROUND_POLL_SECONDS = 0.05

_LOGGER = logging.getLogger(__name__)


_TIMEFRAME_MAP = {
    Timeframe.MIN1: AlpacaTimeFrame(1, TimeFrameUnit.Minute),
    Timeframe.MIN5: AlpacaTimeFrame(5, TimeFrameUnit.Minute),
    Timeframe.MIN15: AlpacaTimeFrame(15, TimeFrameUnit.Minute),
    Timeframe.MIN30: AlpacaTimeFrame(30, TimeFrameUnit.Minute),
    Timeframe.DAILY: AlpacaTimeFrame(1, TimeFrameUnit.Day),
    Timeframe.WEEKLY: AlpacaTimeFrame(1, TimeFrameUnit.Week),
}
_REQUEST_ERRORS = (APIError, RequestsConnectionError, Timeout, InvalidHeader)
_REUSABLE_CLIENT_ERRORS = (RequestCancelledError, APIError)
_POOL_FLUSH_ERRORS = (RequestsConnectionError, Timeout)
_MAX_IDLE_CLIENTS = 6


class _AlpacaBar(Protocol):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None


class _AlpacaTrade(Protocol):
    timestamp: datetime
    price: float


class _AlpacaQuote(Protocol):
    bid_price: float
    bid_size: float
    ask_price: float
    ask_size: float


class _AlpacaSnapshot(Protocol):
    @property
    def latest_trade(self) -> _AlpacaTrade | None: ...

    @property
    def latest_quote(self) -> _AlpacaQuote | None: ...

    @property
    def daily_bar(self) -> _AlpacaBar | None: ...

    @property
    def previous_daily_bar(self) -> _AlpacaBar | None: ...


class _BarSet(Protocol):
    @property
    def data(self) -> Mapping[str, Sequence[_AlpacaBar]]: ...


class _MarketDataClient(Protocol):
    def get_stock_bars(self, request_params: StockBarsRequest) -> _BarSet: ...

    def get_stock_snapshot(
        self,
        request_params: StockSnapshotRequest,
    ) -> Mapping[str, _AlpacaSnapshot]: ...


class _RequestRateLimiter:
    """
    Process-wide sliding-window limiter admitting each Alpaca HTTP attempt.

    Foreground callers are admitted while fewer than window_limit admissions
    sit in the current window. A background caller is admitted only while no
    foreground caller is waiting, fewer than background_limit admissions sit
    in the current window, and it is next in background priority order; any
    caller passing a cancellation event raises RequestCancelledError instead
    of being admitted once cancelled. Pruning, eligibility, and admission
    happen under one lock at the actual admission time.
    """

    def __init__(
        self,
        window_seconds: float,
        window_limit: int,
        background_limit: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._window_seconds = window_seconds
        self._window_limit = window_limit
        self._background_limit = background_limit
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._admissions: deque[float] = deque()
        self._foreground_waiting = 0
        self._next_waiter_seq = 0
        self._background_waiters: dict[int, tuple[int, int]] = {}

    def wait(
        self,
        cancellation: threading.Event | None = None,
        order: int | None = None,
        *,
        background: bool,
    ) -> None:
        limit = self._background_limit if background else self._window_limit
        waiter_id: int | None = None
        if not background:
            with self._lock:
                self._foreground_waiting += 1
        else:
            with self._lock:
                waiter_id = self._next_waiter_seq
                self._next_waiter_seq += 1
                effective_order = (
                    order if order is not None else background_request_order()
                )
                # Unordered background requests go ahead of chunked backfill
                # (0, 1, ...) so single-shot work does not starve behind chunks.
                priority = -1 if effective_order is None else effective_order
                self._background_waiters[waiter_id] = (priority, waiter_id)
        try:
            while True:
                with self._lock:
                    if cancellation is not None and cancellation.is_set():
                        raise RequestCancelledError
                    now = self._clock()
                    while (
                        self._admissions
                        and self._admissions[0] + self._window_seconds <= now
                    ):
                        self._admissions.popleft()
                    is_next_bg = (
                        not background
                        or waiter_id is None
                        or self._background_waiters.get(waiter_id)
                        == min(self._background_waiters.values())
                    )
                    if (
                        len(self._admissions) < limit
                        and is_next_bg
                        and (not background or self._foreground_waiting == 0)
                    ):
                        self._admissions.append(now)
                        return
                    if len(self._admissions) >= limit and self._admissions:
                        delay = self._admissions[0] + self._window_seconds - now
                    else:
                        delay = _BACKGROUND_POLL_SECONDS
                if background or cancellation is not None:
                    delay = min(delay, _BACKGROUND_POLL_SECONDS)
                self._sleep(delay)
        finally:
            if not background:
                with self._lock:
                    self._foreground_waiting -= 1
            elif waiter_id is not None:
                with self._lock:
                    self._background_waiters.pop(waiter_id, None)


class _RetryStatusCounter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def record(self) -> int:
        with self._lock:
            self._count += 1
            return self._count


_REQUEST_LIMITER = _RequestRateLimiter(
    _REQUEST_WINDOW_SECONDS,
    _REQUEST_WINDOW_LIMIT,
    _BACKGROUND_WINDOW_LIMIT,
)
_RETRY_STATUS_COUNTER = _RetryStatusCounter()


class _DefaultTimeoutHTTPAdapter(HTTPAdapter):  # type: ignore[misc]
    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: float | tuple[float, float] | None = None,
        verify: bool | str = True,
        cert: str | tuple[str, str] | None = None,
        proxies: Mapping[str, str] | None = None,
    ) -> Response:
        _REQUEST_LIMITER.wait(
            request_cancellation(), background=is_background_request(),
        )
        response = cast(
            Response,
            super().send(
                request,
                stream=stream,
                timeout=_ALPACA_REQUEST_TIMEOUT if timeout is None else timeout,
                verify=verify,
                cert=cert,
                proxies=proxies,
            ),
        )
        if response.status_code in DEFAULT_RETRY_EXCEPTION_CODES:
            count = _RETRY_STATUS_COUNTER.record()
            _LOGGER.warning(
                "Alpaca returned HTTP %d; alpaca-py waits and retries unless its "
                "retry limit is exhausted (%d retryable responses this session).",
                response.status_code,
                count,
            )
        return response


def _create_stock_historical_data_client(
    api_key_id: str,
    api_secret: str,
) -> _MarketDataClient:
    client = StockHistoricalDataClient(api_key_id, api_secret)
    session = cast(Session, client._session)
    session.mount("https://", _DefaultTimeoutHTTPAdapter())
    session.mount("http://", _DefaultTimeoutHTTPAdapter())
    return cast(_MarketDataClient, client)


def _close_client_session(client: _MarketDataClient) -> None:
    session = getattr(client, "_session", None)
    if session is not None:
        session.close()


class AlpacaProvider(DataProvider):
    def __init__(
        self,
        api_key_id: str,
        api_secret: str,
        feed: MarketDataFeed,
        client: _MarketDataClient | None = None,
        *,
        display_name: str = "Alpaca",
    ) -> None:
        # The connection's name, for the neutral errors this provider raises.
        self._display_name = display_name
        self._configured_feed = feed
        self._snapshot_feed = DataFeed(feed.value)
        self._bar_feed = (
            DataFeed.SIP if feed == MarketDataFeed.DELAYED_SIP else self._snapshot_feed
        )
        # requests.Session is not thread-safe, so callers borrow an idle SDK
        # client one at a time. The factory closure keeps credentials out of
        # instance attributes.
        self._injected_client: _MarketDataClient | None = client
        self._create_client: Callable[[], _MarketDataClient] = (
            lambda: _create_stock_historical_data_client(api_key_id, api_secret)
        )
        self._pool_lock = threading.Lock()
        self._idle_clients: list[_MarketDataClient] = []
        self._pool_generation = 0

    def close(self) -> None:
        with self._pool_lock:
            to_close = self._drain_idle_clients_locked()
        for client in to_close:
            _close_client_session(client)

    def _drain_idle_clients_locked(self) -> list[_MarketDataClient]:
        clients = self._idle_clients
        self._idle_clients = []
        self._pool_generation += 1
        return clients

    @contextmanager
    def _borrow_client(self) -> Iterator[_MarketDataClient]:
        if self._injected_client is not None:
            yield self._injected_client
            return
        with self._pool_lock:
            generation = self._pool_generation
            client = self._idle_clients.pop() if self._idle_clients else None
        if client is None:
            client = self._create_client()
        keep = False
        flush = False
        try:
            yield client
            keep = True
        except _REUSABLE_CLIENT_ERRORS:
            keep = True
            raise
        except _POOL_FLUSH_ERRORS:
            flush = True
            raise
        finally:
            to_close: list[_MarketDataClient] = []
            with self._pool_lock:
                if flush:
                    to_close.append(client)
                    if generation == self._pool_generation:
                        to_close.extend(self._drain_idle_clients_locked())
                elif (
                    keep
                    and generation == self._pool_generation
                    and len(self._idle_clients) < _MAX_IDLE_CLIENTS
                ):
                    self._idle_clients.append(client)
                else:
                    to_close.append(client)
            for stale in to_close:
                _close_client_session(stale)

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        alpaca_timeframe = _TIMEFRAME_MAP.get(timeframe)
        if alpaca_timeframe is None:
            raise UnsupportedTimeframeError(
                f"AlpacaProvider does not support {timeframe!r} natively. "
                f"Native timeframes: {self.native_timeframes()}"
            )

        normalized = symbol.strip().upper()
        request = StockBarsRequest(
            symbol_or_symbols=normalized,
            timeframe=alpaca_timeframe,
            start=start,
            end=end,
            adjustment=Adjustment.SPLIT,
            feed=self._bar_feed,
        )
        try:
            with self._borrow_client() as client:
                response = client.get_stock_bars(request)
        except _REQUEST_ERRORS as exc:
            _raise_request_error(exc, self._configured_feed, self._display_name)
        alpaca_bars = response.data.get(normalized, [])
        if timeframe.is_intraday:
            alpaca_bars = [
                bar for bar in alpaca_bars if _is_regular_session(bar.timestamp)
            ]
        return sorted((_to_bar(bar) for bar in alpaca_bars), key=lambda bar: bar.timestamp)

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        normalized = _unique_symbols(symbols)
        if not normalized:
            return {}
        snapshots = self._fetch_alpaca_snapshots(normalized)
        result: dict[str, MarketSnapshot] = {}
        for symbol in normalized:
            snapshot = snapshots.get(symbol)
            if snapshot is None:
                continue
            converted = _to_market_snapshot(symbol, snapshot)
            if converted is not None:
                result[symbol] = converted
        return result

    def check_connection(self) -> None:
        if self.fetch_level1("SPY") is None:
            raise MissingMarketDataSnapshotError()

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        normalized = symbol.strip().upper()
        if not normalized:
            return None
        snapshot = self._fetch_alpaca_snapshots([normalized]).get(normalized)
        if snapshot is None:
            return None
        return _to_level1_quote(normalized, snapshot)

    def latest_history_end(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime:
        if self._configured_feed == MarketDataFeed.DELAYED_SIP:
            return end - _DELAYED_SIP_SAFE_LAG
        return end

    def history_page_span(self, timeframe: Timeframe) -> timedelta | None:
        return _INTRADAY_HISTORY_PAGE_SPANS.get(timeframe)

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN1,
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]

    def _fetch_alpaca_snapshots(
        self,
        symbols: list[str],
    ) -> Mapping[str, _AlpacaSnapshot]:
        request = StockSnapshotRequest(
            symbol_or_symbols=symbols,
            feed=self._snapshot_feed,
        )
        try:
            with self._borrow_client() as client:
                return client.get_stock_snapshot(request)
        except _REQUEST_ERRORS as exc:
            _raise_request_error(exc, self._configured_feed, self._display_name)


def _raise_request_error(
    error: Exception,
    feed: MarketDataFeed,
    display_name: str,
) -> Never:
    # Translates the library's failure into SimpleChart's neutral errors;
    # anything else is re-raised unchanged.
    if isinstance(error, InvalidHeader):
        raise ProviderCredentialsMalformedError(display_name) from error
    if isinstance(error, RequestsConnectionError | Timeout):
        raise ProviderUnreachableError(display_name) from error
    if isinstance(error, APIError):
        if _subscription_rejected(error):
            raise _entitlement_error(feed, display_name) from error
        status = http_status(error)
        if status in (401, 403):
            raise ProviderCredentialsRejectedError(display_name) from error
        if status == 429:
            raise ProviderRateLimitedError(display_name) from error
    raise error


def _subscription_rejected(error: APIError) -> bool:
    # APIError.code parses the response body, which need not be JSON.
    try:
        return bool(error.code == _SIP_ENTITLEMENT_ERROR_CODE)
    except (ValueError, KeyError, TypeError):
        return False


def _entitlement_error(
    feed: MarketDataFeed,
    display_name: str,
) -> MarketDataEntitlementError:
    if feed == MarketDataFeed.DELAYED_SIP:
        return MarketDataEntitlementError(
            "Alpaca rejected the delayed SIP request as too recent. "
            "Try the request again; if the problem persists, select IEX "
            "or check the market-data plan on the Alpaca account."
        )
    if feed == MarketDataFeed.SIP:
        return MarketDataEntitlementError(
            "Alpaca rejected real-time SIP data for this account. "
            "Select 15-minute delayed SIP or IEX, or add a real-time "
            "SIP subscription to the Alpaca account."
        )
    return MarketDataEntitlementError(
        f"Your {display_name} plan doesn't include this data."
    )


def _to_bar(bar: _AlpacaBar) -> Bar:
    values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Alpaca returned a bar with non-finite OHLCV data.")
    if bar.vwap is not None and not math.isfinite(bar.vwap):
        raise ValueError("Alpaca returned a bar with non-finite VWAP data.")
    if bar.timestamp.tzinfo is None:
        raise ValueError("Alpaca returned a bar with a timezone-naive timestamp.")
    return Bar(
        timestamp=bar.timestamp.astimezone(UTC),
        open=float(bar.open),
        high=float(bar.high),
        low=float(bar.low),
        close=float(bar.close),
        volume=int(bar.volume),
        vwap=None if bar.vwap is None else float(bar.vwap),
    )


def _to_market_snapshot(
    symbol: str,
    snapshot: _AlpacaSnapshot,
) -> MarketSnapshot | None:
    last_price, timestamp = _last_price_and_timestamp(snapshot)
    previous_close = _bar_close(snapshot.previous_daily_bar)
    if last_price is None and previous_close is None:
        return None
    change, change_percent = _change_fields(last_price, previous_close)
    return MarketSnapshot(
        symbol=symbol,
        last_price=last_price,
        change=change,
        change_percent=change_percent,
        previous_close=previous_close,
        timestamp=timestamp,
    )


def _to_level1_quote(
    symbol: str,
    snapshot: _AlpacaSnapshot,
) -> Level1Quote | None:
    if (
        snapshot.latest_trade is None
        and snapshot.latest_quote is None
        and snapshot.daily_bar is None
        and snapshot.previous_daily_bar is None
    ):
        return None
    last_price, _timestamp = _last_price_and_timestamp(snapshot)
    previous_close = _bar_close(snapshot.previous_daily_bar)
    change, change_percent = _change_fields(last_price, previous_close)
    latest_quote = snapshot.latest_quote
    daily_bar = snapshot.daily_bar
    return Level1Quote(
        symbol=symbol,
        company_name=None,
        last_price=last_price,
        change=change,
        change_percent=change_percent,
        bid=None if latest_quote is None else float(latest_quote.bid_price),
        bid_size=None if latest_quote is None else int(latest_quote.bid_size),
        ask=None if latest_quote is None else float(latest_quote.ask_price),
        ask_size=None if latest_quote is None else int(latest_quote.ask_size),
        open=None if daily_bar is None else float(daily_bar.open),
        high=None if daily_bar is None else float(daily_bar.high),
        low=None if daily_bar is None else float(daily_bar.low),
        volume=None if daily_bar is None else int(daily_bar.volume),
        previous_close=previous_close,
    )


def _last_price_and_timestamp(
    snapshot: _AlpacaSnapshot,
) -> tuple[float | None, datetime | None]:
    if snapshot.latest_trade is not None:
        return (
            float(snapshot.latest_trade.price),
            snapshot.latest_trade.timestamp.astimezone(UTC),
        )
    if snapshot.daily_bar is not None:
        return (
            float(snapshot.daily_bar.close),
            snapshot.daily_bar.timestamp.astimezone(UTC),
        )
    return None, None


def _bar_close(bar: _AlpacaBar | None) -> float | None:
    return None if bar is None else float(bar.close)
