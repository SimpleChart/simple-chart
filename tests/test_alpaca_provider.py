import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.common.exceptions import APIError
from alpaca.common import rest as alpaca_rest
from requests import PreparedRequest, Response, Session  # type: ignore[import-untyped]
from requests.adapters import HTTPAdapter  # type: ignore[import-untyped]
from requests.exceptions import (  # type: ignore[import-untyped]
    ConnectionError as RequestsConnectionError,
    Timeout,
)

from data.models import Timeframe
from providers.alpaca import implementation as alpaca_provider
from providers.alpaca.implementation import (
    AlpacaProvider,
    _create_stock_historical_data_client,
)
from data.provider.base import (
    MarketDataEntitlementError,
    ProviderUnreachableError,
    RequestCancelledError,
    UnsupportedTimeframeError,
    background_request_order_scope,
    background_requests,
    cancellable_requests,
)
from providers.alpaca import MarketDataFeed


@dataclass
class _FakeBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None


@dataclass
class _FakeTrade:
    timestamp: datetime
    price: float


@dataclass
class _FakeQuote:
    bid_price: float
    bid_size: float
    ask_price: float
    ask_size: float


@dataclass
class _FakeSnapshot:
    latest_trade: _FakeTrade | None
    latest_quote: _FakeQuote | None
    daily_bar: _FakeBar | None
    previous_daily_bar: _FakeBar | None


@dataclass
class _FakeBarSet:
    data: dict[str, list[_FakeBar]]


class _FakeClient:
    def __init__(
        self,
        bars: dict[str, list[_FakeBar]] | None = None,
        snapshots: dict[str, _FakeSnapshot] | None = None,
    ) -> None:
        self.bars = {} if bars is None else bars
        self.snapshots = {} if snapshots is None else snapshots
        self.bar_requests: list[StockBarsRequest] = []
        self.snapshot_requests: list[StockSnapshotRequest] = []

    def get_stock_bars(self, request_params: StockBarsRequest) -> _FakeBarSet:
        self.bar_requests.append(request_params)
        return _FakeBarSet(self.bars)

    def get_stock_snapshot(
        self,
        request_params: StockSnapshotRequest,
    ) -> dict[str, _FakeSnapshot]:
        self.snapshot_requests.append(request_params)
        return self.snapshots


class _EntitlementErrorClient(_FakeClient):
    def get_stock_bars(self, request_params: StockBarsRequest) -> _FakeBarSet:
        raise APIError(  # type: ignore[no-untyped-call]
            '{"code":40310000,"message":"market data access denied"}'
        )

    def get_stock_snapshot(
        self,
        request_params: StockSnapshotRequest,
    ) -> dict[str, _FakeSnapshot]:
        raise APIError(  # type: ignore[no-untyped-call]
            '{"code":40310000,"message":"market data access denied"}'
        )


class _NonEntitlementErrorClient(_FakeClient):
    def get_stock_snapshot(
        self,
        request_params: StockSnapshotRequest,
    ) -> dict[str, _FakeSnapshot]:
        raise APIError(  # type: ignore[no-untyped-call]
            '{"code":40010001,"message":"subscription does not permit this request"}'
        )


def test_production_alpaca_transport_supplies_default_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[object] = []

    def record_send(
        _adapter: HTTPAdapter,
        _request: PreparedRequest,
        stream: bool = False,
        timeout: object = None,
        verify: bool | str = True,
        cert: str | tuple[str, str] | None = None,
        proxies: dict[str, str] | None = None,
    ) -> Response:
        observed_timeouts.append(timeout)
        return Response()

    monkeypatch.setattr(HTTPAdapter, "send", record_send)
    client = _create_stock_historical_data_client("key", "secret")
    session = cast(Session, cast(Any, client)._session)
    adapter = session.get_adapter("https://data.alpaca.markets/v2/stocks/bars")
    request = PreparedRequest()
    request.prepare(
        method="GET",
        url="https://data.alpaca.markets/v2/stocks/bars",
    )

    adapter.send(request)
    adapter.send(request, timeout=2.0)

    assert observed_timeouts == [(5.0, 8.0), 2.0]


def test_fetch_bars_maps_request_and_filters_extended_hours() -> None:
    regular_later = _FakeBar(
        datetime(2026, 1, 5, 15, 30, tzinfo=UTC),
        101.0,
        103.0,
        100.0,
        102.0,
        1_200.0,
        101.5,
    )
    regular_open = _FakeBar(
        datetime(2026, 1, 5, 14, 30, tzinfo=UTC),
        100.0,
        102.0,
        99.0,
        101.0,
        1_000.0,
        100.5,
    )
    premarket = _FakeBar(
        datetime(2026, 1, 5, 13, 0, tzinfo=UTC),
        98.0,
        100.0,
        97.0,
        99.0,
        500.0,
    )
    client = _FakeClient(
        bars={"SPY": [regular_later, premarket, regular_open]}
    )
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.SIP,
        client,
    )
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    bars = provider.fetch_bars(" spy ", Timeframe.MIN5, start, end)

    assert [bar.timestamp for bar in bars] == [
        regular_open.timestamp,
        regular_later.timestamp,
    ]
    assert bars[0].volume == 1_000
    assert bars[0].vwap == pytest.approx(100.5)
    request = client.bar_requests[0]
    assert request.symbol_or_symbols == "SPY"
    assert str(request.timeframe) == "5Min"
    assert request.adjustment == Adjustment.SPLIT
    assert request.feed == DataFeed.SIP


def test_fetch_bars_keeps_daily_data_outside_intraday_filter() -> None:
    daily = _FakeBar(
        datetime(2026, 1, 5, 5, 0, tzinfo=UTC),
        100.0,
        102.0,
        99.0,
        101.0,
        1_000.0,
    )
    client = _FakeClient(bars={"SPY": [daily]})
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)

    bars = provider.fetch_bars(
        "SPY",
        Timeframe.DAILY,
        datetime(2026, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 6, tzinfo=UTC),
    )

    assert len(bars) == 1
    assert str(client.bar_requests[0].timeframe) == "1Day"
    assert client.bar_requests[0].feed == DataFeed.IEX


def test_delayed_sip_maps_feed_and_delays_latest_history_end() -> None:
    client = _FakeClient()
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.DELAYED_SIP,
        client,
    )
    now = datetime(2026, 1, 5, 20, 0, tzinfo=UTC)

    provider.fetch_bars(
        "SPY",
        Timeframe.DAILY,
        datetime(2026, 1, 1, tzinfo=UTC),
        now,
    )

    assert client.bar_requests[0].feed == DataFeed.SIP
    assert provider.latest_history_end(Timeframe.DAILY, now) == datetime(
        2026, 1, 5, 19, 44, tzinfo=UTC
    )


def test_delayed_sip_uses_delayed_feed_for_snapshots() -> None:
    client = _FakeClient(snapshots={"SPY": _snapshot()})
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.DELAYED_SIP,
        client,
    )

    provider.fetch_level1("SPY")

    assert client.snapshot_requests[0].feed == DataFeed.DELAYED_SIP


def test_realtime_sip_entitlement_error_is_actionable() -> None:
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.SIP,
        _EntitlementErrorClient(),
    )

    with pytest.raises(
        MarketDataEntitlementError,
        match="15-minute delayed SIP or IEX",
    ):
        provider.fetch_level1("SPY")


def test_non_entitlement_code_is_not_classified_by_message_text() -> None:
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.SIP,
        _NonEntitlementErrorClient(),
    )

    with pytest.raises(APIError) as captured:
        provider.fetch_level1("SPY")

    assert captured.value.code == 40010001


def test_fetch_bars_rejects_synthesized_timeframe() -> None:
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.IEX,
        _FakeClient(),
    )

    with pytest.raises(UnsupportedTimeframeError, match="does not support"):
        provider.fetch_bars(
            "SPY",
            Timeframe.MIN39,
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 2, tzinfo=UTC),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("open", float("nan")),
        ("high", float("inf")),
        ("vwap", float("nan")),
    ],
)
def test_fetch_bars_rejects_non_finite_values(field: str, value: float) -> None:
    bar = _FakeBar(
        datetime(2026, 1, 5, 14, 30, tzinfo=UTC),
        100.0,
        102.0,
        99.0,
        101.0,
        1_000.0,
        100.5,
    )
    setattr(bar, field, value)
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.IEX,
        _FakeClient(bars={"SPY": [bar]}),
    )

    with pytest.raises(ValueError, match="non-finite"):
        provider.fetch_bars(
            "SPY",
            Timeframe.MIN5,
            datetime(2026, 1, 5, tzinfo=UTC),
            datetime(2026, 1, 6, tzinfo=UTC),
        )


def test_fetch_bars_rejects_timezone_naive_timestamp() -> None:
    bar = _FakeBar(
        datetime(2026, 1, 5, 14, 30),
        100.0,
        102.0,
        99.0,
        101.0,
        1_000.0,
    )
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.IEX,
        _FakeClient(bars={"SPY": [bar]}),
    )

    with pytest.raises(ValueError, match="timezone-naive"):
        provider.fetch_bars(
            "SPY",
            Timeframe.DAILY,
            datetime(2026, 1, 5, tzinfo=UTC),
            datetime(2026, 1, 6, tzinfo=UTC),
        )


def test_fetch_snapshots_normalizes_symbols_and_maps_change() -> None:
    snapshot = _snapshot()
    client = _FakeClient(snapshots={"SPY": snapshot})
    provider = AlpacaProvider("key", "secret", MarketDataFeed.SIP, client)

    snapshots = provider.fetch_snapshots([" spy ", "SPY", "", "missing"])

    assert list(snapshots) == ["SPY"]
    converted = snapshots["SPY"]
    assert converted.last_price == pytest.approx(110.0)
    assert converted.previous_close == pytest.approx(100.0)
    assert converted.change == pytest.approx(10.0)
    assert converted.change_percent == pytest.approx(10.0)
    assert converted.timestamp == datetime(2026, 1, 5, 20, 0, tzinfo=UTC)
    request = client.snapshot_requests[0]
    assert request.symbol_or_symbols == ["SPY", "MISSING"]
    assert request.feed == DataFeed.SIP


def test_fetch_snapshots_skips_snapshot_without_price_data() -> None:
    empty = _FakeSnapshot(None, None, None, None)
    client = _FakeClient(snapshots={"SPY": empty})
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)

    assert provider.fetch_snapshots(["SPY"]) == {}


def test_fetch_snapshots_avoids_request_for_empty_symbols() -> None:
    client = _FakeClient()
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)

    assert provider.fetch_snapshots([" "]) == {}
    assert client.snapshot_requests == []


def test_fetch_level1_maps_snapshot_fields() -> None:
    client = _FakeClient(snapshots={"SPY": _snapshot()})
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)

    quote = provider.fetch_level1(" spy ")

    assert quote is not None
    assert quote.symbol == "SPY"
    assert quote.company_name is None
    assert quote.last_price == pytest.approx(110.0)
    assert quote.change_percent == pytest.approx(10.0)
    assert quote.bid == pytest.approx(109.9)
    assert quote.bid_size == 8
    assert quote.ask == pytest.approx(110.1)
    assert quote.ask_size == 12
    assert quote.open == pytest.approx(103.0)
    assert quote.high == pytest.approx(111.0)
    assert quote.low == pytest.approx(102.0)
    assert quote.volume == 2_500
    assert quote.previous_close == pytest.approx(100.0)


def test_fetch_level1_returns_none_for_missing_symbol() -> None:
    provider = AlpacaProvider(
        "key",
        "secret",
        MarketDataFeed.IEX,
        _FakeClient(),
    )

    assert provider.fetch_level1("") is None
    assert provider.fetch_level1("SPY") is None


def test_fetch_level1_returns_none_for_empty_snapshot() -> None:
    client = _FakeClient(
        snapshots={"SPY": _FakeSnapshot(None, None, None, None)}
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)

    assert provider.fetch_level1("SPY") is None


def _snapshot() -> _FakeSnapshot:
    return _FakeSnapshot(
        latest_trade=_FakeTrade(
            datetime(2026, 1, 5, 20, 0, tzinfo=UTC),
            110.0,
        ),
        latest_quote=_FakeQuote(109.9, 8.0, 110.1, 12.0),
        daily_bar=_FakeBar(
            datetime(2026, 1, 5, 14, 30, tzinfo=UTC),
            103.0,
            111.0,
            102.0,
            110.0,
            2_500.0,
        ),
        previous_daily_bar=_FakeBar(
            datetime(2026, 1, 2, 14, 30, tzinfo=UTC),
            99.0,
            101.0,
            98.0,
            100.0,
            2_000.0,
        ),
    )


def test_history_page_span_chunks_intraday_history_only() -> None:
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, _FakeClient())

    assert provider.history_page_span(Timeframe.MIN1) == timedelta(days=30)
    assert provider.history_page_span(Timeframe.MIN5) == timedelta(days=60)
    assert provider.history_page_span(Timeframe.MIN15) == timedelta(days=180)
    assert provider.history_page_span(Timeframe.MIN30) == timedelta(days=365)
    assert provider.history_page_span(Timeframe.DAILY) is None
    assert provider.history_page_span(Timeframe.WEEKLY) is None


class _FakeSession:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _PooledFakeClient(_FakeClient):
    def __init__(
        self,
        *,
        on_bars: Callable[[], None] | None = None,
        on_snapshot: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(snapshots={"SPY": _snapshot()})
        self._session = _FakeSession()
        self._on_bars = on_bars
        self._on_snapshot = on_snapshot

    def get_stock_bars(self, request_params: StockBarsRequest) -> _FakeBarSet:
        if self._on_bars is not None:
            self._on_bars()
        return super().get_stock_bars(request_params)

    def get_stock_snapshot(
        self,
        request_params: StockSnapshotRequest,
    ) -> dict[str, _FakeSnapshot]:
        if self._on_snapshot is not None:
            self._on_snapshot()
        return super().get_stock_snapshot(request_params)


def test_close_drains_idle_clients_and_retires_borrowed_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    borrowed, idle = _PooledFakeClient(), _PooledFakeClient()
    clients = iter((borrowed, idle))

    def create_client(_key: str, _secret: str) -> _PooledFakeClient:
        return next(clients)

    monkeypatch.setattr(alpaca_provider, "_create_stock_historical_data_client", create_client)
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    with provider._borrow_client():
        with provider._borrow_client():
            pass
        provider.close()
        assert idle._session.closed
        assert not borrowed._session.closed
    assert borrowed._session.closed
    assert provider._idle_clients == []


def test_production_client_is_created_lazily_and_reused_across_threads_lifo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_PooledFakeClient] = []
    first_in_flight = threading.Event()
    second_in_flight = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()
    stage = [0]

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        index = len(created)

        def on_bars() -> None:
            if stage[0] == 1:
                if index == 0:
                    first_in_flight.set()
                    assert release_first.wait(timeout=2.0)
                elif index == 1:
                    second_in_flight.set()
                    assert release_second.wait(timeout=2.0)

        client = _PooledFakeClient(on_bars=on_bars)
        created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    assert created == []
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    worker = threading.Thread(
        target=provider.fetch_bars,
        args=("SPY", Timeframe.MIN5, start, end),
    )
    worker.start()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    provider.fetch_level1("SPY")

    assert len(created) == 1
    assert len(created[0].bar_requests) == 2
    assert len(created[0].snapshot_requests) == 1

    stage[0] = 1
    t1 = threading.Thread(
        target=provider.fetch_bars,
        args=("SPY", Timeframe.MIN5, start, end),
    )
    t2 = threading.Thread(
        target=provider.fetch_bars,
        args=("SPY", Timeframe.MIN5, start, end),
    )
    t1.start()
    assert first_in_flight.wait(timeout=2.0)
    t2.start()
    assert second_in_flight.wait(timeout=2.0)
    release_first.set()
    t1.join(timeout=2.0)
    assert not t1.is_alive()
    release_second.set()
    t2.join(timeout=2.0)
    assert not t2.is_alive()

    assert len(created) == 2
    stage[0] = 2
    before_second = len(created[1].bar_requests)
    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(created[1].bar_requests) == before_second + 1


def test_concurrent_requests_get_separate_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_PooledFakeClient] = []
    barrier = threading.Barrier(2)
    active_ids: set[int] = set()
    lock = threading.Lock()
    overlapping = [False]

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        client = _PooledFakeClient()

        def on_bars() -> None:
            client_id = id(client)
            with lock:
                assert client_id not in active_ids
                active_ids.add(client_id)
                if len(active_ids) == 2:
                    overlapping[0] = True
            try:
                barrier.wait(timeout=2.0)
            finally:
                with lock:
                    active_ids.remove(client_id)

        client._on_bars = on_bars
        created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    threads = [
        threading.Thread(
            target=provider.fetch_bars,
            args=("SPY", Timeframe.MIN5, start, end),
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)
        assert not thread.is_alive()

    assert overlapping[0]
    assert len(created) == 2
    assert len(provider._idle_clients) == 2


def test_idle_pool_cap_closes_extra_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_PooledFakeClient] = []
    lock = threading.Lock()
    count = alpaca_provider._MAX_IDLE_CLIENTS + 1
    barrier = threading.Barrier(count)

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        def wait_for_all() -> None:
            barrier.wait(timeout=2.0)

        client = _PooledFakeClient(on_bars=wait_for_all)
        with lock:
            created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    threads = [
        threading.Thread(
            target=provider.fetch_bars,
            args=("SPY", Timeframe.MIN5, start, end),
        )
        for _ in range(count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)
        assert not thread.is_alive()

    assert len(created) == count
    assert len(provider._idle_clients) == alpaca_provider._MAX_IDLE_CLIENTS
    closed = [client for client in created if client._session.closed]
    kept = [client for client in created if not client._session.closed]
    assert len(closed) == 1
    assert len(kept) == alpaca_provider._MAX_IDLE_CLIENTS
    assert closed[0] not in provider._idle_clients

    for client in kept:
        client._on_bars = None
    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(created) == count


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (RequestsConnectionError("connection reset"), ProviderUnreachableError),
        (Timeout("read timed out"), ProviderUnreachableError),
        (RuntimeError("unexpected failure"), RuntimeError),
    ],
)
def test_transport_and_unexpected_errors_close_and_drop_client(
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception,
    expected: type[Exception],
) -> None:
    created: list[_PooledFakeClient] = []

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        should_fail = not created

        def on_bars() -> None:
            if should_fail:
                raise raised

        client = _PooledFakeClient(on_bars=on_bars)
        created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    with pytest.raises(expected):
        provider.fetch_bars("SPY", Timeframe.MIN5, start, end)

    assert len(created) == 1
    assert created[0]._session.closed
    assert provider._idle_clients == []

    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(created) == 2
    assert not created[1]._session.closed
    assert provider._idle_clients == [created[1]]


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (APIError('{"code":40010001,"message":"bad request"}'), APIError),  # type: ignore[no-untyped-call]
        (RequestCancelledError(), RequestCancelledError),
    ],
)
def test_api_error_and_cancelled_request_return_client_to_pool(
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception,
    expected: type[Exception],
) -> None:
    created: list[_PooledFakeClient] = []
    fail_next = [True]

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        def on_bars() -> None:
            if fail_next[0]:
                fail_next[0] = False
                raise raised

        client = _PooledFakeClient(on_bars=on_bars)
        created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    with pytest.raises(expected):
        provider.fetch_bars("SPY", Timeframe.MIN5, start, end)

    assert len(created) == 1
    assert not created[0]._session.closed
    assert provider._idle_clients == [created[0]]

    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(created) == 1
    assert len(created[0].bar_requests) == 1


@pytest.mark.parametrize(
    "raised",
    [
        RequestsConnectionError("connection reset"),
        Timeout("read timed out"),
    ],
)
def test_connection_error_or_timeout_closes_active_and_all_idle_clients_outside_lock(
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception,
) -> None:
    created: list[_PooledFakeClient] = []
    created_lock = threading.Lock()
    barrier = threading.Barrier(3)
    fail_first = [False]
    lock_states_during_close: list[bool] = []
    provider_ref: list[AlpacaProvider] = []

    class LockCheckingSession(_FakeSession):
        def close(self) -> None:
            lock_states_during_close.append(provider_ref[0]._pool_lock.locked())
            super().close()

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        with created_lock:
            index = len(created)

            def on_bars() -> None:
                if not fail_first[0]:
                    barrier.wait(timeout=2.0)
                elif index == 2:
                    raise raised

            client = _PooledFakeClient(on_bars=on_bars)
            client._session = LockCheckingSession()
            created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    provider_ref.append(provider)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    # Populate three pooled clients concurrently so all three sit idle.
    threads = [
        threading.Thread(
            target=provider.fetch_bars,
            args=("SPY", Timeframe.MIN5, start, end),
        )
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)
        assert not thread.is_alive()
    assert len(created) == 3
    assert len(provider._idle_clients) == 3

    # Put client[2] at the top of the LIFO stack so the next borrow uses it.
    provider._idle_clients = [created[0], created[1], created[2]]
    fail_first[0] = True
    with pytest.raises(ProviderUnreachableError):
        provider.fetch_bars("SPY", Timeframe.MIN5, start, end)

    assert provider._idle_clients == []
    assert all(client._session.closed for client in created)
    assert lock_states_during_close == [False, False, False]


@pytest.mark.parametrize(
    ("second_error", "expected_error"),
    [
        (None, None),
        (RequestCancelledError(), RequestCancelledError),
        (APIError('{"code":40010001,"message":"bad request"}'), APIError),  # type: ignore[no-untyped-call]
    ],
)
def test_client_borrowed_before_flush_is_closed_even_on_success_cancel_or_api_error(
    monkeypatch: pytest.MonkeyPatch,
    second_error: Exception | None,
    expected_error: type[Exception] | None,
) -> None:
    created: list[_PooledFakeClient] = []
    created_lock = threading.Lock()
    both_borrowed = threading.Barrier(2)
    flush_done = threading.Event()

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        with created_lock:
            index = len(created)

            def on_bars() -> None:
                both_borrowed.wait(timeout=2.0)
                if index == 0:
                    raise Timeout("read timed out")
                assert flush_done.wait(timeout=2.0)
                if second_error is not None:
                    raise second_error

            client = _PooledFakeClient(on_bars=on_bars)
            created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)
    first_errors: list[Exception] = []
    second_errors: list[Exception] = []

    def run_first() -> None:
        try:
            provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
        except Exception as exc:
            first_errors.append(exc)
        finally:
            flush_done.set()

    def run_second() -> None:
        try:
            provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
        except Exception as exc:
            second_errors.append(exc)

    t1 = threading.Thread(target=run_first)
    t2 = threading.Thread(target=run_second)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert not t1.is_alive() and not t2.is_alive()

    assert len(created) == 2
    assert len(first_errors) == 1 and isinstance(first_errors[0], ProviderUnreachableError)
    if expected_error is None:
        assert second_errors == []
    else:
        assert len(second_errors) == 1 and isinstance(second_errors[0], expected_error)
    assert created[0]._session.closed
    assert created[1]._session.closed
    assert provider._idle_clients == []


def test_late_timeout_from_older_generation_closes_only_its_own_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_PooledFakeClient] = []
    created_lock = threading.Lock()
    both_old_borrowed = threading.Barrier(2)
    release_late_timeout = threading.Event()
    flush_done = threading.Event()

    def create_client(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        with created_lock:
            index = len(created)

            def on_bars() -> None:
                if index == 0:
                    both_old_borrowed.wait(timeout=2.0)
                    assert release_late_timeout.wait(timeout=2.0)
                    raise Timeout("late timeout from older generation")
                if index == 1:
                    both_old_borrowed.wait(timeout=2.0)
                    raise RequestsConnectionError("network dropped")

            client = _PooledFakeClient(on_bars=on_bars)
            created.append(client)
        return client

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        create_client,
    )
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)
    late_errors: list[Exception] = []
    flush_errors: list[Exception] = []

    def run_late() -> None:
        try:
            provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
        except Exception as exc:
            late_errors.append(exc)

    def run_flush() -> None:
        try:
            provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
        except Exception as exc:
            flush_errors.append(exc)
        finally:
            flush_done.set()

    t_late = threading.Thread(target=run_late)
    t_flush = threading.Thread(target=run_flush)
    t_late.start()
    t_flush.start()
    assert flush_done.wait(timeout=2.0)
    t_flush.join(timeout=2.0)
    assert not t_flush.is_alive()
    assert len(flush_errors) == 1 and isinstance(flush_errors[0], ProviderUnreachableError)

    # A fresh request after the network returns creates a healthy gen-1 client.
    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(created) == 3
    fresh_client = created[2]
    assert provider._idle_clients == [fresh_client]
    assert not fresh_client._session.closed
    gen_after_recovery = provider._pool_generation

    # Now the older gen-0 client finishes with a late timeout.
    release_late_timeout.set()
    t_late.join(timeout=2.0)
    assert not t_late.is_alive()

    assert len(late_errors) == 1 and isinstance(late_errors[0], ProviderUnreachableError)
    assert created[0]._session.closed
    assert created[1]._session.closed
    assert not fresh_client._session.closed
    assert provider._idle_clients == [fresh_client]
    assert provider._pool_generation == gen_after_recovery


def test_injected_client_bypasses_pool_and_is_never_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_create(api_key_id: str, api_secret: str) -> _PooledFakeClient:
        raise AssertionError("injected client must bypass the pool factory")

    monkeypatch.setattr(
        alpaca_provider,
        "_create_stock_historical_data_client",
        unexpected_create,
    )
    error_to_raise: list[Exception | None] = [None]

    def on_bars() -> None:
        if error_to_raise[0] is not None:
            raise error_to_raise[0]

    client = _PooledFakeClient(on_bars=on_bars)
    provider = AlpacaProvider("key", "secret", MarketDataFeed.IEX, client)
    start = datetime(2026, 1, 5, tzinfo=UTC)
    end = datetime(2026, 1, 6, tzinfo=UTC)

    provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert len(client.bar_requests) == 1
    assert not client._session.closed
    assert provider._idle_clients == []

    error_to_raise[0] = RequestsConnectionError("connection reset")
    with pytest.raises(ProviderUnreachableError):
        provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert not client._session.closed
    assert provider._idle_clients == []

    error_to_raise[0] = RuntimeError("unexpected")
    with pytest.raises(RuntimeError):
        provider.fetch_bars("SPY", Timeframe.MIN5, start, end)
    assert not client._session.closed
    assert provider._idle_clients == []


def test_provider_state_does_not_expose_credential_values() -> None:
    provider = AlpacaProvider(
        "synthetic-key-id",
        "synthetic-secret-value",
        MarketDataFeed.IEX,
        _FakeClient(),
    )

    rendered = repr(provider) + repr(vars(provider))
    assert "synthetic-key-id" not in rendered
    assert "synthetic-secret-value" not in rendered


def test_provider_state_with_pooled_real_client_does_not_expose_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        response = _json_response(200, {"bars": {"SPY": []}, "next_page_token": None})
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(alpaca_provider, "_REQUEST_LIMITER", _unlimited())
    key_id = "synthetic-test-key-id-9999"
    secret_key = "synthetic-test-secret-value-9999"
    provider = AlpacaProvider(key_id, secret_key, MarketDataFeed.IEX)
    try:
        provider.fetch_bars(
            "SPY",
            Timeframe.MIN5,
            datetime(2026, 1, 5, tzinfo=UTC),
            datetime(2026, 1, 6, tzinfo=UTC),
        )
        assert len(provider._idle_clients) == 1
        assert isinstance(provider._idle_clients[0], StockHistoricalDataClient)
        rendered = repr(provider) + repr(vars(provider))
        assert key_id not in rendered
        assert secret_key not in rendered
    finally:
        for pooled in provider._idle_clients:
            alpaca_provider._close_client_session(pooled)


def _json_response(status: int, body: dict[str, object]) -> Response:
    response = Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    response.headers["Content-Type"] = "application/json"
    return response


def _raw_bar(timestamp: str, close: float) -> dict[str, object]:
    return {
        "t": timestamp, "o": close, "h": close, "l": close, "c": close,
        "v": 100, "n": 1, "vw": close,
    }


def test_every_sdk_http_attempt_is_spaced_and_retry_statuses_are_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    responses = [
        _json_response(429, {"message": "too many requests"}),
        _json_response(
            200,
            {"bars": {"SPY": [_raw_bar("2026-01-05T15:00:00Z", 1.0)]},
             "next_page_token": "page-2"},
        ),
        _json_response(504, {"message": "gateway timeout"}),
        _json_response(
            200,
            {"bars": {"SPY": [_raw_bar("2026-01-05T15:05:00Z", 2.0)]},
             "next_page_token": None},
        ),
    ]
    sent_urls: list[str] = []

    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        sent_urls.append(str(request.url))
        response = responses.pop(0)
        response.request = request
        return response

    spaced: list[int] = []
    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(getattr(alpaca_rest, "time"), "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        alpaca_provider,
        "_REQUEST_LIMITER",
        _RecordingSpacer(spaced),
    )
    monkeypatch.setattr(
        alpaca_provider,
        "_RETRY_STATUS_COUNTER",
        alpaca_provider._RetryStatusCounter(),
    )
    provider = AlpacaProvider(
        "synthetic-key-id",
        "synthetic-secret-value",
        MarketDataFeed.IEX,
    )

    with caplog.at_level(logging.WARNING, logger=alpaca_provider.__name__):
        bars = provider.fetch_bars(
            "SPY",
            Timeframe.MIN5,
            datetime(2026, 1, 5, tzinfo=UTC),
            datetime(2026, 1, 6, tzinfo=UTC),
        )

    assert [bar.close for bar in bars] == [1.0, 2.0]
    assert len(sent_urls) == 4
    assert len(spaced) == 4
    retry_messages = [record.getMessage() for record in caplog.records]
    assert len(retry_messages) == 2
    assert "HTTP 429" in retry_messages[0]
    assert "(1 retryable responses" in retry_messages[0]
    assert "HTTP 504" in retry_messages[1]
    assert "(2 retryable responses" in retry_messages[1]
    for message in retry_messages:
        assert "synthetic" not in message
        assert "http" not in message.replace("HTTP", "")
        assert "page-2" not in message


class _RecordingSpacer:
    def __init__(self, calls: list[int]) -> None:
        self._calls = calls

    def wait(
        self,
        cancellation: threading.Event | None = None,
        *,
        background: bool,
    ) -> None:
        self._calls.append(1)


def test_cancelled_background_request_sends_no_further_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = threading.Event()
    sent: list[str] = []

    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        sent.append(str(request.url))
        cancellation.set()  # the user leaves while the first page is in flight
        response = _json_response(
            200,
            {"bars": {"SPY": [_raw_bar("2026-01-05T15:00:00Z", 1.0)]},
             "next_page_token": "page-2" if len(sent) < 3 else None},
        )
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(
        alpaca_provider, "_REQUEST_LIMITER", _unlimited(),
    )
    provider = AlpacaProvider("synthetic-key-id", "synthetic-secret-value", MarketDataFeed.IEX)

    with background_requests(cancellation):
        with pytest.raises(RequestCancelledError):
            provider.fetch_bars(
                "SPY",
                Timeframe.MIN5,
                datetime(2026, 1, 5, tzinfo=UTC),
                datetime(2026, 1, 6, tzinfo=UTC),
            )

    assert len(sent) == 1


def test_cancellable_foreground_request_keeps_priority_and_stops_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    for _ in range(3):
        limiter.wait(background=False)  # only the 3-token background reserve remains
    cancellation = threading.Event()
    sent: list[str] = []

    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        sent.append(str(request.url))
        cancellation.set()
        response = _json_response(
            200,
            {"bars": {"SPY": [_raw_bar("2026-01-05T15:00:00Z", 1.0)]},
             "next_page_token": "page-2" if len(sent) < 3 else None},
        )
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(alpaca_provider, "_REQUEST_LIMITER", limiter)
    provider = AlpacaProvider("synthetic-key-id", "synthetic-secret-value", MarketDataFeed.IEX)

    with cancellable_requests(cancellation):
        with pytest.raises(RequestCancelledError):
            provider.fetch_bars(
                "SPY",
                Timeframe.MIN5,
                datetime(2026, 1, 5, tzinfo=UTC),
                datetime(2026, 1, 6, tzinfo=UTC),
            )

    assert len(sent) == 1
    assert fake.sleeps == []


def test_cancellation_during_sdk_retry_wait_sends_no_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancellation = threading.Event()
    sent: list[str] = []

    def send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        sent.append(str(request.url))
        response = _json_response(429, {"message": "too many requests"})
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(getattr(alpaca_rest, "time"), "sleep", lambda _seconds: cancellation.set())
    monkeypatch.setattr(
        alpaca_provider, "_REQUEST_LIMITER", _unlimited(),
    )
    monkeypatch.setattr(
        alpaca_provider, "_RETRY_STATUS_COUNTER", alpaca_provider._RetryStatusCounter(),
    )
    provider = AlpacaProvider("synthetic-key-id", "synthetic-secret-value", MarketDataFeed.IEX)

    with background_requests(cancellation):
        with pytest.raises(RequestCancelledError):
            provider.fetch_bars(
                "SPY",
                Timeframe.MIN5,
                datetime(2026, 1, 5, tzinfo=UTC),
                datetime(2026, 1, 6, tzinfo=UTC),
            )

    assert len(sent) == 1



def _unlimited() -> "alpaca_provider._RequestRateLimiter":
    return alpaca_provider._RequestRateLimiter(1.0, 1_000_000, 1_000_000)


class _FakeTime:
    """Fake monotonic clock; sleep advances it and records the requested delay."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        target = self.now + seconds
        while target - self.now < seconds:
            target = math.nextafter(target, math.inf)
        self.now = target


def _limiter(fake: _FakeTime) -> "alpaca_provider._RequestRateLimiter":
    return alpaca_provider._RequestRateLimiter(60.0, 6, 3, fake.clock, fake.sleep)


def test_limiter_admits_window_limit_then_waits_for_oldest_to_expire() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)

    for _ in range(6):
        limiter.wait(background=False)
    assert fake.sleeps == []
    limiter.wait(background=False)

    assert fake.sleeps == [pytest.approx(60.0)]


def test_long_idle_restores_full_window_capacity() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    for _ in range(6):
        limiter.wait(background=False)

    fake.now += 3600.0
    for _ in range(6):
        limiter.wait(background=False)
    assert fake.sleeps == []
    limiter.wait(background=False)

    assert fake.sleeps == [pytest.approx(60.0)]


def test_background_keeps_a_reserve_for_foreground_and_polls_until_expiry() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    limiter.wait(background=False)  # t = 1000.0
    fake.now += 1.0  # t = 1001.0
    for _ in range(2):
        limiter.wait(background=False)  # 3 admissions == background_limit; 3 left for foreground
    start = fake.now

    limiter.wait(threading.Event(), background=True)

    # Waits until the oldest admission (1000.0) ages out at 1060.0 across 50 ms polls.
    assert fake.now - start == pytest.approx(59.0)
    assert all(delay <= 0.05 + 1e-9 for delay in fake.sleeps)
    fake.sleeps.clear()
    for _ in range(3):
        limiter.wait(background=False)  # the foreground reserve is intact
    assert fake.sleeps == []


def test_background_is_not_admitted_while_foreground_waits() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    limiter._foreground_waiting = 1
    polls: list[float] = []

    def sleep(seconds: float) -> None:
        polls.append(seconds)
        fake.now += seconds
        if len(polls) == 2:
            limiter._foreground_waiting = 0

    limiter._sleep = sleep

    limiter.wait(threading.Event(), background=True)  # empty window, yet must wait for foreground

    assert len(polls) == 2


def test_cancelled_background_waiter_records_no_admission() -> None:
    fake = _FakeTime()
    cancellation = threading.Event()
    limiter = _limiter(fake)
    for _ in range(6):
        limiter.wait(background=False)

    def sleep(seconds: float) -> None:
        cancellation.set()
        fake.now += seconds

    limiter._sleep = sleep
    with pytest.raises(RequestCancelledError):
        limiter.wait(cancellation, background=True)

    assert len(limiter._admissions) == 6
    limiter._sleep = fake.sleep
    fake.now = 1060.0
    for _ in range(6):
        limiter.wait(background=False)  # cancelled caller took no slot in the next window
    assert fake.sleeps == []


def test_late_wakeups_share_one_window() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    limiter.wait(background=False)  # oldest at 1000.0
    fake.now += 1.0
    limiter.wait(background=False)  # second oldest at 1001.0
    fake.now += 1.0
    for _ in range(4):
        limiter.wait(background=False)  # remaining 4 at 1002.0
    admitted: list[float] = []
    nested = [False]

    def sleep(seconds: float) -> None:
        fake.now += seconds
        if not nested[0]:
            # While the first caller sleeps until 1060.0, a newer caller takes the
            # slot freed by the 1000.0 admission.
            nested[0] = True
            limiter.wait(background=False)
            admitted.append(fake.now)

    limiter._sleep = sleep
    limiter.wait(background=False)
    admitted.append(fake.now)

    assert admitted == [pytest.approx(1060.0), pytest.approx(1061.0)]


def test_no_sixty_second_window_exceeds_window_limit() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    admissions: list[float] = []
    bg_admissions: list[float] = []
    # Saturating mixed traffic with idle gaps, for five minutes.
    while fake.now < 1300.0:
        is_background = bool(len(admissions) % 3)
        limiter.wait(threading.Event() if is_background else None, background=is_background)
        admissions.append(fake.now)
        if is_background:
            bg_admissions.append(fake.now)
        if len(admissions) % 10 == 0:
            fake.now += 7.0
    for index, start in enumerate(admissions):
        in_window = [t for t in admissions[index:] if t < start + 60.0]
        assert len(in_window) <= 6
    for index, start in enumerate(bg_admissions):
        in_window = [t for t in bg_admissions[index:] if t < start + 60.0]
        assert len(in_window) <= 3


def test_production_limiter_stays_well_under_alpacas_minute_limit() -> None:
    assert alpaca_provider._REQUEST_WINDOW_SECONDS == 60.0
    assert alpaca_provider._REQUEST_WINDOW_LIMIT <= 190  # Alpaca allows 200 historical requests/minute
    assert alpaca_provider._BACKGROUND_WINDOW_LIMIT < alpaca_provider._REQUEST_WINDOW_LIMIT
    assert (
        alpaca_provider._REQUEST_WINDOW_LIMIT - alpaca_provider._BACKGROUND_WINDOW_LIMIT
        >= 40
    )


def _production_limiter(fake: _FakeTime) -> "alpaca_provider._RequestRateLimiter":
    return alpaca_provider._RequestRateLimiter(
        alpaca_provider._REQUEST_WINDOW_SECONDS,
        alpaca_provider._REQUEST_WINDOW_LIMIT,
        alpaca_provider._BACKGROUND_WINDOW_LIMIT,
        fake.clock,
        fake.sleep,
    )


def test_production_limiter_admits_190_foreground_requests_without_waiting() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)

    assert alpaca_provider._REQUEST_WINDOW_LIMIT == 190
    for _ in range(190):
        limiter.wait(background=False)
    assert fake.sleeps == []

    limiter.wait(background=False)
    assert fake.sleeps == [pytest.approx(alpaca_provider._REQUEST_WINDOW_SECONDS)]


def test_production_limiter_background_burst_stops_at_reserve_and_yields_to_foreground() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)
    fg_reserve = (
        alpaca_provider._REQUEST_WINDOW_LIMIT
        - alpaca_provider._BACKGROUND_WINDOW_LIMIT
    )

    assert alpaca_provider._BACKGROUND_WINDOW_LIMIT == 150
    assert fg_reserve == 40
    for _ in range(alpaca_provider._BACKGROUND_WINDOW_LIMIT):
        limiter.wait(threading.Event(), background=True)
    assert fake.sleeps == []

    # The 40-admission foreground reserve stays intact for immediate clicks.
    bg_cancel = threading.Event()
    bg_stopped_at_reserve = [False]

    def stop_at_reserve(_seconds: float) -> None:
        bg_stopped_at_reserve[0] = True
        bg_cancel.set()

    limiter._sleep = stop_at_reserve
    with pytest.raises(RequestCancelledError):
        limiter.wait(bg_cancel, background=True)
    assert bg_stopped_at_reserve[0]

    limiter._sleep = fake.sleep
    for _ in range(fg_reserve):
        limiter.wait(background=False)
    assert fake.sleeps == []

    # Window is now full (190): a real foreground caller waiting for the window
    # to open blocks a background caller even once the window clears.
    bg_yielded: list[float] = []
    bg_cancel_2 = threading.Event()
    sleep_calls = [0]

    def sleep_with_background_contender(seconds: float) -> None:
        sleep_calls[0] += 1
        if sleep_calls[0] == 1:
            fake.now += alpaca_provider._REQUEST_WINDOW_SECONDS
            try:
                limiter.wait(bg_cancel_2, background=True)
            except RequestCancelledError:
                pass
            else:
                bg_yielded.append(-1.0)
            return
        bg_yielded.append(seconds)
        bg_cancel_2.set()

    limiter._sleep = sleep_with_background_contender
    limiter.wait(background=False)

    assert bg_yielded and bg_yielded[0] >= 0.0
    assert limiter._foreground_waiting == 0


def test_production_limiter_no_sixty_second_window_exceeds_190() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)
    admissions: list[float] = []
    while fake.now < 1000.0 + 300.0:
        is_background = bool(len(admissions) % 4 == 0 and len(admissions) > 250)
        limiter.wait(threading.Event() if is_background else None, background=is_background)
        admissions.append(fake.now)
        if len(admissions) == 250:
            fake.now += 100.0  # idle long enough for the window to clear
    peak = max(
        sum(1 for t in admissions[index:] if t < start + 60.0)
        for index, start in enumerate(admissions)
    )

    assert peak <= 190
    assert peak >= 189


def test_cancelled_background_caller_leaves_the_reserve_intact() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    for _ in range(3):
        limiter.wait(background=False)  # exactly the 3-token reserve remains
    cancellation = threading.Event()

    def cancel_on_sleep(seconds: float) -> None:
        cancellation.set()

    limiter._sleep = cancel_on_sleep
    with pytest.raises(RequestCancelledError):
        limiter.wait(cancellation, background=True)

    limiter._sleep = fake.sleep
    for _ in range(3):
        limiter.wait(background=False)
    assert fake.sleeps == []


def test_already_cancelled_background_caller_takes_nothing_from_a_full_bucket() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    cancellation = threading.Event()
    cancellation.set()

    with pytest.raises(RequestCancelledError):
        limiter.wait(cancellation, background=True)

    for _ in range(6):
        limiter.wait(background=False)
    assert fake.sleeps == []


def test_real_waiting_foreground_caller_blocks_background_admission() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)
    for _ in range(6):
        limiter.wait(background=False)  # full window: the next foreground caller must wait
    background_blocked: list[float] = []
    background_cancel = threading.Event()
    sleep_calls = [0]

    def sleep(seconds: float) -> None:
        sleep_calls[0] += 1
        if sleep_calls[0] == 1:
            # Foreground is sleeping for its slot. Clear the window so background
            # would otherwise be eligible and try to admit it now.
            fake.now += 60.0
            try:
                limiter.wait(background_cancel, background=True)
            except RequestCancelledError:
                pass
            else:
                background_blocked.append(-1.0)  # admitted ahead of foreground
            return
        # Background's own sleep: it was correctly held back.
        background_blocked.append(seconds)
        background_cancel.set()

    limiter._sleep = sleep
    limiter.wait(background=False)  # the real foreground caller

    assert background_blocked and background_blocked[0] >= 0.0
    assert limiter._foreground_waiting == 0


def test_background_waiters_are_admitted_in_chunk_order() -> None:
    clock_lock = threading.Lock()
    now = [1000.0]
    entered = threading.Barrier(4)

    def clock() -> float:
        with clock_lock:
            return now[0]

    def sync_sleep(_seconds: float) -> None:
        if not getattr(threading.current_thread(), "_synced", False):
            setattr(threading.current_thread(), "_synced", True)
            entered.wait(timeout=2.0)
        threading.Event().wait(0.005)

    limiter = alpaca_provider._RequestRateLimiter(60.0, 6, 3, clock, sync_sleep)
    for offset in (0.0, 1.0, 2.0):
        with clock_lock:
            now[0] = 1000.0 + offset
        limiter.wait(background=False)  # 3 admissions == background_limit

    admitted: list[int] = []
    admitted_lock = threading.Lock()

    def worker(order: int) -> None:
        limiter.wait(threading.Event(), order=order, background=True)
        with admitted_lock:
            admitted.append(order)

    threads = [threading.Thread(target=worker, args=(order,)) for order in (2, 1, 0)]
    for t in threads:
        t.start()
    entered.wait(timeout=2.0)

    # Age out one admission at a time; order 0 must always be admitted first, then 1, then 2.
    for expected_count, wake_at in ((1, 1060.0), (2, 1061.0), (3, 1062.0)):
        with clock_lock:
            now[0] = wake_at
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with admitted_lock:
                if len(admitted) >= expected_count:
                    break
            threading.Event().wait(0.005)

    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()

    assert admitted == [0, 1, 2]


def test_unordered_background_request_not_starved_by_chunked_backfill() -> None:
    clock_lock = threading.Lock()
    now = [1000.0]
    entered_by_thread: dict[int, threading.Event] = {}
    entered_lock = threading.Lock()

    def clock() -> float:
        with clock_lock:
            return now[0]

    def sync_sleep(_seconds: float) -> None:
        tid = threading.get_ident()
        with entered_lock:
            event = entered_by_thread.get(tid)
        if event is not None:
            event.set()
        threading.Event().wait(0.005)

    limiter = alpaca_provider._RequestRateLimiter(60.0, 6, 3, clock, sync_sleep)
    for offset in (0.0, 1.0, 2.0):
        with clock_lock:
            now[0] = 1000.0 + offset
        limiter.wait(background=False)  # 3 admissions == background_limit

    total_chunks = 8
    window = 4
    admitted: list[int | str] = []
    admitted_lock = threading.Lock()
    threads: list[threading.Thread] = []

    def spawn(label: int | str, order: int | None) -> threading.Event:
        entered = threading.Event()

        def worker() -> None:
            with entered_lock:
                entered_by_thread[threading.get_ident()] = entered
            cancellation = threading.Event()
            if order is not None:
                with background_request_order_scope(order):
                    limiter.wait(cancellation, background=True)
            else:
                limiter.wait(cancellation, background=True)
            with admitted_lock:
                admitted.append(label)

        thread = threading.Thread(target=worker)
        threads.append(thread)
        thread.start()
        return entered

    initial_entered = [spawn(chunk, chunk) for chunk in range(window)]
    initial_entered.append(spawn("unordered", None))
    for event in initial_entered:
        assert event.wait(timeout=2.0)

    next_chunk = window
    for step in range(total_chunks + 1):
        expected_count = step + 1
        with clock_lock:
            now[0] = 1000.0 + (step // 3 + 1) * 60.0 + (step % 3)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with admitted_lock:
                if len(admitted) >= expected_count:
                    last_admitted = admitted[-1]
                    break
            threading.Event().wait(0.005)
        else:
            raise AssertionError("Timed out waiting for background admission")
        if isinstance(last_admitted, int) and next_chunk < total_chunks:
            entered = spawn(next_chunk, next_chunk)
            assert entered.wait(timeout=2.0)
            next_chunk += 1

    for thread in threads:
        thread.join(timeout=2.0)
        assert not thread.is_alive()

    chunk_order = [item for item in admitted if isinstance(item, int)]
    assert chunk_order == list(range(total_chunks))
    assert admitted.index("unordered") < window


def test_saturating_foreground_traffic_never_exceeds_the_minute_bound() -> None:
    fake = _FakeTime()
    limiter = _limiter(fake)  # 60 s window, limit 6
    admissions: list[float] = []
    while fake.now < 1000.0 + 300.0:
        limiter.wait(background=False)
        admissions.append(fake.now)
        if len(admissions) == 12:
            fake.now += 100.0  # idle: the window clears completely
    bound = 6
    peak = max(
        sum(1 for t in admissions[index:] if t < start + 60.0)
        for index, start in enumerate(admissions)
    )

    assert peak <= bound
    assert peak == bound  # the trace really is saturating


def test_production_limiter_window_caps_total_at_190_and_background_at_150() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)
    all_admissions: list[float] = []
    bg_admissions: list[float] = []

    # First stretch: saturating background traffic (proves background cap at 150).
    for _ in range(200):
        limiter.wait(threading.Event(), background=True)
        all_admissions.append(fake.now)
        bg_admissions.append(fake.now)

    # Next stretch: mixed foreground and background traffic with idle gaps over 5+ minutes.
    fake.now += 75.0
    start_mixed = fake.now
    step = 0
    while fake.now < start_mixed + 300.0:
        is_bg = (step % 200) < 100 and (step % 2 == 0)
        limiter.wait(threading.Event() if is_bg else None, background=is_bg)
        all_admissions.append(fake.now)
        if is_bg:
            bg_admissions.append(fake.now)
        step += 1
        if step % 230 == 0:
            fake.now += 75.0

    peak_total = max(
        sum(1 for t in all_admissions[i:] if t < start + 60.0)
        for i, start in enumerate(all_admissions)
    )
    peak_bg = max(
        sum(1 for t in bg_admissions[i:] if t < start + 60.0)
        for i, start in enumerate(bg_admissions)
    )

    assert peak_total <= 190
    assert peak_bg <= 150
    assert peak_total == 190
    assert peak_bg == 150


def test_production_limiter_admits_57_background_chunks_without_sleeping() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)

    for order in range(57):
        limiter.wait(threading.Event(), order=order, background=True)

    assert fake.sleeps == []


def test_production_limiter_at_150_background_admits_foreground_and_orders_aged_out_background() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)

    # 150 background admissions in a fresh window: first 4 staggered by 1 s so we
    # can age them out one by one later.
    for index in range(150):
        if index in (1, 2, 3, 4):
            fake.now += 1.0
        limiter.wait(threading.Event(), background=True)
    assert fake.sleeps == []

    # At 150 background admissions, a foreground caller is still admitted immediately.
    limiter.wait(background=False)
    assert fake.sleeps == []

    # Now 151 admissions sit in the window (at 1000, 1001, 1002, 1003, and 147 at 1004).
    # Background waiters must block until count drops below 150, then proceed in chunk order.
    clock_lock = threading.Lock()
    now = [fake.now]
    entered = threading.Barrier(4)

    def clock() -> float:
        with clock_lock:
            return now[0]

    def sync_sleep(_seconds: float) -> None:
        if not getattr(threading.current_thread(), "_synced", False):
            setattr(threading.current_thread(), "_synced", True)
            entered.wait(timeout=2.0)
        threading.Event().wait(0.005)

    limiter._clock = clock
    limiter._sleep = sync_sleep

    admitted: list[int] = []
    admitted_lock = threading.Lock()

    def worker(order: int) -> None:
        limiter.wait(threading.Event(), order=order, background=True)
        with admitted_lock:
            admitted.append(order)

    threads = [threading.Thread(target=worker, args=(order,)) for order in (2, 1, 0)]
    for t in threads:
        t.start()
    entered.wait(timeout=2.0)

    # Aging out the first admission (1000.0) leaves 150 in the window: still at cap.
    with clock_lock:
        now[0] = 1060.0
    threading.Event().wait(0.03)
    with admitted_lock:
        assert admitted == []

    # Aging out 1001.0, 1002.0, 1003.0 frees one background slot each, in chunk order.
    for expected_count, wake_at in ((1, 1061.0), (2, 1062.0), (3, 1063.0)):
        with clock_lock:
            now[0] = wake_at
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with admitted_lock:
                if len(admitted) >= expected_count:
                    break
            threading.Event().wait(0.005)

    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()

    assert admitted == [0, 1, 2]


def test_production_limiter_foreground_at_190_waits_until_oldest_is_60s_old() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)

    limiter.wait(background=False)  # oldest at t = 1000.0
    fake.now += 5.0  # t = 1005.0
    for _ in range(189):
        limiter.wait(background=False)
    assert fake.sleeps == []

    limiter.wait(background=False)

    assert fake.sleeps == [pytest.approx(55.0)]
    assert fake.now == pytest.approx(1060.0)


def test_production_limiter_cancellation_while_waiting_records_no_admission() -> None:
    fake = _FakeTime()
    limiter = _production_limiter(fake)

    for _ in range(150):
        limiter.wait(threading.Event(), background=True)
    assert fake.sleeps == []

    bg_cancel = threading.Event()
    bg_sleeps: list[float] = []

    def cancel_bg_on_sleep(seconds: float) -> None:
        bg_sleeps.append(seconds)
        fake.sleep(seconds)
        bg_cancel.set()

    limiter._sleep = cancel_bg_on_sleep
    with pytest.raises(RequestCancelledError):
        limiter.wait(bg_cancel, background=True)
    assert len(bg_sleeps) == 1
    assert bg_sleeps[0] <= alpaca_provider._BACKGROUND_POLL_SECONDS + 1e-9

    # 40 foreground slots remain, proving the cancelled background waiter recorded nothing.
    fake.sleeps.clear()
    limiter._sleep = fake.sleep
    for _ in range(40):
        limiter.wait(background=False)
    assert fake.sleeps == []
    fg_admitted_at = fake.now

    # At 190 admissions, a cancelled foreground waiter also records nothing.
    fg_cancel = threading.Event()
    fg_sleeps: list[float] = []

    def cancel_fg_on_sleep(seconds: float) -> None:
        fg_sleeps.append(seconds)
        fake.sleep(seconds)
        fg_cancel.set()

    limiter._sleep = cancel_fg_on_sleep
    with pytest.raises(RequestCancelledError):
        limiter.wait(fg_cancel, background=False)
    assert len(fg_sleeps) == 1
    assert fg_sleeps[0] <= alpaca_provider._BACKGROUND_POLL_SECONDS + 1e-9

    # Advance past all 190 real admissions (at 1000.0 and fg_admitted_at), but NOT
    # past the cancelled waiter's wakeup time (fg_admitted_at + 0.05): all 190
    # slots must be free.
    fake.sleeps.clear()
    limiter._sleep = fake.sleep
    fake.now = fg_admitted_at + 60.0
    for _ in range(190):
        limiter.wait(background=False)
    assert fake.sleeps == []


def test_timeframe_map_values_are_unchanged() -> None:
    assert {
        timeframe: alpaca_timeframe.value
        for timeframe, alpaca_timeframe in alpaca_provider._TIMEFRAME_MAP.items()
    } == {
        Timeframe.MIN1: "1Min",
        Timeframe.MIN5: "5Min",
        Timeframe.MIN15: "15Min",
        Timeframe.MIN30: "30Min",
        Timeframe.DAILY: "1Day",
        Timeframe.WEEKLY: "1Week",
    }
