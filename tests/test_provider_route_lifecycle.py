from collections.abc import Iterator
from datetime import UTC, datetime, time, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any
from unittest.mock import Mock

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from requests import PreparedRequest, Response  # type: ignore[import-untyped]
from requests.adapters import HTTPAdapter  # type: ignore[import-untyped]

import app.controller as controller_module
import app.provider_session as provider_session_module
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.dialogs import ApplicationMessageDialog
from chart.window import ChartWidget
from data.provider.routing import DataRoute as _DataRoute
from data.provider.registry import ProviderRegistry
from data.aggregator import Aggregator
from data.cache import Cache
from data.models import Bar, Level1Quote, MarketSnapshot, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from provider_support import alpaca_paper_connection, yfinance_connection
from data.provider.credentials import (
    CredentialStore,
    CredentialStoreAccess,
    UnavailableCredentialStore,
)
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID, MarketDataFeed
from providers.alpaca import implementation as alpaca_provider
from providers.alpaca.implementation import AlpacaProvider
from simplechart.extensions._guard import queue_notice, take_notices



def _quote(symbol: str, price: float) -> Level1Quote:
    return Level1Quote(
        symbol=symbol, company_name="Test company", last_price=price,
        change=None, change_percent=None, bid=None, bid_size=None,
        ask=None, ask_size=None, open=None, high=None, low=None,
        volume=None, previous_close=None,
    )


class _QuoteProvider(DataProvider):
    def __init__(self, value: float) -> None:
        self.value = value
        self.snapshot_started = threading.Event()
        self.quote_started = threading.Event()
        self.release_snapshots = threading.Event()
        self.release_quotes = threading.Event()
        self.release_snapshots.set()
        self.release_quotes.set()
        self.snapshot_calls: list[list[str]] = []
        self.quote_calls: list[str] = []
        self.snapshot_error = False
        self.quote_error = False
        self.quote_none = False
        self.reference_error = False

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        return []

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.DAILY]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        value = self.value
        fail = self.snapshot_error
        self.snapshot_calls.append(list(symbols))
        self.snapshot_started.set()
        self.release_snapshots.wait(timeout=3)
        if fail:
            raise RuntimeError("snapshot failed")
        return {
            symbol: MarketSnapshot(symbol, value, None, value, None, None)
            for symbol in symbols
        }

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        value = self.value
        fail = self.quote_error
        missing = self.quote_none
        self.quote_calls.append(symbol)
        self.quote_started.set()
        self.release_quotes.wait(timeout=3)
        if fail:
            raise RuntimeError("quote failed")
        return None if missing else _quote(symbol, value)

    def fetch_company_name(self, symbol: str) -> str | None:
        if self.reference_error:
            raise RuntimeError("reference failed")
        return "Test company"


@pytest.fixture
def quote_window(
    provider_registry: ProviderRegistry,
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[MainWindow, _QuoteProvider, _QuoteProvider]]:
    real_load = ChartPane._load
    real_snapshots = MainWindow._refresh_watchlist_snapshots
    real_level1 = MainWindow._refresh_level1
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._quotes._timer.stop()
    market = _QuoteProvider(1.0)
    yahoo = _QuoteProvider(20.0)
    window._router.selected_route = _DataRoute(Aggregator(market), alpaca_paper_connection(), provider_registry)
    window._router.fallback_route = _DataRoute(Aggregator(yahoo), yfinance_connection(), provider_registry)
    for symbol in window._watchlist.symbols():
        window._cache.remove_from_watchlist(symbol)
        window._watchlist.remove_symbol(symbol)
    window._cache.add_to_watchlist("SPY")
    window._watchlist.add_symbol("SPY")
    window._single_pane._state.symbol = "SPY"
    monkeypatch.setattr(ChartPane, "_load", real_load)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", real_snapshots)
    monkeypatch.setattr(MainWindow, "_refresh_level1", real_level1)
    monkeypatch.setattr(window._single_pane, "_start_chart_load", lambda request: None)
    try:
        yield window, market, yahoo
    finally:
        for provider in (market, yahoo):
            provider.release_snapshots.set()
            provider.release_quotes.set()
        window._stop_data_workers()
        qtbot.waitUntil(
            lambda: window._quotes._snapshot_thread is None
            and window._quotes._level1_thread is None
            and not window._chart_load_tasks
            and (
                window._provider_session._validation_thread is None
                or not window._provider_session._validation_thread.isRunning()
            ),
            timeout=3000,
        )


def test_old_route_snapshot_is_rejected_and_new_route_refreshes_after_completion(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    updates: list[dict[str, float | None]] = []
    monkeypatch.setattr(window._watchlist, "set_percent_changes", updates.append)
    market.release_snapshots.clear()
    window._refresh_watchlist_snapshots()
    qtbot.waitUntil(market.snapshot_started.is_set)
    window._commit_provider_route(window._router.fallback_route)
    market.release_snapshots.set()
    qtbot.waitUntil(lambda: bool(updates))
    assert all(update.get("SPY") != 1.0 for update in updates)
    qtbot.waitUntil(lambda: any(update.get("SPY") == 20.0 for update in updates))
    assert len(yahoo.snapshot_calls) == 1


def test_same_symbol_level1_rejects_old_route_across_switch_away_and_back(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    received: list[Level1Quote] = []
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set)
    original_route = window._selected_route
    window._commit_provider_route(window._router.fallback_route)
    window._commit_provider_route(original_route)
    market.value = 2.0
    market.release_quotes.set()
    qtbot.waitUntil(lambda: bool(received))
    assert all(quote.last_price != 1.0 for quote in received)
    qtbot.waitUntil(lambda: received[-1].last_price == 2.0)
    assert yahoo.quote_calls == []


def test_removed_and_readded_symbol_rejects_earlier_membership_snapshot(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    updates: list[dict[str, float | None]] = []
    monkeypatch.setattr(window._watchlist, "set_percent_changes", updates.append)
    market.release_snapshots.clear()
    window._refresh_watchlist_snapshots()
    qtbot.waitUntil(market.snapshot_started.is_set)
    window._on_watchlist_remove("SPY")
    window._on_watchlist_add("SPY")
    market.value = 2.0
    market.release_snapshots.set()
    qtbot.waitUntil(lambda: bool(updates))
    assert all(update.get("SPY") != 1.0 for update in updates)
    qtbot.waitUntil(lambda: any(update.get("SPY") == 2.0 for update in updates))


def test_mixed_snapshots_keep_yahoo_futures_across_equity_route_epochs(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    window._cache.add_to_watchlist("ES=F")
    window._watchlist.add_symbol("ES=F")
    updates: list[dict[str, float | None]] = []
    monkeypatch.setattr(window._watchlist, "set_percent_changes", updates.append)
    market.release_snapshots.clear()
    window._refresh_watchlist_snapshots()
    qtbot.waitUntil(market.snapshot_started.is_set)
    original_route = window._selected_route
    window._commit_provider_route(window._router.fallback_route)
    window._commit_provider_route(original_route)
    market.value = 2.0
    market.release_snapshots.set()
    qtbot.waitUntil(lambda: any(update.get("SPY") == 2.0 for update in updates))
    assert all(update.get("SPY") != 1.0 for update in updates)
    assert {"ES=F": 20.0} in updates
    assert market.snapshot_calls == [["SPY"], ["SPY"]]


def test_level1_rejects_earlier_same_symbol_selection_episode(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    received: list[Level1Quote] = []
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set)
    window._on_symbol_changed("QQQ")
    window._on_symbol_changed("SPY")
    market.value = 2.0
    market.release_quotes.set()
    qtbot.waitUntil(lambda: bool(received))
    assert all(quote.last_price != 1.0 for quote in received)
    assert market.quote_calls == ["SPY", "SPY"]


def test_stale_quote_errors_do_not_reach_new_route_status(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    status = window.statusBar()
    assert status is not None
    messages: list[str] = []

    def show_message(message: str, timeout: int = 0) -> None:
        messages.append(message)

    monkeypatch.setattr(status, "showMessage", show_message)
    market.snapshot_error = True
    market.quote_error = True
    market.release_snapshots.clear()
    market.release_quotes.clear()
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(market.snapshot_started.is_set)
    qtbot.waitUntil(market.quote_started.is_set)
    window._commit_provider_route(window._router.fallback_route)
    market.release_snapshots.set()
    market.release_quotes.set()
    qtbot.waitUntil(lambda: bool(yahoo.snapshot_calls) and bool(yahoo.quote_calls))
    qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None and window._quotes._level1_thread is None)
    assert all("failed" not in message for message in messages)


def test_stale_quote_errors_do_not_reach_route_after_switch_away_and_back(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    status = window.statusBar()
    assert status is not None
    messages: list[str] = []
    snapshots: list[dict[str, float | None]] = []
    quotes: list[Level1Quote] = []
    monkeypatch.setattr(status, "showMessage", lambda message, timeout=0: messages.append(message))
    monkeypatch.setattr(window._watchlist, "set_percent_changes", snapshots.append)
    monkeypatch.setattr(window._app_header, "set_quote", quotes.append)
    market.snapshot_error = True
    market.quote_error = True
    market.release_snapshots.clear()
    market.release_quotes.clear()
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(market.snapshot_started.is_set)
    qtbot.waitUntil(market.quote_started.is_set)

    original_route = window._selected_route
    window._commit_provider_route(window._router.fallback_route)
    window._commit_provider_route(original_route)
    market.snapshot_error = False
    market.quote_error = False
    market.value = 2.0
    market.release_snapshots.set()
    market.release_quotes.set()

    qtbot.waitUntil(lambda: len(market.snapshot_calls) == 2 and len(market.quote_calls) == 2)
    qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None and window._quotes._level1_thread is None)
    assert snapshots and all(update.get("SPY") != 1.0 for update in snapshots)
    assert snapshots[-1].get("SPY") == 2.0
    assert quotes and quotes[-1].last_price == 2.0
    assert all("failed" not in message for message in messages)
    assert yahoo.snapshot_calls == []
    assert yahoo.quote_calls == []


def test_stale_level1_error_does_not_reach_reselected_symbol_episode(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    status = window.statusBar()
    assert status is not None
    messages: list[str] = []
    quotes: list[Level1Quote] = []
    monkeypatch.setattr(status, "showMessage", lambda message, timeout=0: messages.append(message))
    monkeypatch.setattr(window._app_header, "set_quote", quotes.append)
    market.quote_error = True
    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set)

    window._on_symbol_changed("QQQ")
    window._on_symbol_changed("SPY")
    market.quote_error = False
    market.value = 2.0
    market.release_quotes.set()

    qtbot.waitUntil(lambda: len(market.quote_calls) == 2)
    qtbot.waitUntil(lambda: window._quotes._level1_thread is None)
    assert quotes and quotes[-1].last_price == 2.0
    assert all(quote.last_price != 1.0 for quote in quotes)
    assert all("failed" not in message for message in messages)


def test_stopping_workers_rejects_saved_quote_successes_and_errors(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    status = window.statusBar()
    assert status is not None
    messages: list[str] = []
    snapshots: list[dict[str, float | None]] = []
    quotes: list[Level1Quote] = []
    monkeypatch.setattr(status, "showMessage", lambda message, timeout=0: messages.append(message))
    monkeypatch.setattr(window._watchlist, "set_percent_changes", snapshots.append)
    monkeypatch.setattr(window._app_header, "set_quote", quotes.append)
    market.release_snapshots.clear()
    market.release_quotes.clear()
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(market.snapshot_started.is_set)
    qtbot.waitUntil(market.quote_started.is_set)
    snapshot_request = window._quotes._snapshot_request
    level1_request = window._quotes._level1_request
    assert snapshot_request is not None
    assert level1_request is not None
    market.release_snapshots.set()
    market.release_quotes.set()
    qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None and window._quotes._level1_thread is None)
    snapshots.clear()
    quotes.clear()
    messages.clear()

    window._stop_data_workers()
    window._quotes.on_snapshots(snapshot_request, {
        "SPY": MarketSnapshot("SPY", 1.0, None, 1.0, None, None),
    })
    window._quotes.on_snapshot_error(snapshot_request, "stale snapshot failure")
    window._quotes.on_level1(level1_request, _quote("SPY", 1.0))
    window._quotes.on_level1_error(level1_request, "stale quote failure")

    assert snapshots == []
    assert quotes == []
    assert messages == []


@pytest.mark.parametrize("validation_fails", [False, True])
def test_close_drains_chart_quotes_and_validation_while_gui_stays_responsive(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
    validation_fails: bool,
) -> None:
    window, market, yahoo = quote_window
    market.release_snapshots.clear()
    market.release_quotes.clear()
    yahoo.release_snapshots.set()
    window._cache.add_to_watchlist("ES=F")
    window._watchlist.add_symbol("ES=F")
    snapshot_started = market.snapshot_started
    quote_started = market.quote_started
    chart_started = threading.Event()
    release_chart = threading.Event()
    validation_started = threading.Event()
    release_validation = threading.Event()
    chart_calls: list[str] = []
    validation_calls: list[str] = []
    provider_factory_calls: list[str] = []
    reference_calls: list[str] = []
    snapshot_completed: list[bool] = []
    level1_completed: list[bool] = []
    heartbeat: list[bool] = []
    cache_closes: list[bool] = []
    warnings: list[str] = []
    original_close = window._cache.close

    def close_cache() -> None:
        cache_closes.append(True)
        original_close()

    def record_reference_call(symbol: str) -> str:
        reference_calls.append(symbol)
        return "Yahoo company"

    def record_heartbeat() -> None:
        heartbeat.append(True)

    def release_all_fallback() -> None:
        release_chart.set()
        market.release_snapshots.set()
        market.release_quotes.set()
        release_validation.set()

    status = window.statusBar()
    assert status is not None
    central_widget = window.centralWidget()
    assert central_widget is not None

    monkeypatch.setattr(window._cache, "close", close_cache)
    monkeypatch.setattr(
        yahoo,
        "fetch_company_name",
        record_reference_call,
    )

    class ChartProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            chart_calls.append(symbol)
            chart_started.set()
            if not release_chart.wait(timeout=4):
                raise RuntimeError("chart provider was not released")
            return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    class ValidationProvider(AlpacaProvider):
        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            validation_calls.append(symbol)
            validation_started.set()
            if not release_validation.wait(timeout=4):
                raise RuntimeError("validation provider was not released")
            if validation_fails:
                raise RuntimeError("validation failed after closing")
            return _quote(symbol, 30.0)

    chart_provider = ChartProvider()
    validation_provider = ValidationProvider("test-key", "test-secret", MarketDataFeed.IEX, client=Mock())
    monkeypatch.setattr(market, "fetch_bars", chart_provider.fetch_bars)

    def create_test_provider(
        connection: ProviderConnection,
        _credential_store: CredentialStore,
    ) -> DataProvider:
        provider_factory_calls.append(connection.connection_id)
        return validation_provider

    monkeypatch.setattr(ProviderRegistry, "create_provider", staticmethod(create_test_provider))
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, _title, message: warnings.append(message),
    )
    monkeypatch.setattr(
        window._single_pane,
        "_start_chart_load",
        ChartPane._start_chart_load.__get__(window._single_pane, ChartPane),
    )
    window._provider_availability["alpaca"] = ProviderAvailability(True, None)
    connection = next(
        item
        for item in window._cache.get_provider_connections()
        if item.provider_name == "alpaca"
    )
    original_route = window._selected_route

    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    chart_request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        window._selected_route.connection,
    )
    window._single_pane._load_state.requested(chart_request)
    window._single_pane._load_state.dispatched()
    window._single_pane._state.symbol = chart_request.symbol
    window._single_pane._state.timeframe = chart_request.timeframe
    window._single_pane._start_chart_load(chart_request)
    window._request_provider_activation(connection.connection_id)
    qtbot.waitUntil(validation_started.is_set, timeout=1000)
    pending_validation_route = window._provider_session._pending_route
    assert pending_validation_route is not None
    window.show()
    timer = QTimer(window)
    timer.setInterval(10)
    timer.timeout.connect(record_heartbeat)
    timer.start()

    # Ensure a failing implementation that blocks close drains its workers.
    release_fallback = threading.Timer(
        1.5,
        release_all_fallback,
    )
    release_fallback.daemon = True
    release_fallback.start()
    try:
        qtbot.waitUntil(snapshot_started.is_set, timeout=1000)
        qtbot.waitUntil(quote_started.is_set, timeout=1000)
        qtbot.waitUntil(chart_started.is_set, timeout=1000)
        qtbot.waitUntil(validation_started.is_set, timeout=1000)
        assert window._quotes._snapshot_worker is not None
        assert window._quotes._level1_worker is not None
        window._quotes._snapshot_worker.completed.connect(
            lambda: snapshot_completed.append(True)
        )
        window._quotes._level1_worker.completed.connect(
            lambda: level1_completed.append(True)
        )
        finalized_signals: list[bool] = []
        window.close_finalized.connect(lambda: finalized_signals.append(True))
        QTimer.singleShot(0, window.close)
        qtbot.waitUntil(
            lambda: window._closing and not window.isVisible(),
            timeout=500,
        )
        heartbeat_after_close = len(heartbeat)
        assert not window.isVisible()
        assert not window._close_finalized
        assert finalized_signals == []
        assert central_widget.isEnabled()
        assert not window._app_header.isEnabled()
        assert not window._watchlist.isEnabled()
        assert not window._symbol_bar.isEnabled()
        assert not window._single_pane._chart.isEnabled()
        assert cache_closes == []
        window._request_provider_activation(connection.connection_id)
        assert provider_factory_calls == [connection.connection_id]
        callback_delivered = threading.Event()

        def deliver_queued_validation_callbacks() -> None:
            window._provider_session._on_validation_error("late validation error")
            window._provider_session._pending_route = pending_validation_route
            window._provider_session._on_validation_done()
            callback_delivered.set()

        QTimer.singleShot(0, deliver_queued_validation_callbacks)
        qtbot.waitUntil(callback_delivered.is_set, timeout=500)
        assert not window.isVisible()
        assert not window._close_finalized
        assert window._provider_session._pending_route is pending_validation_route
        assert window._selected_route is original_route
        assert warnings == []
        window.close()
        qtbot.waitUntil(
            lambda: len(heartbeat) >= heartbeat_after_close + 2,
            timeout=500,
        )

        release_chart.set()
        qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=1000)
        assert not window.isVisible()
        assert not window._close_finalized
        assert finalized_signals == []
        assert cache_closes == []

        market.release_snapshots.set()
        qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None, timeout=1000)
        qtbot.waitUntil(lambda: snapshot_completed == [True], timeout=1000)
        assert yahoo.snapshot_calls == []
        assert cache_closes == []

        market.release_quotes.set()
        qtbot.waitUntil(lambda: window._quotes._level1_thread is None, timeout=1000)
        qtbot.waitUntil(lambda: level1_completed == [True], timeout=1000)
        assert reference_calls == []
        assert cache_closes == []

        release_validation.set()
        qtbot.waitUntil(lambda: window._provider_session._validation_thread is None, timeout=1000)
        qtbot.waitUntil(lambda: window._close_finalized, timeout=1000)
        assert finalized_signals == [True]
        assert window._selected_route is original_route
        assert window._provider_session._pending_route is None
        assert warnings == []
        assert cache_closes == [True]
    finally:
        release_fallback.cancel()
        release_chart.set()
        market.release_snapshots.set()
        market.release_quotes.set()
        release_validation.set()
        timer.stop()


def test_close_without_workers_defers_final_close_and_closes_cache_once(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _, _ = quote_window
    cache_closes: list[bool] = []
    finalized: list[bool] = []
    original_close = window._cache.close

    def close_cache() -> None:
        cache_closes.append(True)
        original_close()

    monkeypatch.setattr(window._cache, "close", close_cache)
    window.close_finalized.connect(lambda: finalized.append(True))
    window.show()

    window.close()
    assert not window.isVisible()
    assert not window._close_finalized
    assert finalized == []
    assert cache_closes == []
    window.close()

    qtbot.waitUntil(lambda: window._close_finalized, timeout=1000)
    assert finalized == [True]
    assert cache_closes == [True]


def test_close_hides_window_at_once_and_emits_close_finalized_after_worker_ends(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    quit_calls: list[bool] = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quit_calls.append(True)))
    finalized: list[bool] = []
    window.close_finalized.connect(lambda: finalized.append(window._close_finalized))

    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set, timeout=1000)
    window.show()
    assert window.isVisible()

    window.close()

    assert not window.isVisible()
    assert not window._close_finalized
    assert finalized == []

    market.release_quotes.set()
    qtbot.waitUntil(lambda: window._quotes._level1_thread is None, timeout=1000)
    qtbot.waitUntil(lambda: window._close_finalized, timeout=1000)

    assert finalized == [True]
    assert quit_calls == []


def test_close_closes_open_extension_notice_dialog_while_worker_is_blocked(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
) -> None:
    window, market, _ = quote_window
    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set, timeout=1000)
    window.show()

    try:
        queue_notice("First plugin notice.")
        qtbot.waitUntil(
            lambda: any(
                dialog.isVisible()
                for dialog in window.findChildren(ApplicationMessageDialog)
            ),
            timeout=1000,
        )
        first_dialog = next(
            dialog
            for dialog in window.findChildren(ApplicationMessageDialog)
            if dialog.isVisible()
        )
        first_dialog.accept()
        qtbot.waitUntil(
            lambda: not window.findChildren(ApplicationMessageDialog),
            timeout=1000,
        )

        queue_notice("Second plugin notice.")
        qtbot.waitUntil(
            lambda: any(
                dialog.isVisible()
                for dialog in window.findChildren(ApplicationMessageDialog)
            ),
            timeout=1000,
        )
        notice_dialog = next(
            dialog
            for dialog in window.findChildren(ApplicationMessageDialog)
            if dialog.isVisible()
        )

        window.close()

        assert not window.isVisible()
        assert not notice_dialog.isVisible()
        assert not window._close_finalized
    finally:
        take_notices()
        market.release_quotes.set()
        qtbot.waitUntil(lambda: window._quotes._level1_thread is None, timeout=1000)
        if window._closing:
            qtbot.waitUntil(lambda: window._close_finalized, timeout=1000)


def test_main_quits_only_on_close_finalized_even_with_symbol_details_open(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from PyQt6.QtCore import QTimer

from data.models import Bar
from providers.yahoo.implementation import YFinanceProvider

profile_started = threading.Event()
release_profile = threading.Event()

YFinanceProvider.fetch_bars = lambda self, s, tf, start, end: [
    Bar(datetime(2026, 11, 2, 14, 30, tzinfo=UTC), 10.0, 11.0, 9.0, 10.5, 100)
]
YFinanceProvider.fetch_snapshots = lambda self, symbols: {}
YFinanceProvider.fetch_level1 = lambda self, symbol: None
YFinanceProvider.fetch_company_name = lambda self, symbol: None
YFinanceProvider.fetch_news = lambda self, symbol: ()
YFinanceProvider.fetch_upcoming_earnings = lambda self, symbol: None
YFinanceProvider.fetch_past_earnings = lambda self, symbol: ()
YFinanceProvider.fetch_dividend_dates = lambda self, symbol: ()

def blocked_profile(self, symbol):
    profile_started.set()
    release_profile.wait(timeout=5.0)
    return None

YFinanceProvider.fetch_profile = blocked_profile

import app.controller as controller_module
controller_module.PROJECT_THEMES_DIR = Path.home() / "project-themes"
controller_module.USER_THEMES_DIR = Path.home() / "user-themes"
original_show = controller_module.MainWindow.show
finalized_events = []

def instrumented_show(self):
    original_show(self)
    self.close_finalized.connect(lambda: (finalized_events.append(True), print("close_finalized_emitted", flush=True)))

    def open_details():
        self._symbol_details.show("SPY", None)
        poll_timer = QTimer(self)
        poll_timer.setInterval(10)

        def check_started():
            if not profile_started.is_set():
                return
            poll_timer.stop()
            dialog = self._symbol_details.dialog
            assert dialog is not None and dialog.isVisible()
            assert self.isVisible()
            self.close()
            assert not self.isVisible()
            assert not dialog.isVisible()
            assert not self._close_finalized
            assert finalized_events == []

            def confirm_still_alive():
                assert not self._close_finalized
                assert finalized_events == []
                print("alive_while_hidden_and_blocked", flush=True)
                release_profile.set()

            QTimer.singleShot(80, confirm_still_alive)

        poll_timer.timeout.connect(check_started)
        poll_timer.start()

    QTimer.singleShot(0, open_details)

controller_module.MainWindow.show = instrumented_show

from main import main

main()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, "--db", str(tmp_path / "db" / "close.db")],
        cwd=root,
        env={**os.environ, "HOME": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"},
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "alive_while_hidden_and_blocked" in result.stdout, result.stdout + result.stderr
    assert "close_finalized_emitted" in result.stdout, result.stdout + result.stderr


def test_quote_errors_finish_and_allow_current_route_retry(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    updates: list[dict[str, float | None]] = []
    received: list[Level1Quote] = []
    monkeypatch.setattr(window._watchlist, "set_percent_changes", updates.append)
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    status = window.statusBar()
    assert status is not None
    messages: list[str] = []

    def show_message(message: str, timeout: int = 0) -> None:
        messages.append(message)

    monkeypatch.setattr(status, "showMessage", show_message)
    market.snapshot_error = True
    market.quote_error = True
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None and window._quotes._level1_thread is None)
    assert updates == []
    assert received == []
    assert window._quotes._snapshot_worker is None
    assert window._quotes._level1_worker is None
    assert sorted(messages) == [
        "Quote unavailable: Loading the SPY quote failed. Details were logged.",
        "Watchlist quotes unavailable: Loading watchlist quotes failed. "
        "Details were logged.",
    ]
    market.snapshot_error = False
    market.quote_error = False
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(lambda: bool(updates) and bool(received))


def test_level1_cancellation_during_cache_open_skips_provider_call(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, _ = quote_window
    cache_started = threading.Event()
    release_cache = threading.Event()
    completed: list[bool] = []

    class BlockingCache(Cache):
        def __init__(self, db_path: str, *, registry: ProviderRegistry) -> None:
            cache_started.set()
            if not release_cache.wait(timeout=3):
                raise RuntimeError("test cache was not released")
            super().__init__(db_path, registry=registry)

    monkeypatch.setattr(controller_module, "Cache", BlockingCache)
    try:
        window._refresh_level1()
        qtbot.waitUntil(cache_started.is_set, timeout=1000)
        worker = window._quotes._level1_worker
        assert worker is not None
        worker.completed.connect(lambda: completed.append(True))
        window._stop_data_workers()
    finally:
        release_cache.set()

    qtbot.waitUntil(lambda: window._quotes._level1_thread is None, timeout=1000)
    qtbot.waitUntil(lambda: completed == [True], timeout=1000)
    assert market.quote_calls == []


@pytest.mark.parametrize("outcome", ["success", "none", "provider_error", "reference_error", "cache_error"])
def test_level1_worker_owns_cache_and_cleans_up_all_terminal_paths(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    window, market, yahoo = quote_window
    main_thread = threading.get_ident()
    opened: list[int] = []
    closed: list[int] = []
    entered = threading.Event()
    release = threading.Event()

    class TrackedCache(Cache):
        def __init__(self, db_path: str, *, registry: ProviderRegistry) -> None:
            entered.set()
            release.wait(timeout=3)
            if outcome == "cache_error":
                raise RuntimeError("cache failed")
            super().__init__(db_path, registry=registry)
            opened.append(threading.get_ident())

        def close(self) -> None:
            super().close()
            closed.append(threading.get_ident())

    monkeypatch.setattr(controller_module, "Cache", TrackedCache)
    market.quote_none = outcome == "none"
    market.quote_error = outcome == "provider_error"
    yahoo.reference_error = outcome == "reference_error"
    window._refresh_level1()
    terminal: list[bool] = []
    results: list[Level1Quote | None] = []
    errors: list[str] = []
    try:
        qtbot.waitUntil(entered.is_set)
        worker = window._quotes._level1_worker
        assert worker is not None
        worker.completed.connect(lambda: terminal.append(True))
        worker.finished.connect(lambda request, quote: results.append(quote))
        worker.error.connect(lambda request, message: errors.append(message))
    finally:
        release.set()
    qtbot.waitUntil(lambda: window._quotes._level1_thread is None)
    assert terminal == [True]
    assert len(results) == (1 if outcome in ("success", "none") else 0)
    assert len(errors) == (0 if outcome in ("success", "none") else 1)
    assert window._quotes._level1_worker is None
    assert len(opened) == len(closed) == (0 if outcome == "cache_error" else 1)
    assert all(identity != main_thread for identity in opened + closed)
    assert window._cache.get_watchlist() == ["SPY"]
    if outcome == "success":
        assert window._cache.get_asset_reference("SPY") is not None


def test_stopping_workers_clears_replacements_and_ignores_late_quote_delivery(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    received: list[Level1Quote] = []
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set)
    window._commit_provider_route(window._router.fallback_route)
    market.release_quotes.set()
    window._stop_data_workers()
    qtbot.waitUntil(lambda: window._quotes._level1_thread is None)
    window._refresh_level1()
    window._refresh_watchlist_snapshots()
    assert not window._quotes._level1_refresh_pending
    assert yahoo.quote_calls == []
    assert received == []


def test_reordering_and_periodic_ticks_do_not_queue_extra_refreshes(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
) -> None:
    window, market, _ = quote_window
    window._cache.add_to_watchlist("QQQ")
    window._watchlist.add_symbol("QQQ")
    market.release_snapshots.clear()
    market.release_quotes.clear()
    window._refresh_watchlist_snapshots()
    window._refresh_level1()
    qtbot.waitUntil(market.snapshot_started.is_set)
    qtbot.waitUntil(market.quote_started.is_set)
    window._watchlist.remove_symbol("SPY")
    window._watchlist.add_symbol("SPY")
    assert window._watchlist.symbols() == ["QQQ", "SPY"]
    window._on_watchlist_reorder(["QQQ", "SPY"])
    for _ in range(3):
        window._refresh_watchlist_snapshots()
        window._refresh_level1()
    market.release_snapshots.set()
    market.release_quotes.set()
    qtbot.waitUntil(lambda: window._quotes._snapshot_thread is None and window._quotes._level1_thread is None)
    assert len(market.snapshot_calls) == len(market.quote_calls) == 1
    assert window._quotes._timer.interval() == 60_000


def test_level1_futures_identity_stays_valid_when_selected_equity_route_changes(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _, yahoo = quote_window
    window._single_pane._state.symbol = "ES=F"
    received: list[Level1Quote] = []
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    yahoo.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(yahoo.quote_started.is_set)
    window._commit_provider_route(window._router.fallback_route)
    yahoo.release_quotes.set()
    qtbot.waitUntil(lambda: window._quotes._level1_thread is None)
    assert [quote.symbol for quote in received] == ["ES=F"]
    assert yahoo.quote_calls == ["ES=F"]


class _ReuseTestProvider(DataProvider):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []

    def check_connection(self) -> None:
        return None

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.calls.append((symbol, timeframe, start, end))
        if timeframe == Timeframe.DAILY:
            day = start.date()
            end_day = end.date()
            bars: list[Bar] = []
            while day <= end_day:
                if day.weekday() < 5:
                    stamp = datetime.combine(day, time(5, 0), tzinfo=UTC)
                    if start <= stamp <= end:
                        bars.append(Bar(stamp, 100.0, 101.0, 99.0, 100.5, 1_000))
                day += timedelta(days=1)
            return bars[-10:]
        first = start.replace(second=0, microsecond=0)
        while first.weekday() >= 5:
            first += timedelta(days=1)
        if first.hour < 14 or first.hour >= 20:
            first = first.replace(hour=14, minute=30)
        last = end.replace(second=0, microsecond=0)
        last -= timedelta(minutes=last.minute % 5)
        while last.weekday() >= 5:
            last -= timedelta(days=1)
        if last.hour < 14 or last.hour >= 20:
            last = last.replace(hour=19, minute=55)
        stamps = sorted({
            ts
            for ts in (
                first,
                first + timedelta(minutes=5),
                last - timedelta(minutes=5),
                last,
            )
            if start <= ts <= end
        })
        return [
            Bar(ts, 100.0, 101.0, 99.0, 100.5 + ts.minute / 100.0, 1_000)
            for ts in stamps
        ]

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.DAILY]


def _setup_reuse_window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frozen_now: list[datetime],
) -> tuple[MainWindow, list[str], list[_ReuseTestProvider]]:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "_FixedDateTime":
            current = frozen_now[0]
            return cls.fromtimestamp(current.timestamp(), tz=tz or UTC)

    factory_calls: list[str] = []
    created_providers: list[_ReuseTestProvider] = []

    def create_provider(
        connection: ProviderConnection,
        _credential_store: CredentialStore,
    ) -> DataProvider:
        factory_calls.append(connection.connection_id)
        provider = _ReuseTestProvider()
        created_providers.append(provider)
        return provider

    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(
            UnavailableCredentialStore("test"), False, "test",
        ),
    )
    monkeypatch.setattr(
        provider_session_module,
        "provider_availability_by_name",
        lambda connections, _access, _registry: {
            connection.provider_name: ProviderAvailability(True, None)
            for connection in connections
        },
    )
    monkeypatch.setattr(
        ProviderRegistry,
        "create_provider",
        staticmethod(create_provider),
    )
    monkeypatch.setattr(controller_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [])
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, message: pytest.fail(f"{title}: {message}"),
    )
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda window, **_kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(tmp_path / "reuse.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._quotes._timer.stop()
    window._live_refresh_timer.stop()
    monkeypatch.setattr(ChartPane, "_load", production_load)
    return window, factory_calls, created_providers


@pytest.mark.live_polling
def test_route_provider_reused_across_loads_live_refresh_and_older_history(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Monday 2026-10-26 11:00 ET (15:00 UTC): regular US equity session.
    frozen_now = [datetime(2026, 10, 26, 15, 0, tzinfo=UTC)]
    window, factory_calls, created_providers = _setup_reuse_window(
        provider_registry, qtbot, tmp_path, monkeypatch, frozen_now,
    )

    window._request_provider_activation(ALPACA_PAPER_CONNECTION_ID)
    qtbot.waitUntil(
        lambda: (
            window._selected_route.connection.connection_id == ALPACA_PAPER_CONNECTION_ID
            and not window._provider_session.busy
            and not window._chart_load_tasks
            and not window._single_pane._chart_load_timer.isActive()
        ),
        timeout=5000,
    )
    active_provider = created_providers[-1]
    factory_calls.clear()

    # Two chart loads on the active route.
    for symbol in ("XBI", "NVDA"):
        window._single_pane._state.symbol = symbol
        window._single_pane._state.timeframe = Timeframe.MIN5
        window._single_pane._load()
        qtbot.waitUntil(
            lambda sym=symbol: (
                window._single_pane._current_series is not None
                and window._single_pane._current_series.symbol == sym
                and window._single_pane._load_state.displayed_history_complete
                and not window._chart_load_tasks
                and window._single_pane._load_state.pending_request is None
                and not window._single_pane._chart_load_timer.isActive()
            ),
            timeout=5000,
        )

    assert factory_calls == []
    assert any(symbol == "XBI" for symbol, *_ in active_provider.calls)
    assert any(symbol == "NVDA" for symbol, *_ in active_provider.calls)

    # Live refresh on the active route.
    assert window._single_pane._settled_chart() is not None
    calls_before_live = len(active_provider.calls)
    frozen_now[0] = datetime(2026, 10, 26, 15, 5, tzinfo=UTC)
    window._refresh_live_bars()
    assert window._chart_load_tasks
    qtbot.waitUntil(
        lambda: len(active_provider.calls) > calls_before_live and not window._chart_load_tasks,
        timeout=5000,
    )
    assert factory_calls == []

    # Older-history page on the active route.
    assert window._single_pane._current_series is not None
    oldest_before = window._single_pane._current_series.bars[0].timestamp
    calls_before_older = len(active_provider.calls)
    window._single_pane._on_older_history_wanted(50)
    qtbot.waitUntil(
        lambda: len(active_provider.calls) > calls_before_older and not window._chart_load_tasks,
        timeout=5000,
    )
    assert window._single_pane._current_series.bars[0].timestamp < oldest_before
    assert factory_calls == []


def test_reactivating_connection_uses_new_routes_provider_for_next_load(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen_now = [datetime(2026, 10, 26, 15, 0, tzinfo=UTC)]
    window, factory_calls, created_providers = _setup_reuse_window(
        provider_registry, qtbot, tmp_path, monkeypatch, frozen_now,
    )

    window._request_provider_activation(ALPACA_PAPER_CONNECTION_ID)
    qtbot.waitUntil(
        lambda: (
            window._selected_route.connection.connection_id == ALPACA_PAPER_CONNECTION_ID
            and not window._provider_session.busy
            and not window._chart_load_tasks
            and not window._single_pane._chart_load_timer.isActive()
        ),
        timeout=5000,
    )
    first_provider = created_providers[-1]

    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: (
            window._single_pane._current_series is not None
            and window._single_pane._current_series.symbol == "XBI"
            and not window._chart_load_tasks
            and not window._single_pane._chart_load_timer.isActive()
        ),
        timeout=5000,
    )
    assert any(symbol == "XBI" for symbol, *_ in first_provider.calls)
    first_calls_before_reactivation = len(first_provider.calls)
    factory_calls.clear()

    # Reactivating the same connection builds a new route and provider.
    window._request_provider_activation(ALPACA_PAPER_CONNECTION_ID)
    qtbot.waitUntil(
        lambda: (
            len(created_providers) > 0
            and created_providers[-1] is not first_provider
            and window._selected_route.aggregator._provider is created_providers[-1]
            and not window._provider_session.busy
            and not window._chart_load_tasks
            and not window._single_pane._chart_load_timer.isActive()
        ),
        timeout=5000,
    )
    second_provider = created_providers[-1]
    assert factory_calls == [ALPACA_PAPER_CONNECTION_ID]

    window._single_pane._state.symbol = "NVDA"
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: (
            window._single_pane._current_series is not None
            and window._single_pane._current_series.symbol == "NVDA"
            and not window._chart_load_tasks
            and not window._single_pane._chart_load_timer.isActive()
        ),
        timeout=5000,
    )

    assert len(first_provider.calls) == first_calls_before_reactivation
    assert any(symbol == "NVDA" for symbol, *_ in second_provider.calls)
    assert factory_calls == [ALPACA_PAPER_CONNECTION_ID]


def test_switching_symbol_cancels_inflight_level1_and_skips_company_name(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, market, yahoo = quote_window
    name_calls: list[str] = []
    received: list[Level1Quote] = []

    def quote_without_name(symbol: str) -> Level1Quote | None:
        market.quote_calls.append(symbol)
        market.quote_started.set()
        market.release_quotes.wait(timeout=3)
        return Level1Quote(
            symbol=symbol,
            company_name=None,
            last_price=10.0,
            change=None,
            change_percent=None,
            bid=None,
            bid_size=None,
            ask=None,
            ask_size=None,
            open=None,
            high=None,
            low=None,
            volume=None,
            previous_close=None,
        )

    def record_name(symbol: str) -> str | None:
        name_calls.append(symbol)
        return f"{symbol} Corp"

    monkeypatch.setattr(market, "fetch_level1", quote_without_name)
    monkeypatch.setattr(yahoo, "fetch_company_name", record_name)
    monkeypatch.setattr(window._app_header, "set_quote", received.append)

    market.release_quotes.clear()
    window._refresh_level1()
    qtbot.waitUntil(market.quote_started.is_set, timeout=1000)
    spy_cancel = window._quotes._level1_cancellation_event
    assert spy_cancel is not None and not spy_cancel.is_set()

    window._on_symbol_changed("QQQ")
    assert spy_cancel.is_set()

    market.release_quotes.set()
    qtbot.waitUntil(
        lambda: window._quotes._level1_thread is None
        and any(quote.symbol == "QQQ" for quote in received),
        timeout=2000,
    )

    assert "SPY" not in name_calls
    assert "QQQ" in name_calls
    assert [quote.symbol for quote in received] == ["QQQ"]


def test_cancelled_level1_request_leaves_alpaca_limiter_without_sending_http(
    quote_window: tuple[MainWindow, _QuoteProvider, _QuoteProvider],
    qtbot: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _, yahoo = quote_window
    clock_lock = threading.Lock()
    now = [1000.0]
    waiting_in_limiter = threading.Event()
    sent_urls: list[str] = []
    received: list[Level1Quote] = []
    status_errors: list[str] = []

    def clock() -> float:
        with clock_lock:
            return now[0]

    def sleep(_seconds: float) -> None:
        waiting_in_limiter.set()
        threading.Event().wait(0.005)

    limiter = alpaca_provider._RequestRateLimiter(
        alpaca_provider._REQUEST_WINDOW_SECONDS,
        alpaca_provider._REQUEST_WINDOW_LIMIT,
        alpaca_provider._BACKGROUND_WINDOW_LIMIT,
        clock,
        sleep,
    )
    # Fill the window so the first Level 1 request blocks inside the limiter.
    for _ in range(alpaca_provider._REQUEST_WINDOW_LIMIT):
        limiter.wait(background=False)

    def fake_send(
        _adapter: HTTPAdapter,
        request: PreparedRequest,
        **_kwargs: object,
    ) -> Response:
        sent_urls.append(str(request.url))
        response = Response()
        response.status_code = 200
        response._content = json.dumps(
            {
                "QQQ": {
                    "latestTrade": {
                        "t": "2026-01-05T20:00:00Z",
                        "p": 500.0,
                        "s": 100,
                    },
                    "dailyBar": {
                        "t": "2026-01-05T14:30:00Z",
                        "o": 495.0,
                        "h": 501.0,
                        "l": 494.0,
                        "c": 500.0,
                        "v": 1000,
                        "n": 10,
                        "vw": 499.0,
                    },
                    "prevDailyBar": {
                        "t": "2026-01-02T14:30:00Z",
                        "o": 490.0,
                        "h": 496.0,
                        "l": 489.0,
                        "c": 495.0,
                        "v": 900,
                        "n": 10,
                        "vw": 494.0,
                    },
                }
            }
        ).encode()
        response.headers["Content-Type"] = "application/json"
        response.request = request
        return response

    monkeypatch.setattr(HTTPAdapter, "send", fake_send)
    monkeypatch.setattr(alpaca_provider, "_REQUEST_LIMITER", limiter)
    monkeypatch.setattr(yahoo, "fetch_company_name", lambda _symbol: "Invesco QQQ")
    monkeypatch.setattr(window._app_header, "set_quote", received.append)
    window._quotes.status_message.connect(
        lambda message, _timeout: status_errors.append(message)
    )

    provider = AlpacaProvider("synthetic-key", "synthetic-secret", MarketDataFeed.IEX)
    window._router.selected_route = _DataRoute(
        Aggregator(provider), alpaca_paper_connection(), window._provider_registry,
    )
    try:
        window._refresh_level1()
        qtbot.waitUntil(waiting_in_limiter.is_set, timeout=1500)
        assert sent_urls == []

        window._on_symbol_changed("QQQ")
        with clock_lock:
            now[0] += alpaca_provider._REQUEST_WINDOW_SECONDS

        qtbot.waitUntil(
            lambda: window._quotes._level1_thread is None
            and any(quote.symbol == "QQQ" for quote in received),
            timeout=2000,
        )
    finally:
        with clock_lock:
            now[0] += 100.0
        for client in provider._idle_clients:
            alpaca_provider._close_client_session(client)

    assert sent_urls and all("QQQ" in url and "SPY" not in url for url in sent_urls)
    assert status_errors == []
