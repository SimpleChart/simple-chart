import logging
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import QDialogButtonBox, QLabel, QLineEdit, QPushButton
from pytestqt.qtbot import QtBot
from requests.exceptions import ConnectionError as RequestsConnectionError, HTTPError  # type: ignore[import-untyped]

from app import bar_comparison, controller
from app.application_settings import ApplicationSettingsDialog, ConnectionDialog
from app.bar_comparison import BarComparisonRowKind
from app.controller import MainWindow
from app.data_quality.refresh_dialog import SymbolRefreshDialog
from chart.plot_manager import PlotManager
from data.cache import Cache
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.provider.credentials import (
    CredentialStoreAccess, KeyringCredentialStore, ProviderCredentials, initialize_keyring_credential_store,
)
from data.provider.registry import ProviderRegistry
from data.session import first_session_open_at_or_after, is_regular_session_timestamp
from data.timestamps import datetime_to_ms as ms
from data.trading_hours import US_EQUITY
from main import _parse_args
from providers.alpaca import implementation as alpaca
from providers.yahoo import implementation as yahoo
from realistic_errors import assert_secret_absent
from simplechart.api import SeriesRender
from test_alpaca_provider import _FakeBar, _FakeBarSet, _PooledFakeClient, _json_response
from test_basis_change import _FixedDateTime, _settled, _source_bars
from test_combined_history import JOIN_MESSAGE, session_open, split
from test_data_provider_integration import MemoryKeyring
from test_go_to_date import _run_go_to_date, _session_centered
from ui_text import ShownMessage, capture_message_dialogs, widget_text

pytestmark = pytest.mark.live_polling

NOW = datetime(2026, 1, 5, 16, 1, tzinfo=UTC)
LIMIT = NOW - timedelta(days=55)
JOIN = first_session_open_at_or_after(LIMIT, US_EQUITY)
ANCHOR = session_open(date(2025, 10, 20))
PAPER = "alpaca-paper"
COMBINED_LABEL = "Combined (Yahoo + Alpaca)"
KEYS = ("window-offline-key-initial", "window-offline-secret-initial")
NEW_KEYS = ("window-offline-key-replaced", "window-offline-secret-replaced")


class CountingKeyring(MemoryKeyring):
    def __init__(self) -> None:
        super().__init__()
        self.reads: list[str] = []
        self.unavailable = False

    def get_password(self, service: str, username: str) -> str | None:
        self.reads.append(username)
        if self.unavailable:
            raise RuntimeError(KEYS[1])
        return super().get_password(service, username)


@dataclass(repr=False)
class Feeds:
    yahoo_calls: list[tuple[str, Timeframe, datetime, datetime]] = field(default_factory=list)
    alpaca_calls: list[StockBarsRequest] = field(default_factory=list)
    client_keys: list[tuple[str, str]] = field(default_factory=list)
    failure: str = ""
    yahoo_split: bool = False
    alpaca_split: bool = False

    def yahoo_bars(self, timeframe: Timeframe, start: datetime, end: datetime) -> list[Bar]:
        if timeframe.is_intraday:
            start = max(start, _FixedDateTime.frozen - timedelta(days=55))
        bars = _source_bars(timeframe, start, end)
        if timeframe.is_intraday:
            bars = [bar for bar in bars if is_regular_session_timestamp(bar.timestamp, US_EQUITY)]
        return [split(bar) for bar in bars] if self.yahoo_split else bars


@dataclass
class CombinedApp:
    open: Callable[[str | None], MainWindow]
    feeds: Feeds
    keyring: CountingKeyring
    messages: list[ShownMessage]
    credentials: list[ProviderCredentials]
    qtbot: QtBot

    def chart(
        self, timeframe: Timeframe = Timeframe.MIN15, symbol: str = "SPY",
        *, connection_id: str | None = "combined",
    ) -> MainWindow:
        window = self.open(connection_id)
        window._symbol_bar.symbol_changed.emit(symbol)
        window._on_timeframe_changed(timeframe)
        bars = _settled(self.qtbot, window)
        assert len(bars) > 200
        assert window._single_pane.timeframe is timeframe
        assert window._single_pane.symbol == symbol
        return window


@pytest.fixture
def combined(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider_registry: ProviderRegistry,
) -> Iterator[CombinedApp]:
    feeds = Feeds()
    keyring = CountingKeyring()
    windows: list[MainWindow] = []
    credentials: list[ProviderCredentials] = []
    original_init = ProviderCredentials.__init__

    def record_credentials(instance: ProviderCredentials, values: Mapping[str, str]) -> None:
        original_init(instance, values)
        credentials.append(instance)

    def initialize(*, registry: ProviderRegistry) -> CredentialStoreAccess:
        return initialize_keyring_credential_store(keyring, registry=registry)

    class Yahoo(yahoo.YFinanceProvider):
        def fetch_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
        ) -> list[Bar]:
            feeds.yahoo_calls.append((symbol, timeframe, start, end))
            return feeds.yahoo_bars(timeframe, start, end)

        def check_connection(self) -> None:
            pass

        def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date] | None:
            return None

        def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
            return ()

        def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
            return ()

    class AlpacaClient(_PooledFakeClient):
        def get_stock_bars(self, request_params: StockBarsRequest) -> _FakeBarSet:
            feeds.alpaca_calls.append(request_params)
            if feeds.failure == "unreachable":
                raise RequestsConnectionError(KEYS[1])
            if feeds.failure in ("401", "429"):
                response = _json_response(int(feeds.failure), {"message": KEYS[1]})
                raise APIError(response.text, HTTPError(KEYS[1], response=response))  # type: ignore[no-untyped-call]
            symbols, start, end = request_params.symbol_or_symbols, request_params.start, request_params.end
            assert symbols == "SPY" and start is not None and end is not None
            timeframe = Timeframe(f"{request_params.timeframe.amount}m")
            bars = [
                replace(bar, volume=bar.volume * 2)
                for bar in _source_bars(
                    timeframe, start.replace(tzinfo=UTC), end.replace(tzinfo=UTC) + timedelta(milliseconds=1),
                )
            ]
            if feeds.alpaca_split:
                bars = [split(bar) for bar in bars]
            return _FakeBarSet({"SPY": [
                _FakeBar(bar.timestamp, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.vwap)
                for bar in bars
            ]})

    def create_client(key: str, secret: str) -> AlpacaClient:
        feeds.client_keys.append((key, secret))
        return AlpacaClient()

    def open_window(connection_id: str | None) -> MainWindow:
        window = MainWindow(str(tmp_path / "chart.db"), connection_id, provider_registry=provider_registry)
        windows.append(window)
        window._live_refresh_timer.stop()
        window.show()
        return window

    monkeypatch.setattr(ProviderCredentials, "__init__", record_credentials)
    monkeypatch.setattr(controller, "initialize_keyring_credential_store", initialize)
    monkeypatch.setattr(controller, "datetime", _FixedDateTime)
    monkeypatch.setattr(bar_comparison, "datetime", _FixedDateTime)
    monkeypatch.setattr(_FixedDateTime, "frozen", NOW)
    monkeypatch.setattr(yahoo, "YFinanceProvider", Yahoo)
    monkeypatch.setattr(alpaca, "_create_stock_historical_data_client", create_client)
    messages = capture_message_dialogs(monkeypatch)
    yield CombinedApp(open_window, feeds, keyring, messages, credentials, qtbot)
    for window in reversed(windows):
        window.close()
        qtbot.waitUntil(lambda: window._close_finalized, timeout=5000)
        window.deleteLater()


def _store_keys(window: MainWindow, keys: tuple[str, str] = KEYS) -> None:
    window._credential_store.put(PAPER, ProviderCredentials({
        "api_key_id": keys[0], "api_secret": keys[1],
    }))


def _settings(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, interact: Callable[[ApplicationSettingsDialog], None],
) -> None:
    def run(dialog: ApplicationSettingsDialog) -> int:
        interact(dialog)
        return dialog.result()

    with monkeypatch.context() as patch:
        patch.setattr(ApplicationSettingsDialog, "exec", run)
        window._on_application_settings()


def _pan_left(window: MainWindow, qtbot: QtBot) -> None:
    chart = window._single_pane._chart
    with qtbot.waitSignal(chart.older_history_wanted, timeout=5000):
        chart.plot_manager.price_viewbox().setXRange(-20, 180, padding=0)


def _add_anchor(window: MainWindow, anchor: datetime = ANCHOR) -> str:
    record = window._cache.put_extension_record(
        "avwap.anchors", "SPY", ms(anchor),
        {"label": "Older anchor", "color": "#ffffff", "line_width": 1.0,
         "line_style": "solid", "show_anchor": True},
    )
    window._single_pane.reload_drawings("SPY")
    return f"avwap_anchor_{record.record_id}"


def _live_poll(combined: CombinedApp, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> list[Bar]:
    before = _settled(combined.qtbot, window)
    request_count = len(combined.feeds.yahoo_calls)
    minutes = window._single_pane.timeframe.minutes
    assert minutes is not None
    step = timedelta(minutes=minutes)
    monkeypatch.setattr(_FixedDateTime, "frozen", NOW + step)
    window._refresh_live_bars()
    bars = _settled(combined.qtbot, window)
    assert len(combined.feeds.yahoo_calls) > request_count
    assert len(bars) == len(before) + 1
    assert bars[-1].timestamp > before[-1].timestamp
    unchanged = len(before) - 1 if window._single_pane.timeframe is Timeframe.MIN39 else len(before)
    assert bars[:unchanged] == before[:unchanged]
    return bars


@pytest.mark.parametrize("unavailable", [False, True], ids=["keyring-ready", "keyring-unavailable"])
def test_criterion_1_selects_and_persists_combined(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch, unavailable: bool,
) -> None:
    combined.keyring.unavailable = unavailable
    window = combined.open(None)
    _settled(combined.qtbot, window)
    combined.keyring.reads.clear()

    def select(dialog: ApplicationSettingsDialog) -> None:
        table = dialog._connections
        name, = table.findItems(COMBINED_LABEL, Qt.MatchFlag.MatchExactly)
        credentials = table.item(name.row(), 3)
        assert credentials is not None and credentials.text() == "Uses Alpaca Paper"
        assert table.cellWidget(name.row(), 4) is None
        index = dialog._active_source.findData("combined")
        assert index >= 0 and dialog._active_source_item(index).isEnabled()
        dialog._active_source.setCurrentIndex(index)
        dialog._active_source.activated.emit(index)
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert button is not None
        button.click()

    _settings(window, monkeypatch, select)
    combined.qtbot.waitUntil(lambda: not window._provider_session.busy, timeout=5000)
    assert window._cache.get_active_provider_connection_id() == "combined"
    assert window._selected_route.connection.connection_id == "combined"
    assert sorted(combined.keyring.reads) == ([] if unavailable else ["alpaca-live", PAPER])
    window.close()
    combined.qtbot.waitUntil(lambda: window._close_finalized, timeout=5000)

    reopened = combined.open(None)
    _settled(combined.qtbot, reopened)
    assert reopened._selected_route.connection.connection_id == "combined"


def test_criterion_1_launch_argument_selects_combined(
    combined: CombinedApp, provider_registry: ProviderRegistry, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["simplechart", "--provider", "combined"])
    args = _parse_args(provider_registry)
    window = combined.open(args.provider)
    assert window._selected_route.connection.connection_id == "combined"


def test_criterion_2_initial_15m_chart_and_live_poll_only_use_yahoo(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = combined.chart()
    _store_keys(window)
    timer = window._single_pane._older_history_check_timer
    combined.qtbot.waitUntil(lambda: not timer.isActive())
    bars = _settled(combined.qtbot, window)
    assert bars[0].timestamp == JOIN
    _live_poll(combined, window, monkeypatch)
    combined.qtbot.waitUntil(lambda: not timer.isActive())
    assert combined.feeds.client_keys == []
    assert combined.feeds.alpaca_calls == []
    assert not [name for name in combined.keyring.reads if not name.startswith("availability-probe-")]


def test_criterion_2_initial_39m_chart_draws_before_requesting_alpaca(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    draw_candles = PlotManager.draw_candles
    get_password = combined.keyring.get_password

    def draw(plot: PlotManager, series: OHLCVSeries) -> None:
        draw_candles(plot, series)
        if series.timeframe is Timeframe.MIN39:
            events.append("draw")
            assert series.bars[0].timestamp == JOIN

    def read(service: str, username: str) -> str | None:
        if username == PAPER:
            events.append("read")
        return get_password(service, username)

    monkeypatch.setattr(PlotManager, "draw_candles", draw)
    monkeypatch.setattr(combined.keyring, "get_password", read)
    window = combined.chart(Timeframe.MIN39)
    combined.qtbot.waitUntil(window._single_pane._load_state.older_history_is_stopped, timeout=5000)
    assert events[0] == "draw" and events.count("read") == 1
    assert "Alpaca Paper credentials are not configured" in window.statusBar().currentMessage()
    assert _settled(combined.qtbot, window)[0].timestamp == JOIN
    _live_poll(combined, window, monkeypatch)
    combined.qtbot.waitUntil(lambda: not window._single_pane._older_history_check_timer.isActive())
    assert events.count("read") == 1
    assert not combined.feeds.client_keys and not combined.feeds.alpaca_calls


def test_criteria_3_and_5_panning_left_prepends_sip_bars_to_yahoo(combined: CombinedApp) -> None:
    window = combined.chart()
    _store_keys(window)
    paper = window._cache.get_provider_connection(PAPER)
    assert paper is not None and dict(paper.options)["feed"] == "iex"
    yahoo_bars = _settled(combined.qtbot, window)

    _pan_left(window, combined.qtbot)
    joined = _settled(combined.qtbot, window)

    older = joined[:-len(yahoo_bars)]
    assert older and JOIN - older[0].timestamp >= timedelta(days=119)
    assert all(bar.timestamp < JOIN for bar in older)
    assert joined[-len(yahoo_bars):] == yahoo_bars
    assert combined.feeds.alpaca_calls
    assert all(request.feed is DataFeed.SIP for request in combined.feeds.alpaca_calls)


@pytest.mark.parametrize("timeframe", [Timeframe.MIN15, Timeframe.MIN39])
@pytest.mark.parametrize("trigger", ["avwap", "go-to-date"])
def test_criterion_4_anchor_and_go_to_date_reach_alpaca(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch, timeframe: Timeframe, trigger: str,
    provider_registry: ProviderRegistry,
) -> None:
    store = KeyringCredentialStore(combined.keyring, registry=provider_registry)
    store.put(PAPER, ProviderCredentials({"api_key_id": KEYS[0], "api_secret": KEYS[1]}))
    window = combined.chart(timeframe)
    pane = window._single_pane
    if timeframe is Timeframe.MIN39:
        combined.qtbot.waitUntil(
            lambda: bool(combined.feeds.alpaca_calls) and not window._chart_load_tasks, timeout=10000,
        )
    anchor = session_open(date(2025, 6, 9)) if timeframe is Timeframe.MIN39 else ANCHOR
    assert timedelta(days=55) < NOW - anchor < timedelta(days=600)
    assert _settled(combined.qtbot, window)[0].timestamp > anchor
    requests = len(combined.feeds.alpaca_calls)
    if trigger == "go-to-date":
        _run_go_to_date(window, monkeypatch, anchor.date())
        combined.qtbot.waitUntil(lambda: _session_centered(window, anchor.date()), timeout=10000)
        _settled(combined.qtbot, window)
    else:
        key = _add_anchor(window, anchor)
        plot = pane._chart.plot_manager
        combined.qtbot.waitUntil(lambda: key in plot.active_series_keys(), timeout=10000)
        bars = _settled(combined.qtbot, window)
        start = next(index for index, bar in enumerate(bars) if bar.timestamp == anchor)
        drawn = plot._drawn[key][SeriesRender].item
        values = drawn.yData
        assert np.flatnonzero(np.isfinite(values))[0] == start
        volume = np.array([bar.volume for bar in bars[start:]])
        typical_price = np.array([(bar.high + bar.low + bar.close) / 3 for bar in bars[start:]])
        np.testing.assert_allclose(values[start:], np.cumsum(typical_price * volume) / np.cumsum(volume))
    assert len(combined.feeds.alpaca_calls) > requests


@pytest.mark.parametrize(
    ("failure", "notice"),
    [
        ("unreachable", "Couldn't reach Alpaca Paper. Check your connection."),
        ("401", "Alpaca Paper rejected the credentials."),
        ("429", "Alpaca Paper is rate limiting requests. Try again shortly."),
        ("keys", "Alpaca Paper credentials are not configured"),
        ("sdk", "Required package 'alpaca-py' is not installed"),
        ("keyring", "The operating-system credential store is unavailable."),
    ],
)
def test_criteria_6_and_14_alpaca_failure_keeps_chart_live_and_retries_safely(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    tmp_path: Path, failure: str, notice: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    combined.keyring.unavailable = failure == "keyring"
    window = combined.chart()
    feeds = combined.feeds
    if failure not in ("keys", "keyring"):
        _store_keys(window)
    feeds.failure = failure
    yahoo_bars = _settled(combined.qtbot, window)
    pane = window._single_pane
    status_texts: list[str] = []
    window.statusBar().messageChanged.connect(status_texts.append)
    coverage = window._cache.get_bar_fetch_coverage("combined", "SPY", Timeframe.MIN15)
    assert coverage is not None

    with monkeypatch.context() as patch:
        if failure == "sdk":
            patch.setitem(sys.modules, "alpaca", None)
        key = _add_anchor(window)
        combined.qtbot.waitUntil(pane._load_state.older_history_is_stopped, timeout=10000)
        assert notice in window.statusBar().currentMessage()
        assert _settled(combined.qtbot, window) == yahoo_bars
        assert window._cache.get_bar_fetch_coverage("combined", "SPY", Timeframe.MIN15) == coverage
        assert key not in pane._chart.plot_manager.active_series_keys()
        assert pane._extension_runtime.pending_history_start_ms == ms(ANCHOR)
        _live_poll(combined, window, monkeypatch)
        assert key not in pane._chart.plot_manager.active_series_keys()

    feeds.failure = ""
    if failure == "keyring":
        window.close()
        combined.qtbot.waitUntil(lambda: window._close_finalized, timeout=5000)
        combined.keyring.unavailable = False
        window = combined.open("combined")
        _store_keys(window)
        window._on_timeframe_changed(Timeframe.MIN15)
        pane = window._single_pane
    else:
        _store_keys(window)
        window._on_timeframe_changed(Timeframe.MIN15)
    combined.qtbot.waitUntil(lambda: key in pane._chart.plot_manager.active_series_keys(), timeout=10000)
    joined = _settled(combined.qtbot, window)
    assert joined[0].timestamp <= ANCHOR
    assert feeds.alpaca_calls
    assert combined.credentials
    for secret in KEYS:
        for path in tmp_path.glob("chart.db*"):
            assert_secret_absent(path.read_bytes().decode("latin1"), secret)
        for output in (
            caplog.text, widget_text(window), repr(window._selected_route), repr(window._credential_store),
            *(repr(entry) for entry in combined.credentials), *status_texts,
            *(message.all_text for message in combined.messages),
        ):
            assert_secret_absent(output, secret)


def test_criterion_7_saving_paper_keys_is_used_on_next_request(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, provider_registry: ProviderRegistry,
) -> None:
    with Cache(str(tmp_path / "chart.db"), registry=provider_registry) as cache:
        cache.set_active_provider_connection_id("combined")
    window = combined.chart(connection_id=None)
    _store_keys(window)
    route = window._selected_route

    def save_keys(dialog: ConnectionDialog) -> int:
        for name, value in zip(("api_key_id", "api_secret"), NEW_KEYS, strict=True):
            edit = dialog.findChild(QLineEdit, f"credential_{name}")
            assert edit is not None
            edit.setText(value)
        dialog.accept()
        return dialog.result()

    def configure(dialog: ApplicationSettingsDialog) -> None:
        button = dialog.findChild(QPushButton, f"configure_{PAPER}")
        assert button is not None and button.isEnabled()
        button.click()
        dialog.accept()

    monkeypatch.setattr(ConnectionDialog, "exec", save_keys)
    _settings(window, monkeypatch, configure)
    assert not window._provider_session.busy
    assert window._selected_route is route
    assert window._cache.get_active_provider_connection_id() == "combined"
    _pan_left(window, combined.qtbot)
    _settled(combined.qtbot, window)
    if not combined.feeds.client_keys or any(keys != NEW_KEYS for keys in combined.feeds.client_keys):
        pytest.fail("The next request did not use the replacement credentials.")


def test_criterion_8_join_mismatch_keeps_yahoo_bars_until_next_load(combined: CombinedApp) -> None:
    window = combined.chart()
    _store_keys(window)
    combined.feeds.alpaca_split = True
    before = _settled(combined.qtbot, window)

    _pan_left(window, combined.qtbot)
    assert _settled(combined.qtbot, window) == before
    assert window.statusBar().currentMessage() == JOIN_MESSAGE

    combined.feeds.alpaca_split = False
    window._on_timeframe_changed(Timeframe.MIN15)
    _settled(combined.qtbot, window)
    _pan_left(window, combined.qtbot)
    assert _settled(combined.qtbot, window)[0].timestamp < JOIN


def test_criterion_9_yahoo_split_reloads_without_a_rescale_prompt(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = combined.chart()
    _store_keys(window)
    _pan_left(window, combined.qtbot)
    before = _settled(combined.qtbot, window)
    assert before[0].timestamp < JOIN
    combined.feeds.yahoo_split = True
    monkeypatch.setattr(_FixedDateTime, "frozen", NOW + timedelta(days=2))

    window._on_timeframe_changed(Timeframe.MIN15)
    after = _settled(combined.qtbot, window)

    new_join = first_session_open_at_or_after(_FixedDateTime.frozen - timedelta(days=55), US_EQUITY)
    assert after[0].timestamp == new_join
    assert after == combined.feeds.yahoo_bars(Timeframe.MIN15, new_join, _FixedDateTime.frozen)
    assert window._cache.get_basis_changes("combined", "SPY") == []
    assert combined.messages == []


@pytest.mark.parametrize("symbol", ["ES=F", "BTC-USD", "^GSPC"])
def test_criterion_12_ineligible_symbols_never_open_alpaca(combined: CombinedApp, symbol: str) -> None:
    window = combined.chart(symbol=symbol)
    _store_keys(window)
    _pan_left(window, combined.qtbot)
    _settled(combined.qtbot, window)
    assert combined.feeds.client_keys == []
    assert combined.feeds.alpaca_calls == []
    assert not [name for name in combined.keyring.reads if not name.startswith("availability-probe-")]
    assert window.statusBar().currentMessage() == ""


@pytest.mark.parametrize("stamp", [ANCHOR, LIMIT.replace(minute=15)], ids=["older-bar", "cutoff-session"])
def test_criterion_13_compare_bars_cannot_refresh_from_yahoo(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch, stamp: datetime,
) -> None:
    window = combined.chart()
    _store_keys(window)
    _pan_left(window, combined.qtbot)
    assert any(bar.timestamp == stamp for bar in _settled(combined.qtbot, window))

    def compare(dialog: ApplicationSettingsDialog) -> None:
        tab = dialog._data_quality
        tab._date.setDate(QDate(stamp.year, stamp.month, stamp.day))
        tab._load_date()
        inspection = window._cache.get_bar_inspection("combined", "SPY", Timeframe.MIN15, stamp)
        assert inspection is not None
        comparison = tab._comparison
        comparison.load_inspection(inspection)
        yahoo_calls = len(combined.feeds.yahoo_calls)
        comparison._compare_button.click()
        combined.qtbot.waitUntil(lambda: not comparison.running(), timeout=5000)
        result = comparison._displayed_result
        assert result is not None
        origin = next(row for row in result.rows if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN)
        assert origin.bar is None and origin.error == "This bar is older than the source provides."
        assert not comparison._refresh_button.isEnabled()
        assert len(combined.feeds.yahoo_calls) == yahoo_calls
        dialog.reject()

    _settings(window, monkeypatch, compare)


@pytest.mark.parametrize("namespace", ["combined", "yfinance"])
def test_refresh_dialog_warns_about_hidden_history_only_for_yahoo(
    combined: CombinedApp, monkeypatch: pytest.MonkeyPatch, namespace: str,
) -> None:
    window = combined.open(namespace)
    _settled(combined.qtbot, window)
    message: list[str] = []

    def cancel(dialog: SymbolRefreshDialog) -> int:
        label = dialog.findChild(QLabel, "symbolRefreshMessage")
        assert label is not None
        message.append(label.text())
        dialog.reject()
        return dialog.result()

    def refresh(dialog: ApplicationSettingsDialog) -> None:
        dialog._data_quality._refresh_button.click()
        dialog.reject()

    monkeypatch.setattr(SymbolRefreshDialog, "exec", cancel)
    _settings(window, monkeypatch, refresh)
    text, = message
    assert "Proceed?" in text
    assert ("Cached intraday data older than that will no longer be shown" in text) == (namespace == "yfinance")
