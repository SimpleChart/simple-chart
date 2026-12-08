from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any, ClassVar, Self
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtCore import QDate, QPoint, QPointF, Qt, QTimer
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialogButtonBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QToolButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

import app.application_settings as application_settings_module
import app.controller as controller_module
import app.data_quality.tab as data_quality_tab_module
import app.extension_runtime as extension_runtime_module
import app.provider_session as provider_session_module
from app.application_settings import ApplicationSettingsDialog
from app.chart_load_state import ChartLoadPhase
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.data_quality.tab import DataQualityTab
from app.dialogs import ApplicationMessageDialog
from app.watchlist import SymbolListWidget
from chart.window import ChartWidget
from data import bar_sync
from data.adjustment import BasisChangeChoice
from data.cache import Cache
from data.models import Bar, Level1Quote, MarketSnapshot, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.credentials import (
    ProviderCredentials,
    initialize_keyring_credential_store,
)
from data.provider.registry import FALLBACK_PROVIDER as YFINANCE_CONNECTION_ID
from data.provider.registry import ProviderRegistry
from data.trading_hours import TradingHours
from plugin_faults import (
    arm,
    fault_plugin_source,
    isolated_plugin_state,
    plugin_module,
    write_plugin,
)
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID
from providers.yahoo import PROVIDER as YAHOO
from simplechart.extensions._guard import is_disabled, queue_notice
from simplechart.plugins import load_plugin_directory

_ET = ZoneInfo("America/New_York")
_SETTLED_NOW = datetime(2026, 10, 24, 10, 30, tzinfo=_ET)
_MONDAY = date(2026, 10, 26)
_BASIS_OLD_START = date(2026, 6, 26)
_BASIS_WEDNESDAY = date(2026, 10, 21)
_BASIS_WEDNESDAY_CLOSE = datetime(2026, 10, 21, 16, 0, tzinfo=_ET)
_BASIS_EX_DATE = date(2026, 10, 22)
_INTRADAY_LIMIT = timedelta(days=55)

FetchHook = Callable[[str, Timeframe, datetime, datetime], None]


class _FixedDateTime(datetime):
    frozen: ClassVar[datetime] = _SETTLED_NOW

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        return cls.fromtimestamp(cls.frozen.timestamp(), tz=tz)


class _MemoryKeyring:
    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.entries.get((service, username))

    def set_password(self, service: str, username: str, payload: str) -> None:
        self.entries[service, username] = payload

    def delete_password(self, service: str, username: str) -> None:
        del self.entries[service, username]


def _et(day: date, hour: int = 9, minute: int = 30) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=_ET)


def _weekdays(first: date, last: date) -> Iterator[date]:
    day = first
    while day <= last:
        if day.weekday() < 5:
            yield day
        day += timedelta(days=1)


def _period(timeframe: Timeframe) -> timedelta:
    if timeframe == Timeframe.DAILY:
        return timedelta(days=1)
    if timeframe == Timeframe.WEEKLY:
        return timedelta(weeks=1)
    assert timeframe.minutes is not None
    return timedelta(minutes=timeframe.minutes)


def _forming_close(end: datetime, price_offset: float) -> float:
    return 500.0 + price_offset + end.astimezone(_ET).minute


def _make_bar(timestamp: datetime, price_offset: float = 0.0) -> Bar:
    base = 100.0 + price_offset + (int(timestamp.timestamp()) // 60) % 97 * 0.25
    return Bar(
        timestamp.astimezone(UTC),
        base,
        base + 2.0,
        base - 2.0,
        base + 0.5,
        2_000 + (int(timestamp.timestamp()) // 300) % 37,
    )


def _scaled_bar(bar: Bar, ratio: float, volume_factor: float) -> Bar:
    return Bar(
        bar.timestamp,
        bar.open * ratio,
        bar.high * ratio,
        bar.low * ratio,
        bar.close * ratio,
        round(bar.volume * volume_factor),
        None if bar.vwap is None else bar.vwap * ratio,
    )


def _synthetic_bars(
    timeframe: Timeframe,
    start: datetime,
    end: datetime,
    *,
    price_offset: float = 0.0,
) -> list[Bar]:
    first = start.astimezone(_ET).date() - timedelta(days=7)
    last = end.astimezone(_ET).date()
    if timeframe == Timeframe.DAILY:
        stamps = [
            datetime.combine(day, time(0), tzinfo=_ET)
            for day in _weekdays(first, last)
        ]
    elif timeframe == Timeframe.WEEKLY:
        stamps = [
            datetime.combine(day, time(0), tzinfo=_ET)
            for day in _weekdays(first, last)
            if day.weekday() == 0
        ]
    else:
        minutes = timeframe.minutes
        assert minutes is not None
        stamps = [
            datetime.combine(day, time(9, 30), tzinfo=_ET) + timedelta(minutes=offset)
            for day in _weekdays(first, last)
            for offset in range(0, 390, minutes)
        ]
    return [
        _make_bar(stamp, price_offset=price_offset)
        for stamp in stamps
        if start <= stamp < end
    ]


class _IntegrationProvider(DataProvider):
    def __init__(
        self,
        *,
        price_offset: float = 0.0,
        intraday_limit: timedelta | None = _INTRADAY_LIMIT,
        forming_bar_mode: bool = False,
    ) -> None:
        self.price_offset = price_offset
        self._intraday_limit = intraday_limit
        self.forming_bar_mode = forming_bar_mode
        self._lock = threading.Lock()
        self.bar_calls: list[tuple[str, Timeframe, datetime, datetime]] = []
        self.level1_calls: list[str] = []
        self.snapshot_calls: list[tuple[str, ...]] = []
        self.check_connection_calls = 0
        self.empty_symbols: set[str] = set()
        self.error_symbols: set[str] = set()
        self.error_timeframes: set[Timeframe] = set()
        self.before_fetch: FetchHook | None = None
        self.past_earnings_by_symbol: dict[str, tuple[date, ...]] = {}
        self.upcoming_earnings_by_symbol: dict[str, tuple[date, date]] = {}
        self.basis_ex_date: date | None = None
        self.basis_ratio: float = 1.0
        self.basis_volume_factor: float = 1.0
        self.basis_timeframes: frozenset[Timeframe] = frozenset()

    def check_connection(self) -> None:
        with self._lock:
            self.check_connection_calls += 1

    def trading_hours(self, symbol: str) -> TradingHours | None:
        return YAHOO.trading_hours(symbol)

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.bar_calls.append((symbol, timeframe, start, end))
            hook = self.before_fetch
            empty = symbol in self.empty_symbols
            should_fail = symbol in self.error_symbols or timeframe in self.error_timeframes
            ex_date = self.basis_ex_date
            ratio = self.basis_ratio
            volume_factor = self.basis_volume_factor
            basis_tfs = self.basis_timeframes
            forming = self.forming_bar_mode
            offset = self.price_offset
        if hook is not None:
            hook(symbol, timeframe, start, end)
        if should_fail:
            raise RuntimeError(f"simulated failure for {symbol} {timeframe.value}")
        if empty:
            return []
        bars = _synthetic_bars(timeframe, start, end, price_offset=offset)
        if forming and bars and bars[-1].timestamp + _period(timeframe) > end:
            last = bars[-1]
            close = _forming_close(end, offset)
            bars[-1] = Bar(
                last.timestamp,
                last.open,
                max(last.high, close),
                min(last.low, close),
                close,
                last.volume,
                last.vwap,
            )
        if ex_date is not None and timeframe in basis_tfs:
            ex_cutoff = datetime.combine(ex_date, time(0), tzinfo=_ET)
            bars = [
                _scaled_bar(bar, ratio, volume_factor) if bar.timestamp < ex_cutoff else bar
                for bar in bars
            ]
        return bars

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        with self._lock:
            self.snapshot_calls.append(tuple(symbols))
            offset = self.price_offset
            bad = self.empty_symbols | self.error_symbols
        return {
            symbol: MarketSnapshot(
                symbol=symbol,
                last_price=100.0 + offset,
                change=1.0,
                change_percent=1.01,
                previous_close=99.0 + offset,
                timestamp=_FixedDateTime.now(tz=UTC),
            )
            for symbol in symbols
            if symbol not in bad
        }

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        with self._lock:
            self.level1_calls.append(symbol)
            offset = self.price_offset
            bad = self.empty_symbols | self.error_symbols
        if symbol in bad:
            return None
        price = 100.0 + offset
        return Level1Quote(
            symbol=symbol,
            company_name=f"{symbol} Integration Corp",
            last_price=price,
            change=1.0,
            change_percent=1.01,
            bid=price - 0.05,
            bid_size=10,
            ask=price + 0.05,
            ask_size=12,
            open=price - 0.5,
            high=price + 1.5,
            low=price - 1.5,
            volume=50_000,
            previous_close=price - 1.0,
        )

    def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date] | None:
        with self._lock:
            return self.upcoming_earnings_by_symbol.get(symbol)

    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        with self._lock:
            return self.past_earnings_by_symbol.get(symbol, ())

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        return ()

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        if not timeframe.is_intraday or self._intraday_limit is None:
            return None
        return end - self._intraday_limit

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]


@dataclass
class _AppHarness:
    window: MainWindow
    provider: _IntegrationProvider
    providers_by_id: dict[str, _IntegrationProvider]
    warnings: list[tuple[str, str]]
    infos: list[tuple[str, str]]
    basis_prompts: list[str]
    finalized: list[bool] = field(default_factory=list)


def _wait_idle(
    qtbot: QtBot,
    window: MainWindow,
    *,
    require_settled: bool = True,
) -> None:
    def ready() -> bool:
        if window._data_workers_busy():
            return False
        for pane in window._active_panes():
            if pane._load_state.pending_request is not None:
                return False
            if pane._chart_load_timer.isActive():
                return False
            if require_settled and pane._load_state.phase is not ChartLoadPhase.SETTLED:
                return False
        return True

    qtbot.waitUntil(ready, timeout=10_000)


def _build_main_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    db_name: str = "app.db",
    watchlist: list[str] | None = None,
    providers_by_id: dict[str, _IntegrationProvider] | None = None,
    keyring: _MemoryKeyring | None = None,
    frozen_now: datetime = _SETTLED_NOW,
    allow_warnings: bool = False,
    basis_handler: Callable[[QWidget | None, str], tuple[BasisChangeChoice, bool] | None] | None = None,
) -> _AppHarness:
    db_path = tmp_path / db_name
    if watchlist is not None:
        with Cache(str(db_path), registry=provider_registry) as cache:
            for symbol in watchlist:
                cache.add_to_watchlist(symbol)

    default_provider = _IntegrationProvider()
    provider_map = dict(providers_by_id) if providers_by_id is not None else {}
    provider_map.setdefault(YFINANCE_CONNECTION_ID, default_provider)
    primary = provider_map[YFINANCE_CONNECTION_ID]

    if keyring is not None:
        monkeypatch.setattr(
            controller_module,
            "initialize_keyring_credential_store",
            lambda *, registry: initialize_keyring_credential_store(keyring, registry=registry),
        )
    monkeypatch.setattr(
        provider_session_module,
        "provider_availability_by_name",
        lambda connections, _access, _registry: {
            conn.provider_name: ProviderAvailability(True, None) for conn in connections
        },
    )

    def create_provider(connection: ProviderConnection, _store: object) -> DataProvider:
        return provider_map.get(connection.connection_id, primary)

    monkeypatch.setattr(ProviderRegistry, "create_provider", staticmethod(create_provider))
    monkeypatch.setattr(_FixedDateTime, "frozen", frozen_now)
    monkeypatch.setattr(controller_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(extension_runtime_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)

    warnings: list[tuple[str, str]] = []
    infos: list[tuple[str, str]] = []
    basis_prompts: list[str] = []

    def handle_warning(_parent: QWidget | None, title: str, message: str) -> None:
        warnings.append((title, message))
        if not allow_warnings:
            raise AssertionError(f"Unexpected warning dialog: {title}: {message}")

    def handle_info(_parent: QWidget | None, title: str, message: str) -> None:
        infos.append((title, message))

    def handle_basis(
        parent: QWidget | None, message: str,
    ) -> tuple[BasisChangeChoice, bool] | None:
        basis_prompts.append(message)
        if basis_handler is not None:
            return basis_handler(parent, message)
        raise AssertionError(f"Unexpected basis prompt: {message}")

    monkeypatch.setattr(controller_module, "show_warning", handle_warning)
    monkeypatch.setattr(controller_module, "show_information", handle_info)
    monkeypatch.setattr(controller_module, "ask_basis_change_choice", handle_basis)
    monkeypatch.setattr(application_settings_module, "show_warning", handle_warning)
    monkeypatch.setattr(application_settings_module, "show_information", handle_info)
    monkeypatch.setattr(data_quality_tab_module, "show_warning", handle_warning)
    monkeypatch.setattr(data_quality_tab_module, "show_information", handle_info)

    window = MainWindow(
        db_path=str(db_path),
        provider_connection_id=None,
        provider_registry=provider_registry,
    )
    finalized: list[bool] = []
    window.close_finalized.connect(lambda: finalized.append(True))
    qtbot.addWidget(window)
    window.resize(1400, 800)
    window.show()
    qtbot.waitExposed(window)
    _wait_idle(qtbot, window)
    return _AppHarness(window, primary, provider_map, warnings, infos, basis_prompts, finalized)


def _split_button(window: MainWindow) -> QToolButton:
    button = window._symbol_bar.findChild(QToolButton, "splitViewButton")
    assert button is not None
    return button


def _click_split_toggle(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.mouseClick(_split_button(window), Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]


def _click_watchlist_symbol(qtbot: QtBot, window: MainWindow, symbol: str) -> None:
    symbol_list = window._watchlist.findChild(SymbolListWidget, "watchlistSymbols")
    assert symbol_list is not None
    for row in range(symbol_list.count()):
        item = symbol_list.item(row)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == symbol:
            rect = symbol_list.visualItemRect(item)
            viewport = symbol_list.viewport()
            assert viewport is not None
            qtbot.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=rect.center())  # type: ignore[no-untyped-call]
            return
    raise AssertionError(f"Symbol {symbol!r} not found in watchlist")


def _submit_symbol_bar(qtbot: QtBot, window: MainWindow, symbol: str) -> None:
    symbol_input = window._symbol_bar.findChild(QLineEdit, "symbolInput")
    assert symbol_input is not None
    symbol_input.setFocus()
    symbol_input.setText(symbol)
    qtbot.keyClick(symbol_input, Qt.Key.Key_Return)  # type: ignore[no-untyped-call]


def _pane_timeframe(pane: ChartPane) -> Timeframe:
    return pane.timeframe


def _source_dot_status(window: MainWindow) -> str:
    return window._data_source_status._status


def _drawn_keys(pane: ChartPane) -> set[str]:
    return {key for key, _kind in pane._chart.plot_manager.drawn_renders()}


def _draw_durable_horizontal_line(
    pane: ChartPane,
    price: float,
    *,
    persist_across_timeframes: bool,
) -> str:
    before = {key for key in _drawn_keys(pane) if key.startswith("horizontal_line_")}
    pane._extensions.on_drawing_tool_selected("horizontal_line")
    pane._extensions.on_bar_clicked(5.0, price, 0.1, 0.1)
    after = {key for key in _drawn_keys(pane) if key.startswith("horizontal_line_")}
    created = after - before
    assert len(created) == 1
    key = next(iter(created))
    req = pane._extension_runtime.config_request(key)
    assert req is not None
    edited = dict(req.params)
    edited["persist_across_sessions"] = True
    edited["persist_across_timeframes"] = persist_across_timeframes
    pane._extension_runtime.apply_config(key, edited)
    pane._reload_extensions(draw_bars=False)
    after_cfg = {k for k in _drawn_keys(pane) if k.startswith("horizontal_line_")}
    updated = after_cfg - before
    assert len(updated) == 1
    return next(iter(updated))


def _drive_settings_dialog(
    window: MainWindow,
    interact: Callable[[ApplicationSettingsDialog], None],
) -> None:
    errors: list[BaseException] = []

    def on_open() -> None:
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, ApplicationSettingsDialog)
        try:
            interact(dialog)
        except BaseException as exc:
            errors.append(exc)
        finally:
            if dialog.isVisible():
                dialog.reject()

    settings_button = window.findChild(QToolButton, "applicationSettingsButton")
    assert settings_button is not None
    QTimer.singleShot(0, on_open)
    settings_button.click()
    if errors:
        raise errors[0]


def test_split_view_end_to_end_lifecycle(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    focus_hits: list[MainWindow] = []
    filter_hits: list[MainWindow] = []
    orig_focus = MainWindow._on_app_focus_changed
    orig_filter = MainWindow.eventFilter

    def spy_focus(self: MainWindow, old: QWidget | None, new: QWidget | None) -> None:
        focus_hits.append(self)
        orig_focus(self, old, new)

    def spy_filter(self: MainWindow, watched: Any, event: Any) -> bool:
        filter_hits.append(self)
        return orig_filter(self, watched, event)

    monkeypatch.setattr(MainWindow, "_on_app_focus_changed", spy_focus)
    monkeypatch.setattr(MainWindow, "eventFilter", spy_filter)

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        watchlist=["SPY", "NVDA"],
    )
    window = harness.window
    provider = harness.provider
    single = window._single_pane
    split_btn = _split_button(window)

    qtbot.mouseClick(window._symbol_bar._tf_buttons[Timeframe.MIN15], Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _wait_idle(qtbot, window)
    assert single.timeframe == Timeframe.MIN15
    assert single.symbol == "SPY"
    assert not split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: off"

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)

    assert split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: on"
    assert isinstance(window._chart_stack, QStackedWidget)
    assert window._chart_stack.currentIndex() == 1
    assert not window._symbol_bar._tf_buttons[Timeframe.DAILY].isVisible()
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_timeframe_bar is not None and window._right_timeframe_bar is not None
    left, right = window._left_pane, window._right_pane
    assert left.timeframe == Timeframe.DAILY
    assert right.timeframe == Timeframe.MIN30
    assert left.symbol == "SPY" and right.symbol == "SPY"
    splitter = window._split_splitter
    assert isinstance(splitter, QSplitter)
    sizes = splitter.sizes()
    assert len(sizes) == 2 and sizes[0] >= 300 and sizes[1] >= 300
    assert abs(sizes[0] - sizes[1]) <= 4

    provider.level1_calls.clear()
    _click_watchlist_symbol(qtbot, window, "NVDA")
    _wait_idle(qtbot, window)

    assert left.symbol == "NVDA" and right.symbol == "NVDA"
    assert left._current_series is not None and left._current_series.symbol == "NVDA"
    assert right._current_series is not None and right._current_series.symbol == "NVDA"
    assert left.timeframe == Timeframe.DAILY
    assert right.timeframe == Timeframe.MIN30
    assert provider.level1_calls == ["NVDA"]
    assert single.active is False
    assert single.wanted_symbol == "NVDA"
    assert single.symbol == "SPY"
    assert single.timeframe == Timeframe.MIN15

    left_request_before = left._load_state.current_request
    provider.bar_calls.clear()
    qtbot.mouseClick(window._right_timeframe_bar._tf_buttons[Timeframe.MIN5], Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _wait_idle(qtbot, window)

    assert _pane_timeframe(right) == Timeframe.MIN5
    assert right._current_series is not None and right._current_series.timeframe == Timeframe.MIN5
    assert _pane_timeframe(left) == Timeframe.DAILY
    assert left._load_state.current_request is left_request_before
    assert left._current_series is not None and left._current_series.timeframe == Timeframe.DAILY
    assert all(sym == "NVDA" and tf == Timeframe.MIN5 for sym, tf, _, _ in provider.bar_calls)

    daily_only_key = _draw_durable_horizontal_line(
        left, 102.0, persist_across_timeframes=False,
    )
    assert daily_only_key in _drawn_keys(left)
    assert daily_only_key not in _drawn_keys(right)

    cross_tf_key = _draw_durable_horizontal_line(
        left, 105.0, persist_across_timeframes=True,
    )
    assert int(cross_tf_key.removeprefix("horizontal_line_")) > 0
    assert cross_tf_key in _drawn_keys(left)
    assert cross_tf_key in _drawn_keys(right)
    stored_records = window._cache.get_extension_records("horizontal_line.lines", "NVDA")
    assert len(stored_records) == 2

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)

    assert not split_btn.isChecked()
    assert split_btn.toolTip() == "Split view: off"
    assert window._chart_stack.currentIndex() == 0
    assert single.active is True
    assert left.active is False and right.active is False
    assert single.timeframe == Timeframe.MIN15
    assert window._symbol_bar._tf_buttons[Timeframe.MIN15].isChecked()
    assert single.symbol == "NVDA"
    assert single._current_series is not None
    assert single._current_series.symbol == "NVDA"
    assert single._current_series.timeframe == Timeframe.MIN15
    assert cross_tf_key in _drawn_keys(single)
    assert daily_only_key not in _drawn_keys(single)

    queue_notice("Shutdown verification notice")
    qtbot.waitUntil(lambda: bool(window._notice_dialogs), timeout=2_000)
    notice_dialog = window._notice_dialogs[0]
    assert notice_dialog.isVisible()
    notice_closed: list[bool] = []
    notice_dialog.destroyed.connect(lambda: notice_closed.append(True))

    window.close()
    assert not notice_dialog.isVisible()
    qtbot.waitUntil(lambda: window._close_finalized, timeout=5_000)

    assert harness.finalized == [True]
    assert single.stopping is True
    assert left.stopping is True
    assert right.stopping is True
    assert window._task_pool.busy is False
    assert window._task_pool.tasks == {}
    assert not window._data_workers_busy()
    assert notice_closed == [True]
    assert window._notice_dialogs == []
    assert window.findChildren(ApplicationMessageDialog) == []
    assert window._focus_tracking_installed is False
    assert window._event_filter_installed is False

    focus_hits.clear()
    filter_hits.clear()
    other = QWidget()
    edit_a = QLineEdit(other)
    edit_b = QLineEdit(other)
    qtbot.addWidget(other)
    other.show()
    other.activateWindow()
    qtbot.waitExposed(other)
    edit_a.setFocus()
    QApplication.processEvents()
    edit_b.setFocus()
    QApplication.processEvents()
    wheel = QWheelEvent(
        QPointF(2.0, 2.0),
        QPointF(2.0, 2.0),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(edit_b, wheel)
    assert window not in focus_hits
    assert window not in filter_hits


def test_split_view_provider_switch_reloads_both_panes_and_flags_hidden_single(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyring = _MemoryKeyring()
    cred_access = initialize_keyring_credential_store(keyring, registry=provider_registry)
    cred_access.store.put(
        ALPACA_PAPER_CONNECTION_ID,
        ProviderCredentials({"api_key_id": "test-key", "api_secret": "test-secret"}),
    )
    yahoo_source = _IntegrationProvider(price_offset=0.0)
    alpaca_source = _IntegrationProvider(price_offset=200.0)

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        providers_by_id={
            YFINANCE_CONNECTION_ID: yahoo_source,
            ALPACA_PAPER_CONNECTION_ID: alpaca_source,
        },
        keyring=keyring,
    )
    window = harness.window
    single = window._single_pane
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane

    assert left._current_series is not None and left._current_series.bars[-1].close < 200.0
    assert right._current_series is not None and right._current_series.bars[-1].close < 200.0
    alpaca_source.level1_calls.clear()

    def select_alpaca(dialog: ApplicationSettingsDialog) -> None:
        source_combo = dialog.findChild(QComboBox, "activeDataSource")
        assert source_combo is not None
        idx = source_combo.findData(ALPACA_PAPER_CONNECTION_ID)
        assert idx >= 0
        source_combo.setCurrentIndex(idx)
        source_combo.activated.emit(idx)
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok_btn is not None
        ok_btn.click()

    _drive_settings_dialog(window, select_alpaca)
    qtbot.waitUntil(lambda: not window._provider_session.busy, timeout=5_000)
    _wait_idle(qtbot, window)

    assert alpaca_source.check_connection_calls == 1
    assert window._cache.get_active_provider_connection_id() == ALPACA_PAPER_CONNECTION_ID
    assert left._current_series is not None and left._current_series.bars[-1].close > 250.0
    assert right._current_series is not None and right._current_series.bars[-1].close > 250.0
    assert alpaca_source.level1_calls == ["SPY"]
    source_label = window.findChild(QLabel, "dataSourceStatusLabel")
    assert source_label is not None and "Alpaca Paper" in source_label.text()
    assert single._current_series is not None and single._current_series.bars[-1].close < 200.0

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert single._current_series is not None and single._current_series.bars[-1].close > 250.0


def test_split_view_symbol_refresh_statuses_done_failed_and_offscreen(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        watchlist=["SPY", "NVDA"],
        allow_warnings=True,
    )
    window = harness.window
    provider = harness.provider
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    ns = window._selected_route.cache_namespace

    plan = window.plan_symbol_refresh(ns, "SPY")
    assert plan is not None
    plan.refresh()
    qtbot.waitUntil(
        lambda: (
            window._refresh_reload is None
            and not window._data_workers_busy()
            and (status := window.symbol_refresh_status(ns, "SPY")) is not None
            and status.state == "done"
        ),
        timeout=10_000,
    )
    done_status = window.symbol_refresh_status(ns, "SPY")
    assert done_status is not None
    assert done_status.state == "done"
    assert "SPY refreshed at" in done_status.text
    assert window._single_pane._pending_full_reload is True

    provider.error_timeframes.add(Timeframe.DAILY)
    plan_fail = window.plan_symbol_refresh(ns, "SPY")
    assert plan_fail is not None
    plan_fail.refresh()
    qtbot.waitUntil(
        lambda: window._refresh_reload is None and not window._data_workers_busy(),
        timeout=10_000,
    )
    failed_status = window.symbol_refresh_status(ns, "SPY")
    assert failed_status is not None
    assert failed_status.state == "failed"
    assert "download failed" in failed_status.text
    provider.error_timeframes.clear()

    offscreen_plan = window.plan_symbol_refresh(ns, "NVDA")
    assert offscreen_plan is not None
    offscreen_plan.refresh()
    offscreen_status = window.symbol_refresh_status(ns, "NVDA")
    assert offscreen_status is not None
    assert offscreen_status.state == "done"
    assert "It downloads when you open it." in offscreen_status.text

    gate_entered = threading.Event()
    gate_release = threading.Event()

    def hold_spy(sym: str, _tf: Timeframe, _start: datetime, _end: datetime) -> None:
        if sym == "SPY":
            gate_entered.set()
            assert gate_release.wait(10.0)

    provider.before_fetch = hold_spy
    try:
        plan_drop = window.plan_symbol_refresh(ns, "SPY")
        assert plan_drop is not None
        plan_drop.refresh()
        qtbot.waitUntil(gate_entered.is_set, timeout=5_000)
        _click_watchlist_symbol(qtbot, window, "NVDA")
    finally:
        gate_release.set()
        provider.before_fetch = None

    _wait_idle(qtbot, window)
    dropped_status = window.symbol_refresh_status(ns, "SPY")
    assert dropped_status is not None
    assert dropped_status.state == "done"
    assert "It downloads when you open it." in dropped_status.text


def test_split_view_basis_change_one_dialog_after_both_settle_and_one_reload(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "basis_split.db"
    ns = "yfinance"
    old_5m = _synthetic_bars(
        Timeframe.MIN5,
        _et(_BASIS_OLD_START, 0, 0),
        _BASIS_WEDNESDAY_CLOSE + timedelta(minutes=1),
    )
    old_30m = _synthetic_bars(
        Timeframe.MIN30,
        _et(_BASIS_OLD_START, 0, 0),
        _BASIS_WEDNESDAY_CLOSE + timedelta(minutes=1),
    )
    with Cache(str(db_path), registry=provider_registry) as cache:
        cache.add_to_watchlist("SPY")
        cache.add_to_watchlist("XBI")
        for tf, bars in ((Timeframe.MIN5, old_5m), (Timeframe.MIN30, old_30m)):
            cache.put_bars(ns, "XBI", tf, bars)
            cache.replace_bar_fetch_coverage(
                ns,
                "XBI",
                tf,
                int(_et(_BASIS_OLD_START).timestamp() * 1000),
                int(_BASIS_WEDNESDAY_CLOSE.timestamp() * 1000),
            )

    source = _IntegrationProvider()
    source.basis_ex_date = _BASIS_EX_DATE
    source.basis_ratio = 0.5
    source.basis_volume_factor = 2.0
    source.basis_timeframes = frozenset((Timeframe.MIN5, Timeframe.MIN30))

    prompt_states: list[tuple[ChartLoadPhase, ChartLoadPhase, set[Timeframe]]] = []

    def answer_basis(_parent: QWidget | None, _message: str) -> tuple[BasisChangeChoice, bool]:
        assert window._left_pane is not None and window._right_pane is not None
        recorded_tfs = {
            row.timeframe for row in window._cache.get_basis_changes(ns, "XBI")
        }
        prompt_states.append(
            (
                window._left_pane._load_state.phase,
                window._right_pane._load_state.phase,
                recorded_tfs,
            )
        )
        return (BasisChangeChoice.RESCALE, False)

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        db_name="basis_split.db",
        providers_by_id={YFINANCE_CONNECTION_ID: source},
        basis_handler=answer_basis,
    )
    window = harness.window
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    assert window._left_timeframe_bar is not None
    left, right = window._left_pane, window._right_pane

    qtbot.mouseClick(window._left_timeframe_bar._tf_buttons[Timeframe.MIN5], Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _wait_idle(qtbot, window)
    assert left.timeframe == Timeframe.MIN5 and right.timeframe == Timeframe.MIN30

    reloads: list[str] = []
    real_left_reload = left.reload_after_basis_change
    real_right_reload = right.reload_after_basis_change

    def spy_left_reload() -> None:
        reloads.append("left")
        real_left_reload()

    def spy_right_reload() -> None:
        reloads.append("right")
        real_right_reload()

    monkeypatch.setattr(left, "reload_after_basis_change", spy_left_reload)
    monkeypatch.setattr(right, "reload_after_basis_change", spy_right_reload)

    right_entered = threading.Event()
    release_right = threading.Event()

    def sync_hook(sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> None:
        if sym == "XBI" and tf == Timeframe.MIN30 and not right_entered.is_set():
            right_entered.set()
            assert release_right.wait(10.0)

    source.before_fetch = sync_hook
    try:
        _click_watchlist_symbol(qtbot, window, "XBI")
        qtbot.waitUntil(
            lambda: right_entered.is_set() and (ns, "XBI") in window._pending_basis_resolves,
            timeout=10_000,
        )
        assert harness.basis_prompts == []
    finally:
        release_right.set()
        source.before_fetch = None

    _wait_idle(qtbot, window)

    assert len(harness.basis_prompts) == 1
    assert len(prompt_states) == 1
    assert prompt_states[0][0] is ChartLoadPhase.SETTLED
    assert prompt_states[0][1] is ChartLoadPhase.SETTLED
    assert prompt_states[0][2] == {Timeframe.MIN5, Timeframe.MIN30}
    assert window._cache.get_basis_changes(ns, "XBI") == []
    assert reloads == ["left", "right"]

    old_5m_bar = old_5m[0]
    old_30m_bar = old_30m[0]
    rescaled_5m = window._cache.get_raw_bars(
        ns,
        "XBI",
        Timeframe.MIN5,
        int(old_5m_bar.timestamp.timestamp() * 1000),
        int(old_5m_bar.timestamp.timestamp() * 1000),
    )
    rescaled_30m = window._cache.get_raw_bars(
        ns,
        "XBI",
        Timeframe.MIN30,
        int(old_30m_bar.timestamp.timestamp() * 1000),
        int(old_30m_bar.timestamp.timestamp() * 1000),
    )
    assert len(rescaled_5m) == 1
    assert len(rescaled_30m) == 1
    assert rescaled_5m[0].close == pytest.approx(old_5m_bar.close * 0.5)
    assert rescaled_30m[0].close == pytest.approx(old_30m_bar.close * 0.5)


def test_split_view_settings_ok_applies_theme_last_price_and_bars_changed(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _build_main_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window = harness.window
    single = window._single_pane
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane

    assert left._current_series is not None and right._current_series is not None
    left_target_bar = left._current_series.bars[-1]
    right_target_bar = right._current_series.bars[-1]
    left_new_close = round(left_target_bar.close + 0.5, 4)
    right_new_close = round(right_target_bar.close + 0.5, 4)
    target_day = left_target_bar.timestamp.astimezone(_ET).date()

    def apply_settings(dialog: ApplicationSettingsDialog) -> None:
        theme_combo = dialog.findChild(QComboBox, "theme")
        last_price_cb = dialog.findChild(QCheckBox, "showLastPriceLine")
        tabs = dialog.findChild(QTabWidget, "applicationSettingsTabs")
        dq = dialog.findChild(DataQualityTab, "dataQualityTab")
        assert theme_combo is not None and last_price_cb is not None
        assert tabs is not None and dq is not None

        theme_combo.setCurrentText("Dark")
        last_price_cb.setChecked(False)

        tabs.setCurrentWidget(dq)
        tf_combo = dq.findChild(QComboBox, "dataQualityTimeframe")
        date_edit = dq.findChild(QDateEdit, "dataQualityDate")
        load_btn = dq.findChild(QPushButton, "loadBarsForDate")
        table = dq.findChild(QTableWidget, "dataQualityBars")
        close_spin = dq.findChild(QDoubleSpinBox, "dataQualityClose")
        apply_btn = dq.findChild(QPushButton, "applyBarCorrection")
        assert tf_combo is not None and date_edit is not None and load_btn is not None
        assert table is not None and close_spin is not None and apply_btn is not None

        date_edit.setDate(QDate(target_day.year, target_day.month, target_day.day))
        for tf, new_close in ((Timeframe.DAILY, left_new_close), (Timeframe.MIN30, right_new_close)):
            tf_combo.setCurrentIndex(tf_combo.findData(tf))
            load_btn.click()
            assert table.rowCount() >= 1
            table.setCurrentCell(table.rowCount() - 1, 0)
            close_spin.setValue(new_close)
            apply_btn.click()

        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok_btn is not None
        ok_btn.click()

    _drive_settings_dialog(window, apply_settings)

    dark_bg = window._themes["Dark"].colors["background"]
    for pane in (left, right, single):
        assert pane._chart.plot_manager._colors.background == dark_bg
        assert pane._chart.plot_manager._last_price_visible is False
    assert left._current_series is not None
    assert right._current_series is not None
    assert left._current_series.bars[-1].close == pytest.approx(left_new_close)
    assert right._current_series.bars[-1].close == pytest.approx(right_new_close)
    assert single._pending_bars_reload is True

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert single._current_series is not None
    assert single._current_series.bars[-1].close == pytest.approx(left_new_close)


def test_split_view_earnings_markers_render_on_both_panes_and_hidden_single(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    earnings_day = date(2026, 10, 21)
    upcoming_day = date(2026, 10, 29)
    source = _IntegrationProvider()
    source.past_earnings_by_symbol["SPY"] = (earnings_day,)
    source.upcoming_earnings_by_symbol["SPY"] = (upcoming_day, upcoming_day)

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        providers_by_id={YFINANCE_CONNECTION_ID: source},
    )
    window = harness.window
    single = window._single_pane
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane
    marker_key = f"@chart-event:{earnings_day.isoformat()}"

    assert marker_key not in _drawn_keys(left)
    assert marker_key not in _drawn_keys(right)

    def enable_past_earnings(dialog: ApplicationSettingsDialog) -> None:
        cb = dialog.findChild(QCheckBox, "showPastEarnings")
        assert cb is not None
        cb.setChecked(True)
        buttons = dialog.findChild(QDialogButtonBox)
        assert buttons is not None
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert ok_btn is not None
        ok_btn.click()

    _drive_settings_dialog(window, enable_past_earnings)
    qtbot.waitUntil(
        lambda: not window._earnings.busy and marker_key in _drawn_keys(left) and marker_key in _drawn_keys(right),
        timeout=5_000,
    )
    assert marker_key in _drawn_keys(left)
    assert marker_key in _drawn_keys(right)
    assert single._pending_events_refresh is True

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert marker_key in _drawn_keys(single)


def test_split_view_plugin_fault_cleans_up_both_panes_with_one_notice_dialog(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault_name = "split_fault_plugin"
    fault_label = "Split Fault Plugin"
    fault_key = f"{fault_name}_line"
    healthy_name = "split_healthy_plugin"
    healthy_label = "Split Healthy Plugin"
    healthy_key = f"{healthy_name}_line"

    with isolated_plugin_state():
        plugins_dir = tmp_path / "plugins"
        write_plugin(
            plugins_dir,
            "a_split_fault",
            fault_plugin_source(
                name=fault_name,
                label=fault_label,
                fail_in="render",
            ),
        )
        write_plugin(
            plugins_dir,
            "b_split_healthy",
            fault_plugin_source(
                name=healthy_name,
                label=healthy_label,
            ),
        )
        load_plugin_directory(plugins_dir)
        fault_mod = plugin_module("a_split_fault")

        harness = _build_main_window(provider_registry, qtbot, tmp_path, monkeypatch)
        window = harness.window
        single = window._single_pane

        from app.state import ChartExtensionState

        single._state.extensions += [
            ChartExtensionState(name=fault_name, params={"color": "#ff0000"}),
            ChartExtensionState(name=healthy_name, params={"color": "#00ff00"}),
        ]
        single._reload_extensions(draw_bars=False)
        assert fault_key in single._chart.plot_manager.active_series_keys()

        _click_split_toggle(qtbot, window)
        _wait_idle(qtbot, window)
        assert window._left_pane is not None and window._right_pane is not None
        left, right = window._left_pane, window._right_pane

        for pane in (left, right):
            pane._state.extensions += [
                ChartExtensionState(name=fault_name, params={"color": "#ff0000"}),
                ChartExtensionState(name=healthy_name, params={"color": "#00ff00"}),
            ]
            pane._reload_extensions(draw_bars=False)
            assert fault_key in pane._chart.plot_manager.active_series_keys()
            assert healthy_key in pane._chart.plot_manager.active_series_keys()

        arm(fault_mod)
        left._reload_extensions(draw_bars=False)
        qtbot.waitUntil(
            lambda: (
                bool(window._notice_dialogs)
                and fault_key not in left._chart.plot_manager.active_series_keys()
                and fault_key not in right._chart.plot_manager.active_series_keys()
            ),
            timeout=5_000,
        )

        assert is_disabled(fault_name)
        for pane in (left, right):
            pm = pane._chart.plot_manager
            assert fault_key not in pm.active_series_keys()
            assert fault_key not in pane._chart.legend._labels
            assert healthy_key in pm.active_series_keys()
        assert single._pending_drawings_reload is True

        assert len(window._notice_dialogs) == 1
        notice = window._notice_dialogs[0]
        assert isinstance(notice, ApplicationMessageDialog)
        assert notice.parentWidget() is window
        assert notice.isVisible()
        text_label = notice.findChild(QLabel, "applicationMessageText")
        assert text_label is not None and fault_label in text_label.text()

        fault_calls_before = len(fault_mod.CALLS)
        _click_split_toggle(qtbot, window)
        _wait_idle(qtbot, window)
        assert fault_key not in single._chart.plot_manager.active_series_keys()
        assert fault_key not in single._chart.legend._labels
        assert healthy_key in single._chart.plot_manager.active_series_keys()
        assert len(fault_mod.CALLS) == fault_calls_before

        notice_closed: list[bool] = []
        notice.destroyed.connect(lambda: notice_closed.append(True))

        window.close()
        assert not notice.isVisible()
        qtbot.waitUntil(lambda: window._close_finalized, timeout=5_000)
        assert notice_closed == [True]
        assert window._notice_dialogs == []
        assert window.findChildren(ApplicationMessageDialog) == []


def test_split_view_cold_symbol_single_historical_daily_download(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _IntegrationProvider()
    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        providers_by_id={YFINANCE_CONNECTION_ID: source},
    )
    window = harness.window
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane
    assert left.timeframe == Timeframe.DAILY and right.timeframe == Timeframe.MIN30

    daily_entered = threading.Event()
    intraday_entered = threading.Event()
    release_daily = threading.Event()
    daily_active = threading.Lock()
    concurrent_daily_error: list[str] = []

    def overlap_hook(sym: str, tf: Timeframe, _start: datetime, _end: datetime) -> None:
        if sym != "TSLA":
            return
        if tf == Timeframe.DAILY:
            if not daily_active.acquire(blocking=False):
                concurrent_daily_error.append("overlapping DAILY fetch")
                return
            try:
                daily_entered.set()
                assert release_daily.wait(10.0)
            finally:
                daily_active.release()
        elif tf == Timeframe.MIN30:
            intraday_entered.set()

    source.bar_calls.clear()
    source.level1_calls.clear()
    source.before_fetch = overlap_hook
    try:
        _submit_symbol_bar(qtbot, window, "TSLA")
        qtbot.waitUntil(
            lambda: daily_entered.is_set() and intraday_entered.is_set(),
            timeout=10_000,
        )
        lock = bar_sync._get_sync_lock(window._cache, "yfinance", "TSLA", "daily")
        qtbot.waitUntil(lambda: _lock_waiter_count(lock) >= 1, timeout=5_000)
    finally:
        release_daily.set()
        source.before_fetch = None

    _wait_idle(qtbot, window)

    assert concurrent_daily_error == []
    tsla_daily_calls = [
        call for call in source.bar_calls if call[0] == "TSLA" and call[1] == Timeframe.DAILY
    ]
    assert len(tsla_daily_calls) == 1
    assert source.level1_calls == ["TSLA"]
    assert left._current_series is not None and left._current_series.symbol == "TSLA"
    assert right._current_series is not None and right._current_series.symbol == "TSLA"
    assert len(left._current_series.bars) > 0
    assert len(right._current_series.bars) > 0


def _lock_waiter_count(lock: Any) -> int:
    with lock._cond:
        return len(lock._waiters)


@pytest.mark.live_polling
def test_split_view_live_refresh_updates_both_panes_in_one_cycle(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _IntegrationProvider(forming_bar_mode=True)
    open_moment = _et(_MONDAY, 10, 30)
    poll_moment = _et(_MONDAY, 10, 41)

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        providers_by_id={YFINANCE_CONNECTION_ID: source},
        frozen_now=open_moment,
    )
    window = harness.window
    window._live_refresh_timer.stop()

    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    left, right = window._left_pane, window._right_pane
    assert left.timeframe == Timeframe.DAILY and right.timeframe == Timeframe.MIN30
    assert left._current_series is not None and right._current_series is not None
    assert left._current_series.bars[-1].close == pytest.approx(_forming_close(open_moment, 0.0))
    assert right._current_series.bars[-1].timestamp == _et(_MONDAY, 10, 0).astimezone(UTC)

    monkeypatch.setattr(_FixedDateTime, "frozen", poll_moment)
    window._refresh_live_bars()
    qtbot.waitUntil(
        lambda: (
            not window._data_workers_busy()
            and not left.live_refresh_due
            and not right.live_refresh_due
        ),
        timeout=10_000,
    )
    _wait_idle(qtbot, window)

    assert left._current_series is not None and right._current_series is not None
    expected_close = _forming_close(poll_moment, 0.0)
    assert left._current_series.bars[-1].close == pytest.approx(expected_close)
    assert right._current_series.bars[-1].timestamp == _et(_MONDAY, 10, 30).astimezone(UTC)
    assert right._current_series.bars[-1].close == pytest.approx(expected_close)


def test_split_view_bad_symbol_shows_at_most_one_dialog_per_title(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _IntegrationProvider()
    source.empty_symbols.add("NOEXIST")
    source.error_symbols.add("BROKEN")

    harness = _build_main_window(
        provider_registry,
        qtbot,
        tmp_path,
        monkeypatch,
        providers_by_id={YFINANCE_CONNECTION_ID: source},
        allow_warnings=True,
    )
    window = harness.window
    _click_split_toggle(qtbot, window)
    _wait_idle(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    assert window._right_timeframe_bar is not None
    left, right = window._left_pane, window._right_pane

    harness.warnings.clear()
    _submit_symbol_bar(qtbot, window, "NOEXIST")
    _wait_idle(qtbot, window)
    assert left._current_series is not None and left._current_series.bars == []
    assert right._current_series is not None and right._current_series.bars == []
    assert [title for title, _msg in harness.warnings] == ["No Data"]
    assert _source_dot_status(window) == "connected"

    harness.warnings.clear()
    _submit_symbol_bar(qtbot, window, "BROKEN")
    _wait_idle(qtbot, window, require_settled=False)
    assert left._load_state.phase is ChartLoadPhase.FAILED
    assert right._load_state.phase is ChartLoadPhase.FAILED
    assert [title for title, _msg in harness.warnings] == ["Load Error"]
    assert _source_dot_status(window) == "error"

    qtbot.mouseClick(window._right_timeframe_bar._tf_buttons[Timeframe.MIN5], Qt.MouseButton.LeftButton)  # type: ignore[no-untyped-call]
    _wait_idle(qtbot, window, require_settled=False)
    assert [title for title, _msg in harness.warnings] == ["Load Error", "Load Error"]
