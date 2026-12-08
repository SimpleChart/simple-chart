import sqlite3
import threading
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pytestqt.qtbot import QtBot

import app.controller as controller_module
import app.provider_session as provider_session_module
from app.controller import MainWindow
from data import bar_sync, history_policy
from data.session import first_session_open_at_or_after
from app.theme import app_stylesheet, load_themes
from chart.window import ChartWidget
from data.aggregator import Aggregator, combine_bars
from data.cache import Cache
from data.models import Bar, BarCorrection, Level1Quote, MarketSnapshot, Timeframe
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
from data.provider.registry import ProviderRegistry
from data.trading_hours import US_EQUITY
from provider_support import startup_registry
from providers.yahoo import PROVIDER as YAHOO
from test_basis_change import (
    _FixedDateTime,
    _ms,
    _settled,
    _window,
)
from fixtures.providers.fakesource.implementation import TEST_TOKEN
from test_data_provider_integration import (
    ProviderWindow,
    _save_and_activate,
    provider_window,  # noqa: F401
)


_ET = ZoneInfo("America/New_York")
_LONDON = ZoneInfo("Europe/London")
_TOKYO = ZoneInfo("Asia/Tokyo")
_YAHOO_NS = "yfinance"
_ALPACA_NS = "alpaca:iex"


def _bar(timestamp: datetime, price: float, volume: int = 100) -> Bar:
    return Bar(
        timestamp=timestamp.astimezone(UTC),
        open=price,
        high=price + 2.0,
        low=price - 1.0,
        close=price + 0.5,
        volume=volume,
    )


def _independent_stock_buckets(
    bars: list[Bar],
    period_minutes: int,
    zone: ZoneInfo,
    open_time: time,
) -> list[Bar]:
    """Group 5m bars independently from (local date, elapsed // period) anchored at open_time."""
    groups: dict[tuple[date, int], list[Bar]] = {}
    for bar in bars:
        local = bar.timestamp.astimezone(zone)
        session_open = datetime.combine(local.date(), open_time, tzinfo=zone)
        elapsed_seconds = int((local - session_open).total_seconds())
        index = elapsed_seconds // (period_minutes * 60)
        groups.setdefault((local.date(), index), []).append(bar)
    return [combine_bars(group) for group in groups.values()]


def _session_5m(
    day: date,
    zone: ZoneInfo,
    segments: tuple[tuple[time, time], ...],
    base_price: float = 100.0,
) -> list[Bar]:
    bars: list[Bar] = []
    step = 0
    for start_t, end_t in segments:
        cursor = datetime.combine(day, start_t, tzinfo=zone)
        stop = datetime.combine(day, end_t, tzinfo=zone)
        while cursor < stop:
            bars.append(_bar(cursor, base_price + step * 0.25, 10 + step))
            cursor += timedelta(minutes=5)
            step += 1
    return bars


def _london_day(day: date, base_price: float = 100.0) -> list[Bar]:
    return _session_5m(day, _LONDON, ((time(8, 0), time(16, 30)),), base_price)


def _tokyo_day(day: date, base_price: float = 200.0) -> list[Bar]:
    return _session_5m(
        day, _TOKYO, ((time(9, 0), time(11, 30)), (time(12, 30), time(15, 30))), base_price,
    )


def _us_day(day: date, base_price: float = 300.0) -> list[Bar]:
    return _session_5m(day, _ET, ((time(9, 30), time(16, 0)),), base_price)


class _RecordingProvider(DataProvider):
    def __init__(
        self,
        bars_by_symbol: dict[str, dict[Timeframe, list[Bar]]] | None = None,
        *,
        limit: timedelta | None = timedelta(days=55),
        page_span: timedelta | None = None,
    ) -> None:
        self.bars_by_symbol = bars_by_symbol or {}
        self.limit = limit
        self.page_span = page_span
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []
        self._lock = threading.Lock()
        self.gate_symbol: str | None = None
        self.gate = threading.Event()
        self.gated = threading.Event()

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        with self._lock:
            self.calls.append((symbol, timeframe, start, end))
        if self.gate_symbol == symbol and timeframe.is_intraday:
            self.gated.set()
            assert self.gate.wait(20)
        bars = self.bars_by_symbol.get(symbol, {}).get(timeframe, [])
        if bars:
            return [bar for bar in bars if start <= bar.timestamp < end]
        # Default fallback bar on a recent weekday inside the US regular session.
        day = end.astimezone(_ET).date()
        while day.weekday() >= 5 or datetime.combine(day, time(10, 0), _ET) >= end:
            day -= timedelta(days=1)
        stamp = (
            datetime.combine(day, time(10, 0), _ET)
            if timeframe.is_intraday
            else datetime.combine(day - timedelta(days=day.weekday() if timeframe == Timeframe.WEEKLY else 0), time.min, UTC)
        )
        return [_bar(stamp, 50.0)]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def earliest_history_start(self, timeframe: Timeframe, end: datetime) -> datetime | None:
        if timeframe.is_intraday and self.limit is not None:
            return end - self.limit
        return None

    def history_page_span(self, timeframe: Timeframe) -> timedelta | None:
        return self.page_span if timeframe.is_intraday else None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30,
            Timeframe.DAILY, Timeframe.WEEKLY,
        ]


def _dump(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as connection:
        return list(connection.iterdump())


# ------------------------------------------------------------------
# A.1 TradingHours.stock_session declarations
# ------------------------------------------------------------------


def test_trading_hours_stock_session_default_and_validation() -> None:
    assert US_EQUITY.stock_session is True
    with pytest.raises(ValueError, match="Invalid trading hours"):
        replace(US_EQUITY, stock_session="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("AAPL", True),
        ("BRK-B", True),
        ("7203.T", True),
        ("VOD.L", True),
        ("^GSPC", True),
        ("^DJI", True),
        ("^IXIC", True),
        ("^NDX", True),
        ("^RUT", True),
        ("^SOX", True),
        ("^FTSE", True),
        ("^GDAXI", True),
        ("^N225", True),
        ("^HSI", True),
        ("GC=F", False),
        ("ES=F", False),
        ("BTC-USD", False),
        ("EURUSD=X", False),
        ("^VIX", False),
        ("UNKNOWN_999", None),
    ],
)
def test_yahoo_declares_stock_session_explicitly(
    symbol: str, expected: bool | None,
) -> None:
    hours = YAHOO.trading_hours(symbol)
    if expected is None:
        assert hours is None
    else:
        assert hours is not None
        assert hours.stock_session is expected


# ------------------------------------------------------------------
# A.2 & A.3 Buttons, 30m fallback, pending/superseded loads, themes
# ------------------------------------------------------------------


def test_timeframe_buttons_follow_stock_session_across_symbol_families(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _RecordingProvider()
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, provider)
    btn39 = window._symbol_bar._tf_buttons[Timeframe.MIN39]
    btn65 = window._symbol_bar._tf_buttons[Timeframe.MIN65]

    cases = [
        ("AAPL", True),
        ("GC=F", False),
        ("BTC-USD", False),
        ("EURUSD=X", False),
        ("^VIX", False),
        ("^GSPC", True),
        ("7203.T", True),
        ("UNKNOWN_999", True),
    ]
    for symbol, expected_enabled in cases:
        window._symbol_bar.symbol_changed.emit(symbol)
        # Buttons must already be right before the load finishes.
        assert btn39.isEnabled() is expected_enabled, symbol
        assert btn65.isEnabled() is expected_enabled, symbol
        if expected_enabled:
            assert btn39.toolTip() == ""
            assert btn65.toolTip() == ""
        else:
            assert btn39.toolTip() and btn39.toolTip().endswith(".")
            assert btn65.toolTip() == btn39.toolTip()
        _settled(qtbot, window)
        assert btn39.isEnabled() is expected_enabled, symbol
        assert btn65.isEnabled() is expected_enabled, symbol


@pytest.mark.parametrize("start_tf", [Timeframe.MIN39, Timeframe.MIN65])
def test_switching_from_39m_or_65m_to_futures_loads_30m_once_and_stays_when_returning(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start_tf: Timeframe,
) -> None:
    provider = _RecordingProvider()
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, provider)
    window._symbol_bar._tf_buttons[start_tf].click()
    _settled(qtbot, window)
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.timeframe == start_tf

    provider.calls.clear()
    window._symbol_bar.symbol_changed.emit("GC=F")
    # Before the load finishes, state and buttons already agree on 30m.
    assert window._single_pane._state.timeframe == Timeframe.MIN30
    assert window._symbol_bar._tf_buttons[Timeframe.MIN30].isChecked()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isChecked()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isChecked()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()

    _settled(qtbot, window)
    assert window._single_pane._state.timeframe == Timeframe.MIN30
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.symbol == "GC=F"
    assert window._single_pane._current_series.timeframe == Timeframe.MIN30
    intraday_calls = [
        tf for sym, tf, _, _ in provider.calls if sym == "GC=F" and tf.is_intraday
    ]
    assert intraday_calls == [Timeframe.MIN30]

    # Going back to a stock re-enables 39m/65m and stays on 30m.
    provider.calls.clear()
    window._symbol_bar.symbol_changed.emit("AAPL")
    assert window._single_pane._state.timeframe == Timeframe.MIN30
    assert window._symbol_bar._tf_buttons[Timeframe.MIN30].isChecked()
    assert window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()
    _settled(qtbot, window)
    assert window._single_pane._state.timeframe == Timeframe.MIN30
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.symbol == "AAPL"
    assert window._single_pane._current_series.timeframe == Timeframe.MIN30


def test_pending_and_superseded_loads_keep_buttons_matching_current_symbol(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _RecordingProvider()
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, provider)
    window._symbol_bar._tf_buttons[Timeframe.MIN30].click()
    _settled(qtbot, window)

    # Start a gated GC=F load, then supersede it with AAPL before GC=F finishes.
    provider.gate_symbol = "GC=F"
    window._symbol_bar.symbol_changed.emit("GC=F")
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    qtbot.waitUntil(provider.gated.is_set)

    window._symbol_bar.symbol_changed.emit("AAPL")
    assert window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()
    provider.gate.set()
    _settled(qtbot, window)

    assert window._single_pane._current_series is not None and window._single_pane._current_series.symbol == "AAPL"
    assert window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()

    # Superseded stock load replaced by a non-stock while still debounced (pending).
    window._symbol_bar.symbol_changed.emit("MSFT")
    assert window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    window._symbol_bar.symbol_changed.emit("BTC-USD")
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()
    _settled(qtbot, window)
    assert window._single_pane._current_series is not None and window._single_pane._current_series.symbol == "BTC-USD"
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()


def test_startup_with_futures_watchlist_disables_stock_timeframes(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "chart.db"
    registry = startup_registry()
    with Cache(str(db_path), registry=registry) as cache:
        cache.add_to_watchlist("GC=F")
    provider = _RecordingProvider()
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test"),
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
        staticmethod(lambda _connection, _store: provider),
    )
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [])
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)

    window = MainWindow(str(db_path), provider_registry=registry)
    qtbot.addWidget(window)
    assert window._single_pane._state.symbol == "GC=F"
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()
    _settled(qtbot, window)
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN39].isEnabled()
    assert not window._symbol_bar._tf_buttons[Timeframe.MIN65].isEnabled()


def test_switching_source_updates_timeframe_buttons_when_hours_differ(
    provider_window: ProviderWindow, qtbot: QtBot,  # noqa: F811
) -> None:
    window = provider_window.window
    btn30 = window._symbol_bar._tf_buttons[Timeframe.MIN30]
    btn39 = window._symbol_bar._tf_buttons[Timeframe.MIN39]
    btn65 = window._symbol_bar._tf_buttons[Timeframe.MIN65]

    window._symbol_bar.symbol_changed.emit("GC=F")
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    assert not btn39.isEnabled() and not btn65.isEnabled()

    # FakeSource declares US_EQUITY (stock_session=True) for all symbols.
    _save_and_activate(window, TEST_TOKEN, qtbot)
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    assert btn39.isEnabled() and btn65.isEnabled()

    btn39.click()
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    assert window._single_pane._state.timeframe == Timeframe.MIN39

    # Switching back to Yahoo disables 39m/65m and moves the chart to 30m.
    window._commit_provider_route(window._router.fallback_route)
    assert window._single_pane._state.timeframe == Timeframe.MIN30  # type: ignore[comparison-overlap]
    assert btn30.isChecked()
    assert not btn39.isEnabled() and not btn65.isEnabled()
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.timeframe == Timeframe.MIN30


def test_disabled_timeframe_buttons_have_disabled_style_in_light_and_dark() -> None:
    themes, notices = load_themes(Path("/nonexistent-theme-dir"))
    assert notices == []
    for name in ("Light", "Dark"):
        theme = themes[name]
        sheet = app_stylesheet(theme)
        assert "QPushButton#timeframeButton:disabled" in sheet
        disabled_block = sheet.split("QPushButton#timeframeButton:disabled", 1)[1].split("}", 1)[0]
        assert f"color: {theme.colors['text_disabled']};" in disabled_block
        assert f"background-color: {theme.colors['panel']};" in disabled_block
        assert theme.colors["text_disabled"] != theme.colors["foreground"]


# ------------------------------------------------------------------
# B.1 & B.2 Foreign stock 39m/65m grids, live refresh, backfill, cache rebuild
# ------------------------------------------------------------------


@pytest.mark.parametrize("timeframe", [Timeframe.MIN39, Timeframe.MIN65])
@pytest.mark.parametrize(
    ("symbol", "zone", "open_time", "day", "eastern_midnight_utc"),
    [
        pytest.param("VOD.L", _LONDON, time(8, 0), date(2026, 7, 6), None, id="vod-summer"),
        pytest.param("VOD.L", _LONDON, time(8, 0), date(2026, 1, 12), None, id="vod-winter"),
        pytest.param(
            "7203.T", _TOKYO, time(9, 0), date(2026, 7, 6),
            datetime(2026, 7, 6, 4, 0, tzinfo=UTC), id="tokyo-summer",
        ),
        pytest.param(
            "7203.T", _TOKYO, time(9, 0), date(2026, 1, 12),
            datetime(2026, 1, 12, 5, 0, tzinfo=UTC), id="tokyo-winter",
        ),
    ],
)
def test_foreign_stock_buckets_align_to_local_open_in_summer_and_winter(
    tmp_path: Path,
    timeframe: Timeframe,
    symbol: str,
    zone: ZoneInfo,
    open_time: time,
    day: date,
    eastern_midnight_utc: datetime | None,
) -> None:
    raw = _london_day(day) if symbol == "VOD.L" else _tokyo_day(day)
    period = timeframe.minutes
    assert period is not None
    expected = _independent_stock_buckets(raw, period, zone, open_time)

    provider = _RecordingProvider({symbol: {Timeframe.MIN5: raw}}, limit=timedelta(days=55))
    aggregator = Aggregator(provider, YAHOO.trading_hours)
    now = raw[-1].timestamp + timedelta(minutes=10)

    # Direct Aggregator.fetch_bars path
    assert aggregator.fetch_bars(symbol, timeframe, raw[0].timestamp, now) == expected

    # Production cache/controller fetch path
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        series = bar_sync.fetch_series(
            aggregator, cache, _YAHOO_NS, symbol, timeframe, now,
        )
    assert series.bars == expected
    assert series.bars[0].timestamp == datetime.combine(day, open_time, tzinfo=zone).astimezone(UTC)
    if eastern_midnight_utc is not None:
        # No stub bar split at Eastern midnight (13:00 JST summer / 14:00 JST winter).
        assert all(bar.timestamp != eastern_midnight_utc for bar in series.bars)


@pytest.mark.parametrize("timeframe", [Timeframe.MIN39, Timeframe.MIN65])
@pytest.mark.parametrize(
    ("symbol", "zone", "open_time", "make_day", "first_now", "second_now", "eastern_boundary"),
    [
        pytest.param(
            "7203.T", _TOKYO, time(9, 0), _tokyo_day,
            datetime(2026, 7, 8, 4, 10, tzinfo=UTC),
            datetime(2026, 7, 8, 6, 35, tzinfo=UTC),
            datetime(2026, 7, 8, 4, 0, tzinfo=UTC),
            id="tokyo-across-eastern-midnight",
        ),
        pytest.param(
            "VOD.L", _LONDON, time(8, 0), _london_day,
            datetime(2026, 7, 8, 13, 40, tzinfo=UTC),
            datetime(2026, 7, 8, 15, 35, tzinfo=UTC),
            datetime(2026, 7, 8, 13, 30, tzinfo=UTC),
            id="london-across-eastern-open",
        ),
    ],
)
@pytest.mark.live_polling
def test_foreign_live_refresh_keeps_local_grid_with_no_eastern_stub(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: Timeframe,
    symbol: str,
    zone: ZoneInfo,
    open_time: time,
    make_day: Any,
    first_now: datetime,
    second_now: datetime,
    eastern_boundary: datetime,
) -> None:
    day = date(2026, 7, 8)
    raw = make_day(day)
    period = timeframe.minutes
    assert period is not None
    expected_full = _independent_stock_buckets(raw, period, zone, open_time)

    provider = _RecordingProvider({symbol: {Timeframe.MIN5: raw}}, limit=timedelta(days=55))
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, provider)
    monkeypatch.setattr(_FixedDateTime, "frozen", first_now)

    window._symbol_bar.symbol_changed.emit(symbol)
    _settled(qtbot, window)
    window._symbol_bar._tf_buttons[timeframe].click()
    _settled(qtbot, window)

    first_series = window._single_pane._current_series
    assert first_series is not None
    if symbol == "7203.T":
        assert all(bar.timestamp != eastern_boundary for bar in first_series.bars)

    monkeypatch.setattr(_FixedDateTime, "frozen", second_now)
    window._refresh_live_bars()
    _settled(qtbot, window)

    second_series = window._single_pane._current_series
    assert second_series is not None
    assert second_series.bars == expected_full
    if symbol == "7203.T":
        assert all(bar.timestamp != eastern_boundary for bar in second_series.bars)


@pytest.mark.parametrize("timeframe", [Timeframe.MIN39, Timeframe.MIN65])
@pytest.mark.parametrize(
    ("symbol", "zone", "open_time", "make_day"),
    [
        ("VOD.L", _LONDON, time(8, 0), _london_day),
        ("7203.T", _TOKYO, time(9, 0), _tokyo_day),
    ],
)
def test_foreign_two_phase_backfill_matches_independent_grid(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: Timeframe,
    symbol: str,
    zone: ZoneInfo,
    open_time: time,
    make_day: Any,
) -> None:
    end_day = date(2026, 7, 10)
    days = [
        day for offset in range(90, -1, -1)
        if (day := end_day - timedelta(days=offset)).weekday() < 5
    ]
    raw = [bar for i, day in enumerate(days) for bar in make_day(day, 100.0 + i)]
    period = timeframe.minutes
    assert period is not None
    now = raw[-1].timestamp + timedelta(minutes=10)

    provider = _RecordingProvider(
        {symbol: {Timeframe.MIN5: raw}},
        limit=timedelta(days=80),
        page_span=timedelta(days=20),
    )
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, provider)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    recent_series: list[Any] = []
    original_recent = window._single_pane._on_chart_recent_ready

    def capture_recent(request: Any, series: Any) -> None:
        recent_series.append(series)
        original_recent(request, series)

    monkeypatch.setattr(window._single_pane, "_on_chart_recent_ready", capture_recent)
    window._symbol_bar.symbol_changed.emit(symbol)
    _settled(qtbot, window)
    window._symbol_bar._tf_buttons[timeframe].click()
    _settled(qtbot, window)

    finished = window._single_pane._current_series
    assert finished is not None
    assert recent_series, "expected two-phase recent render before backfill"
    history_start = history_policy.history_start(
        timeframe, window._route_for_symbol(symbol).aggregator, now, YAHOO.trading_hours(symbol),
    )
    expected = _independent_stock_buckets(
        [bar for bar in raw if bar.timestamp >= history_start], period, zone, open_time,
    )
    assert finished.bars == expected
    assert recent_series[-1].bars == finished.bars[-len(recent_series[-1].bars):]


def test_cache_refresh_provider_bar_rebuilds_foreign_stock_on_local_grid(
    tmp_path: Path,
) -> None:
    day = date(2026, 7, 8)
    raw = _tokyo_day(day)
    hours = YAHOO.trading_hours("7203.T")
    assert hours is not None
    # Bar at 13:05 JST (04:05 UTC, just after 00:00 EDT).
    target_index = next(
        i for i, bar in enumerate(raw) if bar.timestamp == datetime(2026, 7, 8, 4, 5, tzinfo=UTC)
    )
    target = raw[target_index]
    refreshed = Bar(target.timestamp, target.open, 999.0, target.low, target.close, 7777)
    updated_raw = raw[:target_index] + [refreshed] + raw[target_index + 1:]

    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        cache.put_bars(_YAHOO_NS, "7203.T", Timeframe.MIN5, raw)
        for tf in (Timeframe.MIN39, Timeframe.MIN65):
            assert tf.minutes is not None
            cache.put_bars(
                _YAHOO_NS, "7203.T", tf,
                _independent_stock_buckets(raw, tf.minutes, _TOKYO, time(9, 0)),
            )
        cache.refresh_provider_bar(
            _YAHOO_NS, "7203.T", Timeframe.MIN5, target.timestamp, refreshed,
            (Timeframe.MIN39, Timeframe.MIN65), hours=hours,
        )
        for tf in (Timeframe.MIN39, Timeframe.MIN65):
            assert tf.minutes is not None
            rebuilt = cache.get_raw_bars(_YAHOO_NS, "7203.T", tf, 0, 2**62)
            assert rebuilt == _independent_stock_buckets(updated_raw, tf.minutes, _TOKYO, time(9, 0))
            assert all(bar.timestamp != datetime(2026, 7, 8, 4, 0, tzinfo=UTC) for bar in rebuilt)


@pytest.mark.parametrize("timeframe", [Timeframe.MIN39, Timeframe.MIN65])
@pytest.mark.parametrize("day", [date(2026, 7, 6), date(2026, 1, 12)], ids=["summer", "winter"])
def test_us_stock_buckets_and_requests_unchanged(
    tmp_path: Path, timeframe: Timeframe, day: date,
) -> None:
    raw = _us_day(day)
    period = timeframe.minutes
    assert period is not None
    expected = _independent_stock_buckets(raw, period, _ET, time(9, 30))
    now = raw[-1].timestamp + timedelta(minutes=10)
    provider = _RecordingProvider({"AAPL": {Timeframe.MIN5: raw}}, limit=timedelta(days=55))
    aggregator = Aggregator(provider, YAHOO.trading_hours)

    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        series = bar_sync.fetch_series(
            aggregator, cache, _YAHOO_NS, "AAPL", timeframe, now,
        )
    assert series.bars == expected
    expected_start = first_session_open_at_or_after(
        now - timedelta(days=55), US_EQUITY,
    )
    assert provider.calls == [("AAPL", Timeframe.MIN5, expected_start, now)]


# ------------------------------------------------------------------
# A.4 & B.3 Saved futures/crypto untouched + one-time cache cleanup
# ------------------------------------------------------------------


def _seed_cleanup_database(db_path: Path, registry: ProviderRegistry) -> None:
    """Create a pre-cleanup database (marker removed, no temporary_daily_bars)."""
    with Cache(str(db_path), registry=registry) as cache:
        t0 = datetime(2026, 7, 6, 7, 0, tzinfo=UTC)
        bar = _bar(t0, 100.0)
        t0_ms = _ms(t0)
        cov = (t0_ms, t0_ms + 3_600_000)

        for namespace, symbol, timeframes in [
            (_YAHOO_NS, "VOD.L", (Timeframe.MIN5, Timeframe.MIN39, Timeframe.MIN65, Timeframe.DAILY)),
            (_YAHOO_NS, "7203.T", (Timeframe.MIN5, Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "^FTSE", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "SPY", (Timeframe.MIN5, Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "^GSPC", (Timeframe.MIN39, Timeframe.MIN65)),
            (_ALPACA_NS, "SPY", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "GC=F", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "BTC-USD", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "EURUSD=X", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "^VIX", (Timeframe.MIN39, Timeframe.MIN65)),
            (_YAHOO_NS, "UNKNOWN_999", (Timeframe.MIN39, Timeframe.MIN65)),
        ]:
            for tf in timeframes:
                cache.put_bars(namespace, symbol, tf, [bar])
                cache.replace_bar_fetch_coverage(namespace, symbol, tf, *cov)

        # Coverage-only row for a foreign stock (no bars rows).
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "SAP.DE", Timeframe.MIN39, *cov)
        # Bar correction on VOD.L 39m must NOT be deleted by cleanup.
        cache.put_bar_correction(
            BarCorrection(
                cache_namespace=_YAHOO_NS,
                symbol="VOD.L",
                timeframe=Timeframe.MIN39,
                timestamp=t0,
                close=101.5,
            )
        )

    # Simulate an existing DB from before step 3: no cleanup marker, no temporary_daily_bars.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "DELETE FROM application_settings WHERE setting_key = ?",
            ("foreign_stock_synthesized_bars_cleared",),
        )
        conn.execute("DROP TABLE temporary_daily_bars")


def test_cleanup_deletes_only_foreign_stock_39m_65m_and_runs_once(
    tmp_path: Path,
) -> None:
    registry = startup_registry()
    db_path = tmp_path / "cleanup.db"
    _seed_cleanup_database(db_path, registry)
    t0 = datetime(2026, 7, 6, 7, 0, tzinfo=UTC)

    with Cache(str(db_path), registry=registry) as cache:
        # Deleted: foreign stock & foreign stock index 39m/65m bars and coverage.
        for symbol in ("VOD.L", "7203.T", "^FTSE"):
            for tf in (Timeframe.MIN39, Timeframe.MIN65):
                assert cache.get_raw_bars(_YAHOO_NS, symbol, tf, 0, 2**62) == []
                assert cache.get_bar_fetch_coverage(_YAHOO_NS, symbol, tf) is None
        assert cache.get_bar_fetch_coverage(_YAHOO_NS, "SAP.DE", Timeframe.MIN39) is None

        # Kept: native bars & coverage on foreign stocks, and bar corrections.
        assert len(cache.get_raw_bars(_YAHOO_NS, "VOD.L", Timeframe.MIN5, 0, 2**62)) == 1
        assert len(cache.get_raw_bars(_YAHOO_NS, "VOD.L", Timeframe.DAILY, 0, 2**62)) == 1
        assert cache.get_bar_fetch_coverage(_YAHOO_NS, "VOD.L", Timeframe.MIN5) is not None
        assert len(cache.get_raw_bars(_YAHOO_NS, "7203.T", Timeframe.MIN5, 0, 2**62)) == 1
        with closing(sqlite3.connect(db_path)) as conn:
            corrections = conn.execute(
                "SELECT symbol, timeframe FROM bar_corrections WHERE symbol = 'VOD.L'"
            ).fetchall()
        assert corrections == [("VOD.L", "39m")]

        # Kept: US stocks, US stock index, Alpaca, futures, crypto, currency, ^VIX, unknown.
        for namespace, symbol in (
            (_YAHOO_NS, "SPY"),
            (_YAHOO_NS, "^GSPC"),
            (_ALPACA_NS, "SPY"),
            (_YAHOO_NS, "GC=F"),
            (_YAHOO_NS, "BTC-USD"),
            (_YAHOO_NS, "EURUSD=X"),
            (_YAHOO_NS, "^VIX"),
            (_YAHOO_NS, "UNKNOWN_999"),
        ):
            for tf in (Timeframe.MIN39, Timeframe.MIN65):
                assert len(cache.get_raw_bars(namespace, symbol, tf, 0, 2**62)) == 1, (namespace, symbol, tf)
                assert cache.get_bar_fetch_coverage(namespace, symbol, tf) is not None

        # Data Quality can still inspect saved futures and crypto 39m/65m rows.
        for symbol in ("GC=F", "BTC-USD"):
            for tf in (Timeframe.MIN39, Timeframe.MIN65):
                inspection = cache.get_bar_inspection(_YAHOO_NS, symbol, tf, t0)
                assert inspection is not None and inspection.raw_bar.timestamp == t0

        # Seed new VOD.L 39m bars after cleanup to prove cleanup runs once only.
        cache.put_bars(_YAHOO_NS, "VOD.L", Timeframe.MIN39, [_bar(t0, 222.0)])
        cache.replace_bar_fetch_coverage(_YAHOO_NS, "VOD.L", Timeframe.MIN39, _ms(t0), _ms(t0) + 1000)

    with closing(sqlite3.connect(db_path)) as observer:
        version_before = observer.execute("PRAGMA data_version").fetchone()
        with Cache(str(db_path), registry=registry) as cache:
            assert observer.execute("PRAGMA data_version").fetchone() == version_before
            reopened = cache.get_raw_bars(_YAHOO_NS, "VOD.L", Timeframe.MIN39, 0, 2**62)
            assert len(reopened) == 1 and reopened[0].open == 222.0
            assert cache.get_bar_fetch_coverage(_YAHOO_NS, "VOD.L", Timeframe.MIN39) is not None


def test_failed_cleanup_startup_leaves_database_unchanged(tmp_path: Path) -> None:
    registry = startup_registry()
    db_path = tmp_path / "failed_cleanup.db"
    _seed_cleanup_database(db_path, registry)

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER fail_foreign_cleanup BEFORE INSERT ON application_settings "
            "WHEN NEW.setting_key = 'foreign_stock_synthesized_bars_cleared' "
            "BEGIN SELECT RAISE(ABORT, 'cleanup interrupted'); END"
        )
    before = _dump(db_path)

    with pytest.raises(sqlite3.IntegrityError, match="cleanup interrupted"):
        Cache(str(db_path), registry=registry)
    assert _dump(db_path) == before

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("DROP TRIGGER fail_foreign_cleanup")
    with Cache(str(db_path), registry=registry) as cache:
        assert cache.get_raw_bars(_YAHOO_NS, "VOD.L", Timeframe.MIN39, 0, 2**62) == []
        assert len(cache.get_raw_bars(_YAHOO_NS, "GC=F", Timeframe.MIN39, 0, 2**62)) == 1


def test_loading_futures_chart_leaves_saved_39m_65m_rows_untouched(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "futures.db"
    saved_39 = [_bar(datetime(2026, 7, 6, 14, 0, tzinfo=UTC), 2300.0)]
    saved_65 = [_bar(datetime(2026, 7, 6, 14, 0, tzinfo=UTC), 2301.0)]
    with Cache(str(db_path), registry=startup_registry()) as cache:
        cache.put_bars(_YAHOO_NS, "GC=F", Timeframe.MIN39, saved_39)
        cache.put_bars(_YAHOO_NS, "GC=F", Timeframe.MIN65, saved_65)

    provider = _RecordingProvider()
    window = _window(qtbot, db_path, monkeypatch, provider)
    window._symbol_bar._tf_buttons[Timeframe.MIN39].click()
    _settled(qtbot, window)
    window._symbol_bar.symbol_changed.emit("GC=F")
    _settled(qtbot, window)

    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.timeframe == Timeframe.MIN30
    assert window._cache.get_raw_bars(_YAHOO_NS, "GC=F", Timeframe.MIN39, 0, 2**62) == saved_39
    assert window._cache.get_raw_bars(_YAHOO_NS, "GC=F", Timeframe.MIN65, 0, 2**62) == saved_65
