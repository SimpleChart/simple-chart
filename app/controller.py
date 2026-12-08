"""
app/controller.py

MainWindow orchestration for SimpleChart.

MainWindow coordinates the workspace UI (header, watchlist, symbol bar, chart,
status bar) and the chart-loading / history-paging / live-refresh / symbol-
refresh pipeline while delegating specialized subsystems to focused modules:
  - app/provider_session.py     (startup routing, credentials, route switching)
  - app/quotes.py               (watchlist snapshots, Level 1, company names)
  - app/chart_workers.py        (FetchWorker, OlderHistoryWorker, LiveRefreshWorker)
  - app/basis_resolver.py       (adjustment-basis cache resolution)
  - app/extension_presenter.py  (extension rendering, drawing/drag, dialogs, notices)
"""

from __future__ import annotations

import bisect
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from PyQt6.QtCore import QThread, QTimer, Qt, pyqtBoundSignal, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCloseEvent, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from app.application_settings import ApplicationSettingsDialog
from app.basis_resolver import BasisResolver
from app.chart_events import chart_event_markers
from app.chart_load_state import (
    ChartLoadPhase,
    ChartLoadRequest,
    ChartLoadState,
    FailAction,
    FinishAction,
    OlderDoneAction,
)
from app.chart_workers import (
    ChartLoadTask,
    FetchWorker,
    LiveRefreshWorker,
    OlderHistoryWorker,
    RefreshReload,
    SymbolRefresh,
)
from app.data_quality import (
    SymbolRefreshPlan,
    SymbolRefreshState,
    SymbolRefreshStatus,
)
from app.data_source_status import DataSourceStatus, SourceStatus
from app.dialogs import (
    ask_basis_change_choice,
    ask_go_to_date,
    show_information,
    show_warning,
)
from app.earnings import EarningsFeed
from app.extension_presenter import (
    DEFAULT_INITIAL_EXTENSIONS,
    ExtensionPresenter,
    drawing_tool_entries,
)
from app.extension_runtime import ChartExtensionRenderPass, ChartExtensionRuntime
from app.extension_store import ChartExtensionStore
from app.header_bar import AppHeader
from app.load_timing import LoadTimingLog
from app.market_status_bar import MarketStatusBar
from app.provider_session import ProviderSession
from app.quotes import QuoteFeed
from app.state import State
from app.symbol_bar import STOCK_ONLY_TIMEFRAMES, SymbolBar
from app.symbol_details import SymbolDetails
from app.theme import Theme, apply_theme, composite_color, contrast_text, load_themes
from app.watchlist import WatchlistWidget
from app.window_chrome import (
    MainWindowTitleBar,
    WindowResizeController,
    is_wayland_platform,
)
from chart.styles import LAST_PRICE_TAG_ALPHA, ChartColors
from chart.window import ChartWidget
from data import bar_sync, history_policy
from data.cache import Cache
from data.calendar import bars_for_n_days
from data.models import Bar, Level1Quote, OHLCVSeries, Timeframe
from data.provider import ProviderAvailability
from data.provider.config import ProviderConnection
from data.provider.credentials import CredentialStore, initialize_keyring_credential_store
from data.provider.registry import ProviderRegistry
from data.provider.routing import DataRoute
from data.provider.spec import Capability
from data.session import (
    daily_bar_date,
    daily_date_start,
    daily_read_end,
    intraday_session_dates,
)
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import TradingHours
from simplechart.api import MarkerRender, series_arrays
from simplechart.extensions._guard import is_disabled, queue_notice

PROJECT_THEMES_DIR = Path(__file__).resolve().parent.parent / "themes"
USER_THEMES_DIR = Path.home() / ".simplechart" / "themes"

# Default initial extension set loaded on every newly opened symbol.
INITIAL_EXTENSIONS: list[tuple[str, dict[str, Any]]] = list(DEFAULT_INITIAL_EXTENSIONS)

_LIVE_REFRESH_MS = 15_000
_CHART_LOAD_DEBOUNCE_MS = 100
_MAX_ACTIVE_CHART_LOADS = 8
# Minimum spacing between interim re-renders while backfill unlocks content.
_HISTORY_REFRESH_INTERVAL_MS = 1000
_CARRIED_OVERLAY_DELAY_MS = 250
_OLDER_HISTORY_ERROR_MS = 10_000
_STOCK_TIMEFRAME_FALLBACK = Timeframe.MIN30


def _go_to_date_start_ms(target: date, hours: TradingHours | None) -> int:
    start = daily_date_start(target, hours)
    if hours is not None and hours.rollover != dt_time.min:
        rollover_start = datetime.combine(
            target - timedelta(days=1),
            hours.rollover,
            tzinfo=hours.timezone,
        ).astimezone(timezone.utc)
        start = min(start, rollover_start)
    return datetime_to_ms(start)


def _numpy_day(day: object) -> date:
    return date.fromisoformat(str(day))


def _five_session_width(dates: np.ndarray, first: int, last: int) -> float:
    span_first = first
    for _ in range(2):
        if span_first == 0:
            break
        span_first = int(np.searchsorted(dates, dates[span_first - 1], side="left"))
    span_last = last
    for _ in range(2):
        if span_last + 1 >= len(dates):
            break
        span_last = int(np.searchsorted(dates, dates[span_last + 1], side="right")) - 1
    return float(span_last - span_first + 1)


def _clock_text(moment: datetime) -> str:
    """Local wall-clock time like "2:04 AM"."""
    local = moment.astimezone()
    meridiem = "AM" if local.hour < 12 else "PM"
    return f"{local.hour % 12 or 12}:{local.minute:02d} {meridiem}"


def _refreshed_off_screen_text(symbol: str, rewound_at: datetime) -> str:
    return (
        f"{symbol} refreshed at {_clock_text(rewound_at)}. "
        "It downloads when you open it."
    )


def _carried_load_text(symbol: str, timeframe: Timeframe, target: date) -> str:
    return (
        f"Loading {symbol} {timeframe.value} back to "
        f"{target.strftime('%b')} {target.day}, {target.year}\u2026"
    )


def _carried_progress_fraction(
    newest_ms: int, target_ms: int, earliest_ms: int,
) -> float | None:
    span = newest_ms - target_ms
    if span <= 0:
        return None
    return max(0.0, min(1.0, (newest_ms - earliest_ms) / span))


def _chart_colors(theme: Theme) -> ChartColors:
    c = theme.colors
    # Grid lines use the axis color; the theme's grid supplies their alpha.
    grid_alpha = int(c["grid"][7:9] or "ff", 16)
    tag_alpha = int(LAST_PRICE_TAG_ALPHA, 16) / 255
    tag_fill = composite_color(c["last_price"], c["background"], tag_alpha)
    return ChartColors(
        background=c["background"],
        foreground=c["foreground"],
        hollow_body=c["background"],
        grid_alpha=(grid_alpha + 0.5) / 255,
        crosshair=c["crosshair"],
        candle_up=c["candle_up"],
        candle_down=c["candle_down"],
        volume_up=c["volume_up"],
        volume_down=c["volume_down"],
        legend_hidden=c["text_disabled"],
        last_price=c["last_price"],
        last_price_text=contrast_text(tag_fill),
        overlay_background=c["panel"],
        overlay_border=c["panel_border"],
        overlay_track=c["raised"],
        overlay_accent=c["primary"],
    )


class _BackgroundComponent(Protocol):
    @property
    def busy(self) -> bool: ...
    @property
    def idle(self) -> pyqtBoundSignal: ...
    def stop(self) -> None: ...


class MainWindow(QMainWindow):
    """
    The application's main window.

    Layout:
        ┌─────────────────────────────────┐
        │  MainWindowTitleBar (Wayland)   │
        ├─────────────────────────────────┤
        │  AppHeader                      │
        ├───────────┬─────────────────────┤
        │ Watchlist │ SymbolBar + Chart   │
        ├───────────┴─────────────────────┤
        │  MarketStatusBar                │
        └─────────────────────────────────┘
    """

    # (cache namespace, symbol) after a symbol refresh rewinds its cache.
    symbol_rewound: pyqtSignal = pyqtSignal(str, str)
    # (cache namespace, symbol) each time its refresh status changes.
    symbol_refresh_status_changed: pyqtSignal = pyqtSignal(str, str)
    # Emitted once all workers have drained and cleanup has finished during close.
    close_finalized: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        db_path: str,
        provider_connection_id: str | None = None,
        *,
        provider_registry: ProviderRegistry,
    ) -> None:
        super().__init__()
        self._uses_custom_window_chrome = is_wayland_platform(
            QGuiApplication.platformName()
        )
        if self._uses_custom_window_chrome:
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Simple Chart")
        self.resize(1400, 800)

        # ------------------------------------------------------------------
        # Data layer & provider session
        # ------------------------------------------------------------------
        self._db_path = db_path
        self._provider_registry = provider_registry
        self._cache = Cache(db_path, registry=provider_registry)
        self._load_timing = LoadTimingLog.from_environment(
            Path(db_path).parent / "diagnostics",
            os.environ,
        )
        self._provider_session = ProviderSession(
            self._cache,
            provider_registry,
            provider_connection_id,
            credential_initializer=initialize_keyring_credential_store,
            parent=self,
        )
        self._router = self._provider_session.router
        self._connections_needing_activation: set[str] = set()
        self._basis_resolver = BasisResolver(self._cache)

        self._provider_session.route_committed.connect(self._commit_provider_route)
        self._provider_session.activation_failed.connect(self._on_provider_activation_failed)
        self._provider_session.status_message.connect(self._show_status_message)
        self._provider_session.status_cleared.connect(self._clear_status_message)

        # ------------------------------------------------------------------
        # App state & extension presenter
        # ------------------------------------------------------------------
        self._state = State()
        self._extension_store = ChartExtensionStore(self._state, self._cache)
        self._extension_runtime = ChartExtensionRuntime(
            self._state,
            self._cache,
            self._extension_store,
            history_policy.DEFAULT_LOOKBACK_DAYS,
            self._selected_route.cache_namespace,
            daily_reference_window=self._daily_reference_window,
        )
        self._extensions = ExtensionPresenter(
            self,
            self._state,
            self._extension_runtime,
            get_interactive_series=self._interactive_series,
            get_current_series=lambda: self._current_series,
            get_current_request=lambda: self._load_state.current_request,
            get_event_markers=self._chart_event_markers_for,
            reload_extensions=self._reload_extensions,
            flush_held_history_merge=self._flush_held_history_merge,
            is_stopping=lambda: self._closing or self._load_state.stopping,
            get_initial_extensions=lambda: INITIAL_EXTENSIONS,
            show_warning_fn=lambda parent, title, msg: show_warning(parent, title, msg),
            show_information_fn=lambda parent, title, msg: show_information(parent, title, msg),
            parent=self,
        )

        # ------------------------------------------------------------------
        # UI chrome & workspace widgets
        # ------------------------------------------------------------------
        theme = self._start_theme()
        frame = QFrame()
        frame.setObjectName("appFrame")
        frame_border_width = 3 if self._uses_custom_window_chrome else 5
        frame.setProperty("customChrome", self._uses_custom_window_chrome)

        root_layout = QVBoxLayout(frame)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self._window_title_bar: MainWindowTitleBar | None = None
        self._window_resize_controller: WindowResizeController | None = None
        if self._uses_custom_window_chrome:
            self._window_title_bar = MainWindowTitleBar(self, frame)
            root_layout.addWidget(self._window_title_bar)
            self._window_resize_controller = WindowResizeController(
                frame,
                frame_border_width,
            )

        self._app_header = AppHeader()
        self._symbol_details = SymbolDetails(self._router, self)
        self._app_header.details_requested.connect(self._open_symbol_details)
        root_layout.addWidget(self._app_header)

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        root_layout.addLayout(main_layout)

        self._watchlist = WatchlistWidget(
            symbols=self._cache.get_watchlist(),
            on_add=self._on_watchlist_add,
            on_remove=self._on_watchlist_remove,
            on_reorder=self._on_watchlist_reorder,
            parent=frame,
        )
        self._watchlist.symbol_selected.connect(self._on_watchlist_symbol_selected)
        main_layout.addWidget(self._watchlist)

        chart_area = QWidget()
        chart_layout = QVBoxLayout(chart_area)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.setSpacing(0)

        self._symbol_bar = SymbolBar(self._router)
        self._data_source_status = DataSourceStatus(
            fallback_display_name=provider_registry.fallback_provider.display_name,
        )
        self._market_status_bar = MarketStatusBar(self._data_source_status, frame)
        root_layout.addWidget(self._market_status_bar)

        self._earnings = EarningsFeed(self._router, self)
        self._earnings.upcoming_changed.connect(self._set_upcoming_earnings)
        self._earnings.history_changed.connect(self._extensions.refresh_chart_event_markers)

        self._quotes = QuoteFeed(
            self._db_path,
            self._cache,
            self._router,
            self._provider_registry,
            get_watchlist_symbols=self._watchlist.symbols,
            get_active_symbol=lambda: self._state.symbol,
            clock=lambda: datetime.now(tz=timezone.utc),
            cache_factory=lambda *args, **kwargs: Cache(*args, **kwargs),
            parent=self,
        )
        self._quotes.snapshots_ready.connect(self._on_watchlist_snapshots_ready)
        self._quotes.level1_ready.connect(self._on_level1_ready)
        self._quotes.status_message.connect(self._show_status_message)

        self._background_components: tuple[_BackgroundComponent, ...] = (
            self._symbol_details,
            self._symbol_bar.search,
            self._earnings,
            self._provider_session,
            self._quotes,
        )
        for component in self._background_components:
            component.idle.connect(self._maybe_finalize_close)

        self._chart = ChartWidget(
            on_toggle=self._extensions.on_extension_toggled,
            on_configure=self._extensions.on_extension_configure,
            on_remove=self._extensions.on_extension_remove,
            on_add=self._extensions.on_add_extension,
            on_drawing_tool=self._extensions.on_drawing_tool_selected,
            drawing_tools=drawing_tool_entries(),
            colors=_chart_colors(theme),
        )
        self._extensions.attach_chart(self._chart)
        self._chart.plot_manager.set_last_price_visible(
            self._cache.get_show_last_price_line()
        )
        self._chart.plot_manager.set_chart_time(
            self._cache.get_chart_time()
        )
        chart_layout.addWidget(self._symbol_bar)
        chart_layout.addWidget(self._chart)
        main_layout.addWidget(chart_area)
        self.setCentralWidget(frame)

        # Wire chart interactions to ExtensionPresenter and MainWindow.
        self._chart.interactions.on_bar_clicked(self._extensions.on_bar_clicked)
        self._chart.interactions.on_bar_right_clicked(self._extensions.on_bar_right_clicked)
        self._chart.interactions.on_mouse_move(self._extensions.on_mouse_move)
        self._chart.interactions.on_drag_start(self._extensions.on_drag_start)
        self._chart.interactions.on_drag_move(self._extensions.on_drag_move)
        self._chart.interactions.on_drag_finish(self._extensions.on_drag_finish)
        self._chart.interactions.on_drag_cancel(self._extensions.on_drag_cancel)
        self._chart.on_cancel(self._extensions.on_cancel_shortcut)
        self._chart.on_commit(self._extensions.on_commit_shortcut)
        self._chart.on_symbol_entry(self._on_chart_symbol_entry)
        self._chart.older_history_wanted.connect(self._on_older_history_wanted)
        self._chart.go_to_date_requested.connect(self._on_go_to_date_requested)

        self._symbol_bar.symbol_changed.connect(self._on_symbol_changed)
        self._symbol_bar.timeframe_changed.connect(self._on_timeframe_changed)
        self._symbol_bar.settings_requested.connect(self._on_application_settings)

        # ------------------------------------------------------------------
        # Chart-load, history-paging, live-refresh, and shutdown state
        # ------------------------------------------------------------------
        self._load_state = ChartLoadState()
        self._chart_load_tasks: dict[int, ChartLoadTask] = {}
        self._symbol_refreshes: dict[tuple[str, str], SymbolRefresh] = {}
        self._symbol_refresh_statuses: dict[tuple[str, str], SymbolRefreshStatus] = {}
        self._refresh_reload: RefreshReload | None = None

        self._last_history_refresh = 0.0
        self._history_refresh_timer = QTimer(self)
        self._history_refresh_timer.setSingleShot(True)
        self._history_refresh_timer.timeout.connect(self._refresh_partial_history)

        self._carried_overlay_text = ""
        self._carried_overlay_progress: float | None = None
        self._carried_overlay_timer = QTimer(self)
        self._carried_overlay_timer.setSingleShot(True)
        self._carried_overlay_timer.setInterval(_CARRIED_OVERLAY_DELAY_MS)
        self._carried_overlay_timer.timeout.connect(self._show_carried_overlay)

        self._quote_refreshed_generation: int | None = None
        self._chart_load_timer = QTimer(self)
        self._chart_load_timer.setSingleShot(True)
        self._chart_load_timer.setInterval(_CHART_LOAD_DEBOUNCE_MS)
        self._chart_load_timer.timeout.connect(self._dispatch_pending_chart_load)

        self._closing = False
        self._close_finalized = False
        self._close_finalize_scheduled = False

        self._live_refresh_timer = QTimer(self)
        self._live_refresh_timer.setInterval(_LIVE_REFRESH_MS)
        self._live_refresh_timer.timeout.connect(self._refresh_live_bars)
        self._live_refresh_failing = False

        self._bar_correction_notice: str | None = None
        self._extension_notice: str | None = None
        self._history_status_message: str | None = None
        self._market_status_bar.messageChanged.connect(self._on_status_message_changed)

        # Announce startup plugin/theme notices once the window event loop turns.
        self._extensions.install_disable_handler()

        # Load the initial symbol: first watchlist entry, or SPY.
        watchlist = self._cache.get_watchlist()
        initial_symbol = watchlist[0] if watchlist else "SPY"
        self._state.symbol = initial_symbol
        self._symbol_bar.set_symbol(initial_symbol)
        if self._provider_session.startup_fallback_reason is not None:
            self._show_status_message(
                f"{self._provider_session.startup_fallback_reason} Using "
                f"{provider_registry.fallback_provider.display_name} for this session.",
                0,
            )
        self._load()
        self._quotes.start()
        self._live_refresh_timer.start()
        self._refresh_watchlist_snapshots()

    # ------------------------------------------------------------------
    # Status bar, theme, earnings, and basic UI callbacks
    # ------------------------------------------------------------------

    def statusBar(self) -> MarketStatusBar:
        # Keep the footer inside the themed frame while retaining status messages.
        return self._market_status_bar

    def _show_status_message(self, message: str, timeout_ms: int = 0) -> None:
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(message, timeout_ms)

    def _clear_status_message(self) -> None:
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.clearMessage()

    def _on_status_message_changed(self, message: str) -> None:
        if message or self._closing or self._load_state.stopping:
            return
        persistent = self._chart_status_text(
            self._history_status_message or self._bar_correction_notice
        )
        if persistent:
            self._show_status_message(persistent)

    def _clear_chart_status_messages(self) -> None:
        chart_messages = {
            text
            for text in (
                self._chart_status_text(),
                (
                    self._chart_status_text(self._history_status_message)
                    if self._history_status_message is not None
                    else ""
                ),
                (
                    self._chart_status_text(self._bar_correction_notice)
                    if self._bar_correction_notice is not None
                    else ""
                ),
            )
            if text
        }
        self._extension_notice = None
        self._history_status_message = None
        self._bar_correction_notice = None
        status_bar = self.statusBar()
        if status_bar is not None and status_bar.currentMessage() in chart_messages:
            status_bar.clearMessage()

    def _start_theme(self) -> Theme:
        themes, notices = load_themes(USER_THEMES_DIR, project_dir=PROJECT_THEMES_DIR)
        saved = self._cache.get_theme()
        theme = themes.get(saved)
        if theme is None:
            notices.append(f'Theme "{saved}" was not found. Using Light.')
            theme = themes["Light"]
        for notice in notices:
            queue_notice(notice)
        app = QApplication.instance()
        assert isinstance(app, QApplication)
        apply_theme(app, theme)
        self._themes = themes
        self._theme_names = list(themes)
        return theme

    def _apply_theme(self, theme: Theme) -> None:
        app = QApplication.instance()
        assert isinstance(app, QApplication)
        apply_theme(app, theme)
        self._chart.set_colors(_chart_colors(theme))
        self._app_header.refresh_theme()
        self._watchlist.refresh_theme()
        self._data_source_status.refresh_theme()
        if self._window_title_bar is not None:
            self._window_title_bar.refresh_theme()
        self._symbol_details.refresh_theme()

    def _select_earnings_symbol(self, symbol: str) -> None:
        self._earnings.select(symbol, self._cache.get_chart_event_visibility())

    @pyqtSlot(str, bool, str)
    def _set_upcoming_earnings(self, label: str, highlight: bool, source: str) -> None:
        self._app_header.set_earnings_source(source)
        self._app_header.set_earnings_date(label, highlight=highlight)

    def _chart_event_markers_for(self, series: OHLCVSeries) -> list[MarkerRender]:
        if series.symbol != self._earnings.symbol:
            return []
        return chart_event_markers(series, self._earnings.history, self._earnings.visibility)

    @property
    def _current_series(self) -> OHLCVSeries | None:
        return self._load_state.displayed_series

    def _interactive_series(self) -> OHLCVSeries | None:
        """Displayed series chart input resolves against; None while a load replaces it."""
        return self._load_state.interactive_series

    def _on_chart_symbol_entry(self, first_character: str) -> bool:
        if self._closing or self._extensions.interacting:
            return False
        self._symbol_bar.begin_chart_entry(first_character)
        return True

    def _on_symbol_changed(self, symbol: str) -> None:
        self._state.symbol = symbol
        self._load()

    def _on_timeframe_changed(self, tf: Timeframe) -> None:
        target_date = self._load_state.carried_go_to_date
        if target_date is None:
            price_vb = self._chart.plot_manager.price_viewbox()
            target_date = None if price_vb.at_newest_bars() else self._view_center_date()
        self._state.timeframe = tf
        self._load(carried_date=target_date)
        if target_date is not None and self._load_state.awaiting_first_draw:
            self._start_go_to_date(target_date, carried=True)

    @property
    def _selected_route(self) -> DataRoute:
        return self._provider_session.selected_route

    @property
    def _credential_store(self) -> CredentialStore:
        return self._provider_session.credential_store

    @property
    def _provider_availability(self) -> dict[str, ProviderAvailability]:
        return self._provider_session.availability

    def _route_for_symbol(self, symbol: str) -> DataRoute:
        return self._provider_session.route_for_symbol(symbol)

    def _daily_reference_window(self, symbol: str, now: datetime) -> tuple[datetime, datetime]:
        aggregator = self._route_for_symbol(symbol).aggregator
        end = history_policy.history_end(Timeframe.DAILY, aggregator, now)
        return (
            history_policy.history_start(
                Timeframe.DAILY, aggregator, end, aggregator.trading_hours(symbol),
            ),
            end,
        )

    # ------------------------------------------------------------------
    # Symbol and timeframe loading
    # ------------------------------------------------------------------

    def _load(
        self,
        history_start: datetime | None = None,
        *,
        carried_date: date | None = None,
    ) -> None:
        """
        Kick off a background fetch for the current symbol and timeframe.
        Clears the chart immediately so the user sees a clean slate while
        loading, rather than stale data from the previous symbol.
        """
        if self._load_state.stopping or self._state.symbol is None:
            return
        requested_at = time.monotonic()
        self._live_refresh_failing = False

        self._extensions.end_interaction_sessions()
        route = self._route_for_symbol(self._state.symbol)
        hours = route.aggregator.trading_hours(self._state.symbol)
        allow_stock_timeframes = hours is None or hours.stock_session
        if not allow_stock_timeframes and self._state.timeframe in STOCK_ONLY_TIMEFRAMES:
            self._state.timeframe = _STOCK_TIMEFRAME_FALLBACK
            history_start = None
        earliest_display_start = (
            history_policy.carried_display_start(carried_date, self._state.timeframe, hours)
            if carried_date is not None
            else None
        )
        request = self._make_chart_load_request(
            self._state.symbol,
            self._state.timeframe,
            route.connection,
            requested_at,
            history_start,
            earliest_display_start,
        )
        self._load_state.requested(request)
        self._hide_carried_overlay()

        self._chart.clear_all()
        self._chart.legend.clear_all()
        self._clear_chart_status_messages()
        self._app_header.set_symbol(self._state.symbol)
        if self._quotes.clear_stale_details_quote():
            self._symbol_details.retain_quote()
        self._select_earnings_symbol(self._state.symbol)
        quote_refreshed = self._quotes.current_symbol != self._state.symbol
        if quote_refreshed:
            self._refresh_level1()

        self._symbol_bar.set_timeframe(self._state.timeframe)
        self._symbol_bar.set_stock_timeframes_enabled(allow_stock_timeframes)
        self._data_source_status.set_data_source(route.display_name, "pending")

        for task in self._chart_load_tasks.values():
            task.cancellation_event.set()
        self._record_load_step(request, "load requested")
        self._quote_refreshed_generation = (
            request.generation if quote_refreshed else None
        )
        self._drop_refresh_reload()
        self._extension_runtime.set_older_history_may_arrive(True)
        self._history_refresh_timer.stop()
        self._chart_load_timer.start()

    def _make_chart_load_request(
        self,
        symbol: str,
        timeframe: Timeframe,
        connection: ProviderConnection,
        requested_at: float = 0.0,
        history_start: datetime | None = None,
        earliest_display_start: datetime | None = None,
    ) -> ChartLoadRequest:
        return ChartLoadRequest(
            generation=self._load_state.next_generation(),
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
            requested_at=requested_at or time.monotonic(),
            lookback_bars=self._extensions.lookback_bars_for(symbol, timeframe),
            history_start=history_start,
            earliest_display_start=earliest_display_start,
        )

    def _dispatch_pending_chart_load(self) -> None:
        request = self._load_state.pending_request
        if (
            self._load_state.stopping
            or request is None
            or len(self._chart_load_tasks) >= _MAX_ACTIVE_CHART_LOADS
            or (request.cache_namespace, request.symbol) in self._symbol_refreshes
            or any(
                task.older
                and (task.request.cache_namespace, task.request.symbol)
                == (request.cache_namespace, request.symbol)
                for task in self._chart_load_tasks.values()
            )
        ):
            return
        dispatched = self._load_state.dispatched()
        if dispatched is None:
            return
        self._start_chart_load(dispatched)

    def _start_chart_load(self, request: ChartLoadRequest) -> None:
        if self._load_state.stopping:
            return
        route = self._route_for_symbol(request.symbol)
        if route.connection != request.connection:
            action = self._load_state.failed(
                request,
                symbol=self._state.symbol,
                timeframe=self._state.timeframe,
                connection=request.connection,
            )
            if action is not FailAction.IGNORE:
                self._end_refresh_reload(request, True)
                self._on_fetch_error(
                    "The data source changed before the chart load started."
                )
            return

        self._record_load_step(request, "dispatched")
        cancellation_event = threading.Event()
        worker = FetchWorker(
            db_path=self._db_path,
            aggregator=route.aggregator,
            request=request,
            cancellation_event=cancellation_event,
            load_timing=self._load_timing,
            registry=self._provider_registry,
            clock=lambda: datetime.now(tz=timezone.utc),
            cache_factory=lambda *args, **kwargs: Cache(*args, **kwargs),
        )
        worker.cached_ready.connect(self._on_chart_cached_ready)
        worker.recent_ready.connect(self._on_chart_recent_ready)
        worker.history_progress.connect(self._on_chart_history_progress)
        worker.finished.connect(self._on_chart_fetch_done)
        worker.error.connect(self._on_chart_fetch_error)
        self._launch_chart_task(request, worker, cancellation_event)

    def _launch_chart_task(
        self,
        request: ChartLoadRequest,
        worker: FetchWorker | OlderHistoryWorker | LiveRefreshWorker,
        cancellation_event: threading.Event,
        *,
        older: bool = False,
    ) -> None:
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        generation = request.generation
        thread.finished.connect(
            lambda gen=generation: self._on_chart_thread_finished(gen)
        )
        self._chart_load_tasks[generation] = ChartLoadTask(
            request, thread, worker, cancellation_event, older=older,
        )
        thread.start()

    def _on_chart_thread_finished(self, generation: int) -> None:
        task = self._chart_load_tasks.pop(generation, None)
        if task is None:
            return
        task.thread.deleteLater()
        self._rewind_drained_symbols()
        if not self._load_state.stopping and not self._chart_load_timer.isActive():
            self._dispatch_pending_chart_load()
        self._maybe_finalize_close()
        QTimer.singleShot(0, self._check_older_history)

    # ------------------------------------------------------------------
    # Symbol refresh (SymbolRefresher protocol for Data Quality tab)
    # ------------------------------------------------------------------

    def connect_symbol_rewound(self, slot: Callable[[str, str], None]) -> None:
        self.symbol_rewound.connect(slot)

    def symbol_refresh_status(
        self, cache_namespace: str, symbol: str,
    ) -> SymbolRefreshStatus | None:
        return self._symbol_refresh_statuses.get((cache_namespace, symbol))

    def connect_symbol_refresh_status(
        self, slot: Callable[[str, str], None],
    ) -> None:
        self.symbol_refresh_status_changed.connect(slot)

    def _set_symbol_refresh_status(
        self,
        cache_namespace: str,
        symbol: str,
        text: str,
        state: SymbolRefreshState = "done",
    ) -> None:
        self._symbol_refresh_statuses[(cache_namespace, symbol)] = (
            SymbolRefreshStatus(state, text)
        )
        self.symbol_refresh_status_changed.emit(cache_namespace, symbol)

    def _end_refresh_reload(self, request: ChartLoadRequest, failed: bool) -> None:
        """
        Report the end of a terminal request if it is the refresh reload.
        A failure never shows the error text, which can echo credentials.
        """
        reload = self._refresh_reload
        if reload is None or reload.request.generation != request.generation:
            return
        self._refresh_reload = None
        if failed:
            text = (
                f"{request.symbol} refresh stopped: the download failed. "
                "The missing data downloads on the next load."
            )
        else:
            text = (
                f"{request.symbol} refreshed at "
                f"{_clock_text(datetime.now(tz=timezone.utc))}. "
                "Other timeframes update when you view them."
            )
        self._set_symbol_refresh_status(
            request.cache_namespace,
            request.symbol,
            text,
            "failed" if failed else "done",
        )

    def _drop_refresh_reload(self) -> None:
        reload = self._refresh_reload
        if reload is None:
            return
        self._refresh_reload = None
        self._set_symbol_refresh_status(
            reload.request.cache_namespace,
            reload.request.symbol,
            _refreshed_off_screen_text(reload.request.symbol, reload.rewound_at),
        )

    def plan_symbol_refresh(
        self, cache_namespace: str, symbol: str,
    ) -> SymbolRefreshPlan | None:
        route = next(
            (
                candidate
                for candidate in (self._route_for_symbol(symbol), self._router.fallback_route)
                if candidate.cache_namespace == cache_namespace
            ),
            None,
        )
        if route is None:
            return None
        now = datetime.now(tz=timezone.utc)
        history_starts = history_policy.refresh_history_starts(route.aggregator, symbol, now)
        intraday_days = max(
            (now - start).days
            for timeframe, start in history_starts.items()
            if timeframe.is_intraday
        )
        hides_older_intraday = any(
            route.aggregator.earliest_history_start(timeframe, now) is not None
            for timeframe in history_starts
            if timeframe.is_intraday
        )

        def refresh() -> None:
            self._refresh_symbol(SymbolRefresh(cache_namespace, symbol, route.aggregator))

        return SymbolRefreshPlan(
            intraday_days,
            daily_bar_date(history_starts[Timeframe.DAILY], route.aggregator.trading_hours(symbol)),
            hides_older_intraday,
            refresh,
        )

    def _refresh_symbol(self, refresh: SymbolRefresh) -> None:
        key = (refresh.cache_namespace, refresh.symbol)
        self._symbol_refreshes[key] = refresh
        for task in self._chart_load_tasks.values():
            if (task.request.cache_namespace, task.request.symbol) == key:
                task.cancellation_event.set()
        self._rewind_drained_symbols()
        if key in self._symbol_refreshes:
            self._set_symbol_refresh_status(
                *key,
                "Waiting for the current chart load to finish…",
                state="running",
            )

    def _rewind_drained_symbols(self) -> None:
        loading = {
            (task.request.cache_namespace, task.request.symbol)
            for task in self._chart_load_tasks.values()
        }
        for key, refresh in tuple(self._symbol_refreshes.items()):
            if key in loading:
                continue
            del self._symbol_refreshes[key]
            now = datetime.now(tz=timezone.utc)
            history_starts = history_policy.refresh_history_starts(
                refresh.aggregator, refresh.symbol, now,
            )
            try:
                self._cache.rewind_symbol_history(
                    refresh.cache_namespace,
                    refresh.symbol,
                    history_policy.rewind_boundaries(history_starts),
                    (),
                    hours=refresh.aggregator.trading_hours(refresh.symbol),
                )
            except sqlite3.Error:
                self._set_symbol_refresh_status(
                    *key,
                    f"{refresh.symbol} refresh stopped: the cached data could "
                    "not be cleared. Try again.",
                    state="failed",
                )
                continue
            self.symbol_rewound.emit(refresh.cache_namespace, refresh.symbol)
            if (
                not self._load_state.stopping
                and self._state.symbol == refresh.symbol
                and self._route_for_symbol(refresh.symbol).cache_namespace
                == refresh.cache_namespace
            ):
                self._load(history_starts[self._state.timeframe])
                request = self._load_state.current_request
                assert request is not None
                self._refresh_reload = RefreshReload(request, now)
                self._set_symbol_refresh_status(
                    *key, f"Refreshing {refresh.symbol}…", state="running",
                )
            else:
                self._set_symbol_refresh_status(
                    *key, _refreshed_off_screen_text(refresh.symbol, now),
                )

    # ------------------------------------------------------------------
    # Chart fetch, interim backfill, older-history paging, live polling
    # ------------------------------------------------------------------

    def _carried_hold_inputs(self, series: OHLCVSeries) -> tuple[date | None, bool]:
        target = self._load_state.go_to_date_target
        if target is None or not target.carried or not series.bars:
            return None, False
        earliest = _numpy_day(self._series_session_dates(series)[0])
        return earliest, self._waiting_for_full_day(series, target.target_ms)

    def _update_held_overlay(
        self,
        series: OHLCVSeries,
        *,
        history_complete: bool,
        source_status: SourceStatus,
        entered: bool,
    ) -> None:
        route = self._route_for_symbol(series.symbol)
        self._data_source_status.set_data_source(route.display_name, source_status)
        if history_complete:
            self._clear_history_status_message()
        else:
            self._history_status_message = "Loading older history..."
            self._show_status_message(self._chart_status_text(self._history_status_message))
        target = self._load_state.go_to_date_target
        if target is not None:
            self._carried_overlay_text = _carried_load_text(
                series.symbol, series.timeframe, target.date,
            )
        if entered:
            self._carried_overlay_progress = None
            self._chart.activity_overlay.set_progress(None)
            self._carried_overlay_timer.start()

    def _release_held_draw(
        self,
        series: OHLCVSeries | None = None,
        *,
        history_complete: bool | None = None,
        source_status: SourceStatus | None = None,
    ) -> bool:
        if not self._load_state.release_draw_hold():
            return False
        self._hide_carried_overlay()
        target_series = self._current_series if series is None else series
        if target_series is None:
            return False
        complete = (
            self._load_state.displayed_history_complete
            if history_complete is None
            else history_complete
        )
        status: SourceStatus = (
            ("connected" if complete else "history")
            if source_status is None
            else source_status
        )
        self._draw_initial_series(
            target_series,
            history_complete=complete,
            source_status=status,
        )
        return True

    def _deliver_series(
        self,
        series: OHLCVSeries,
        *,
        mode: Literal["initial", "merge", "unchanged"],
        history_complete: bool,
        source_status: SourceStatus,
        live: bool = False,
        settle: bool = False,
        previous: OHLCVSeries | None = None,
    ) -> bool:
        was_held = self._load_state.draw_held
        held = False
        if mode == "initial" or was_held:
            earliest_session, waiting_for_full_day = self._carried_hold_inputs(series)
            held = self._load_state.hold_carried_draw(
                earliest_session=earliest_session,
                waiting_for_full_day=waiting_for_full_day,
            )
        if held:
            self._update_held_overlay(
                series,
                history_complete=history_complete,
                source_status=source_status,
                entered=not was_held,
            )
        elif was_held:
            self._release_held_draw(
                series,
                history_complete=history_complete,
                source_status=source_status,
            )
        elif mode == "initial":
            self._draw_initial_series(
                series,
                history_complete=history_complete,
                source_status=source_status,
            )
        elif mode == "merge":
            self._draw_merged_series(
                series,
                previous=previous,
                history_complete=history_complete,
                source_status=source_status,
                live=live,
            )
        else:
            route = self._route_for_symbol(series.symbol)
            self._data_source_status.set_data_source(route.display_name, source_status)
            self._update_bar_correction_notice(series)
            self._clear_history_status_message()
        if settle:
            route = self._route_for_symbol(series.symbol)
            self._resolve_basis_changes(route, series.symbol)
        if not held:
            self._resolve_pending_go_to_date()
        if settle:
            QTimer.singleShot(0, self._check_older_history)
        return not held

    def _show_carried_overlay(self) -> None:
        if not self._load_state.draw_held or self._closing or self._load_state.stopping:
            return
        self._chart.activity_overlay.set_progress(self._carried_overlay_progress)
        self._chart.activity_overlay.show_activity(self._carried_overlay_text)

    def _hide_carried_overlay(self) -> None:
        self._carried_overlay_timer.stop()
        self._carried_overlay_text = ""
        self._carried_overlay_progress = None
        self._chart.activity_overlay.hide_activity()

    def _update_carried_overlay_progress(self, earliest_ms: int) -> None:
        if not self._load_state.draw_held:
            return
        target = self._load_state.go_to_date_target
        series = self._current_series
        if target is None or not target.carried or series is None or not series.bars:
            return
        newest_ms = datetime_to_ms(series.bars[-1].timestamp)
        fraction = _carried_progress_fraction(newest_ms, target.target_ms, earliest_ms)
        if fraction is None:
            return
        if self._carried_overlay_progress is not None:
            fraction = max(self._carried_overlay_progress, fraction)
        self._carried_overlay_progress = fraction
        self._chart.activity_overlay.set_progress(fraction)

    def _on_older_history_progress(
        self, request: ChartLoadRequest, earliest_ms: int,
    ) -> None:
        if not self._load_state.older_result_applies(
            request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        self._update_carried_overlay_progress(earliest_ms)

    def _on_chart_cached_ready(
        self, request: ChartLoadRequest, series: OHLCVSeries,
    ) -> None:
        if not self._load_state.cached_shown(
            request,
            series,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        self._record_load_step(request, "cached delivered")
        if self._deliver_series(
            series,
            mode="initial",
            history_complete=True,
            source_status="pending",
            settle=False,
        ):
            self._record_render_steps(request)

    def _on_chart_recent_ready(
        self, request: ChartLoadRequest, series: OHLCVSeries,
    ) -> None:
        connection = self._route_for_symbol(request.symbol).connection
        if not self._load_state.is_current_request(
            request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=connection,
        ):
            return
        if self._load_state.phase is ChartLoadPhase.CACHED:
            self._extensions.end_interaction_sessions()
        if not self._load_state.recent_shown(
            request,
            series,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=connection,
        ):
            return
        self._record_load_step(request, "recent delivered")
        self._on_fetch_done(series, history_complete=False)
        self._record_render_steps(request)

    def _price_view_exposes_left_gap(self) -> bool:
        """
        True when the user has panned or zoomed near/past the oldest loaded bar
        (x = 0), so arriving backfill chunks should merge right away.
        """
        price_vb = self._chart.plot_manager.price_viewbox()
        rect = price_vb.viewRect()
        if float(rect.width()) <= 0:
            return False
        left = float(rect.left())
        if left < -1.0:
            return True
        return price_vb.init_x0 > 20.0 and left < 20.0

    def _on_chart_history_progress(
        self, request: ChartLoadRequest, earliest_ms: int,
    ) -> None:
        if not self._load_state.history_progress(
            request,
            earliest_ms,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        self._update_carried_overlay_progress(earliest_ms)
        ext_ms = self._extension_runtime.pending_history_start_ms
        target = self._load_state.go_to_date_target
        goto_ms = None if target is None else target.target_ms
        if self._load_state.draw_held:
            if goto_ms is not None and earliest_ms <= goto_ms:
                self._schedule_history_refresh()
            return
        if (
            (ext_ms is not None and earliest_ms <= ext_ms)
            or (goto_ms is not None and earliest_ms <= goto_ms)
            or self._price_view_exposes_left_gap()
        ):
            self._schedule_history_refresh()

    def _schedule_history_refresh(self) -> None:
        if self._history_refresh_timer.isActive():
            return
        elapsed_ms = (time.monotonic() - self._last_history_refresh) * 1000
        self._history_refresh_timer.start(
            max(0, int(_HISTORY_REFRESH_INTERVAL_MS - elapsed_ms))
        )

    def _refresh_partial_history(self) -> None:
        current = self._load_state.current_request
        connection = (
            None
            if current is None
            else self._route_for_symbol(current.symbol).connection
        )
        target = self._load_state.partial_refresh_target(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=connection,
        )
        if target is None:
            return
        request, start_ms, displayed = target
        if self._extensions.interacting:
            self._load_state.defer_history_refresh()
            return
        bars = self._cache.get_bars(
            request.cache_namespace,
            request.symbol,
            request.timeframe,
            start_ms,
            datetime_to_ms(displayed.bars[-1].timestamp),
        )
        if len(bars) <= len(displayed.bars):
            return
        self._last_history_refresh = time.monotonic()
        self._apply_history_merge(
            self._route_for_symbol(request.symbol).aggregator.series(
                request.symbol, request.timeframe, bars,
            ),
            history_complete=False,
        )
        self._record_load_step(request, "interim history merged")

    def _on_chart_fetch_done(
        self, request: ChartLoadRequest, series: OHLCVSeries,
    ) -> None:
        connection = self._route_for_symbol(request.symbol).connection
        interacting = self._extensions.interacting
        displayed = self._load_state.displayed_series
        references_changed = (
            self._load_state.phase is ChartLoadPhase.CACHED
            and not interacting
            and bool(series.bars)
            and displayed is not None
            and series.bars == displayed.bars
            and self._extension_runtime.daily_references_changed(series)
        )
        action = self._load_state.finished(
            request,
            series,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=connection,
            interacting=interacting,
            references_changed=references_changed,
        )
        if action is FinishAction.IGNORE:
            return
        self._record_load_step(request, "history delivered")
        self._end_refresh_reload(request, False)
        if action is FinishAction.DRAW:
            self._on_fetch_done(series)
            self._record_render_steps(request)
            return
        if action is FinishAction.REDRAW:
            self._extensions.end_interaction_sessions()
            self._on_fetch_done(series)
            self._record_render_steps(request)
            return
        if action is FinishAction.EMPTY:
            self._extensions.end_interaction_sessions()
            self._chart.clear_all()
            self._chart.legend.clear_all()
            self._clear_chart_status_messages()
            self._on_fetch_done(series)
            self._record_render_steps(request)
            return
        if action is FinishAction.UNCHANGED:
            self._settle_unchanged_cached(series)
            return
        if action is FinishAction.MERGE:
            self._apply_history_merge(series, live=True)
            self._record_load_step(request, "merge done")
            return
        self._flush_held_history_merge()

    def _settle_unchanged_cached(self, series: OHLCVSeries) -> None:
        self._load_state.settle_cached_unchanged()
        self._deliver_series(
            series,
            mode="unchanged",
            history_complete=True,
            source_status="connected",
            settle=True,
        )

    def _on_chart_fetch_error(
        self, request: ChartLoadRequest, message: str,
    ) -> None:
        action = self._load_state.failed(
            request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        )
        if action is FailAction.IGNORE:
            return
        self._record_load_step(request, "error delivered")
        self._end_refresh_reload(request, True)
        if action is FailAction.LOAD_ERROR:
            self._hide_carried_overlay()
            self._on_fetch_error(message)
            return
        if not self._release_held_draw(source_status="error"):
            route = self._route_for_symbol(request.symbol)
            self._data_source_status.set_data_source(route.display_name, "error")
        if action is FailAction.CACHED_ERROR:
            self._history_status_message = (
                f"{request.symbol} {request.timeframe.value}: showing cached bars. "
                f"The refresh failed: {message}"
            )
            self._show_status_message(self._chart_status_text(self._history_status_message))
            self._resolve_pending_go_to_date()
            return
        self._history_status_message = (
            f"Older history could not be loaded: {message} "
            "It will be retried on the next load."
        )
        self._show_status_message(self._chart_status_text(self._history_status_message))
        self._fail_pending_go_to_date()

    def _flush_held_history_merge(self) -> None:
        if self._extensions.interacting:
            return
        if self._load_state.take_held_extension_reload():
            self._reload_extensions(draw_bars=False)
        if self._load_state.take_deferred_history_refresh():
            self._schedule_history_refresh()
        held_older = self._load_state.pop_held_older_merge()
        if held_older is not None and self._load_state.older_result_applies(
            held_older.request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(held_older.request.symbol).connection,
        ):
            if held_older.live:
                self._apply_history_merge(held_older.series, live=True)
            else:
                self._apply_history_merge(held_older.series)
        held = self._load_state.held_history_merge
        if held is None:
            return
        was_cached = self._load_state.phase is ChartLoadPhase.CACHED
        flushed = self._load_state.pop_held_history_merge(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(held.request.symbol).connection,
        )
        if flushed is None:
            return
        displayed = self._current_series
        if (
            was_cached
            and displayed is not None
            and flushed.series.bars == displayed.bars
            and not self._extension_runtime.daily_references_changed(flushed.series)
        ):
            self._settle_unchanged_cached(flushed.series)
            return
        if flushed.live:
            self._apply_history_merge(flushed.series, live=True)
        else:
            self._apply_history_merge(flushed.series)
        self._record_load_step(flushed.request, "merge done")

    def _record_load_step(self, request: ChartLoadRequest, step: str) -> None:
        self._load_timing.record(
            request.generation,
            request.symbol,
            request.timeframe.value,
            step,
            request.requested_at,
        )

    def _record_render_steps(self, request: ChartLoadRequest) -> None:
        if not self._load_timing.enabled:
            return
        self._record_load_step(request, "render done")
        QTimer.singleShot(
            0,
            lambda: self._record_load_step(request, "event loop resumed"),
        )

    def _draw_merged_series(
        self,
        series: OHLCVSeries,
        *,
        previous: OHLCVSeries | None,
        history_complete: bool,
        source_status: SourceStatus,
        live: bool,
    ) -> None:
        pm = self._chart.plot_manager
        price_vb: Any = pm.price_viewbox()
        x_shift = 0.0
        if previous is not None and previous.bars:
            prepended = bisect.bisect_left(
                series.bars,
                previous.bars[0].timestamp,
                key=lambda bar: bar.timestamp,
            )
            x_shift = float(prepended)
            view = price_vb.viewRect()
            if live and view.left() <= len(previous.bars) - 1 <= view.right():
                x_shift += max(0, len(series.bars) - prepended - len(previous.bars))
        with pm.preserving_viewport(x_shift=x_shift):
            pm.draw_candles(series)
            pm.draw_volume(series)
            render_passes = self._extensions.draw_all(series, history_complete)
        self._update_extension_notice(render_passes)
        pm.refresh(preserve_view=True)
        if live:
            price_vb.refresh_all_y_zoom()
        self._update_bar_correction_notice(series)
        if history_complete:
            route = self._route_for_symbol(series.symbol)
            self._data_source_status.set_data_source(route.display_name, source_status)
            self._clear_history_status_message()

    def _apply_history_merge(
        self,
        series: OHLCVSeries,
        history_complete: bool = True,
        live: bool = False,
    ) -> None:
        if history_complete:
            self._history_refresh_timer.stop()
        previous = self._current_series
        self._load_state.history_merged(series, history_complete=history_complete)
        self._deliver_series(
            series,
            mode="merge",
            history_complete=history_complete,
            source_status="connected" if history_complete else "history",
            live=live,
            settle=history_complete,
            previous=previous,
        )

    def _clear_history_status_message(self) -> None:
        previous = self._history_status_message
        self._history_status_message = None
        status_bar = self.statusBar()
        if (
            status_bar is not None
            and previous is not None
            and status_bar.currentMessage() == self._chart_status_text(previous)
        ):
            status_bar.showMessage(self._chart_status_text(self._bar_correction_notice))

    def _draw_initial_series(
        self,
        series: OHLCVSeries,
        *,
        history_complete: bool,
        source_status: SourceStatus,
    ) -> DataRoute:
        self._extensions.switch_symbol_state(series.symbol)
        route = self._route_for_symbol(series.symbol)
        self._data_source_status.set_data_source(route.display_name, source_status)
        self._extension_runtime.set_cache_namespace(route.cache_namespace)
        self._extension_store.load_for_symbol(series.symbol)
        self._render(series, history_complete)
        self._update_bar_correction_notice(series)
        if history_complete:
            self._clear_history_status_message()
        else:
            self._history_status_message = "Loading older history..."
            self._show_status_message(self._chart_status_text(self._history_status_message))
        self._symbol_bar.set_symbol(series.symbol, preserve_edit=True)
        self._watchlist.set_active_symbol(series.symbol)
        request = self._load_state.current_request
        if (
            request is None
            or self._quote_refreshed_generation != request.generation
        ):
            if request is not None:
                self._quote_refreshed_generation = request.generation
            self._refresh_level1()
        return route

    def _on_fetch_done(
        self, series: OHLCVSeries, history_complete: bool = True,
    ) -> None:
        self._load_state.display_fetched(series, history_complete=history_complete)
        self._deliver_series(
            series,
            mode="initial",
            history_complete=history_complete,
            source_status="connected" if history_complete else "history",
            settle=history_complete,
        )

    def _earlier_pending_history_ms(self) -> int | None:
        ext_ms = self._extension_runtime.pending_history_start_ms
        target = self._load_state.go_to_date_target
        goto_ms = None if target is None else target.target_ms
        if ext_ms is None:
            return goto_ms
        if goto_ms is None:
            return ext_ms
        return min(ext_ms, goto_ms)

    def _series_session_dates(self, series: OHLCVSeries) -> np.ndarray:
        timestamps_ms = series_arrays(series).timestamps_ms
        if not series.timeframe.is_intraday:
            return daily_bar_date(timestamps_ms, series.hours)
        daily_bars: list[Bar] = []
        if (
            series.hours is not None
            and not series.hours.regular_session_only
            and series.bars
        ):
            route = self._route_for_symbol(series.symbol)
            start = series.bars[0].timestamp - timedelta(days=7)
            end = daily_read_end(series.hours, series.bars[-1].timestamp) + timedelta(days=7)
            daily_bars = self._cache.get_bars(
                route.cache_namespace,
                series.symbol,
                Timeframe.DAILY,
                datetime_to_ms(start),
                datetime_to_ms(end),
            )
        return intraday_session_dates(timestamps_ms, series.hours, daily_bars)

    def _view_center_date(self) -> date | None:
        series = self._interactive_series()
        if series is None or not series.bars:
            return None
        rect = self._chart.plot_manager.price_viewbox().targetRect()
        center_x = (float(rect.left()) + float(rect.right())) / 2.0
        index = max(0, min(len(series.bars) - 1, round(center_x)))
        dates = self._series_session_dates(series)
        return _numpy_day(dates[index])

    def _default_go_to_date(self) -> date:
        center = self._view_center_date()
        return datetime.now().date() if center is None else center

    def _on_go_to_date_requested(self) -> None:
        if self._closing or self._load_state.stopping:
            return
        chosen = ask_go_to_date(self, self._default_go_to_date())
        if chosen is None or self._closing or self._load_state.stopping:
            return
        self._start_go_to_date(chosen)

    def _waiting_for_full_day(self, series: OHLCVSeries, target_ms: int | None) -> bool:
        return (
            not self._load_state.displayed_history_complete
            and not self._load_state.older_history_is_stopped()
            and series.timeframe.is_intraday
            and target_ms is not None
            and datetime_to_ms(series.bars[0].timestamp) > target_ms
        )

    def _start_go_to_date(self, target: date, *, carried: bool = False) -> None:
        self._load_state.clear_go_to_date()
        if not carried:
            self._release_held_draw()
        series = self._interactive_series()
        if series is None:
            if self._load_state.awaiting_first_draw and self._state.symbol is not None:
                hours = self._route_for_symbol(
                    self._state.symbol
                ).aggregator.trading_hours(self._state.symbol)
                self._load_state.go_to_date_requested(
                    target, _go_to_date_start_ms(target, hours), carried=carried,
                )
            return
        if not series.bars:
            return
        target_ms = _go_to_date_start_ms(target, series.hours)
        if (
            not self._waiting_for_full_day(series, target_ms)
            and self._try_center_on_date(
                series,
                target,
                allow_after_end=self._load_state.phase is not ChartLoadPhase.CACHED,
                carried=carried,
            )
        ):
            return
        if (
            self._load_state.older_history_is_stopped()
            or self._load_state.phase is ChartLoadPhase.STALE
        ):
            self._go_to_oldest_bar(
                series, show_earliest=self._load_state.older_history_is_exhausted(),
            )
            return
        self._load_state.go_to_date_requested(target, target_ms, carried=carried)
        if self._load_state.displayed_history_complete:
            self._check_older_history()
        elif (
            self._load_state.history_progress_ms is not None
            and self._load_state.history_progress_ms <= target_ms
        ):
            self._schedule_history_refresh()

    def _try_center_on_date(
        self,
        series: OHLCVSeries,
        target: date,
        *,
        allow_after_end: bool = True,
        carried: bool = False,
    ) -> bool:
        if not series.bars:
            return False
        dates = self._series_session_dates(series)
        target_day = np.datetime64(target, "D")
        if target_day < dates[0]:
            return False
        price_vb = self._chart.plot_manager.price_viewbox()
        last_covered = (
            dates[-1] + np.timedelta64(6, "D")
            if series.timeframe == Timeframe.WEEKLY
            else dates[-1]
        )
        if target_day > last_covered:
            if not allow_after_end:
                return False
            price_vb.jump_to_last_bar()
            return True
        last = int(np.searchsorted(dates, target_day, side="right")) - 1
        matched_day = dates[last]
        first = int(np.searchsorted(dates, matched_day, side="left"))
        min_width = _five_session_width(dates, first, last) if carried else None
        price_vb.center_on_bars(first, last, min_width=min_width)
        return True

    def _go_to_oldest_bar(self, series: OHLCVSeries, *, show_earliest: bool) -> None:
        self._load_state.clear_go_to_date()
        if not series.bars:
            return
        self._chart.plot_manager.price_viewbox().jump_to_first_bar()
        if show_earliest:
            earliest = _numpy_day(self._series_session_dates(series)[0])
            self._show_status_message(
                f"Earliest available: {earliest.isoformat()}",
                _OLDER_HISTORY_ERROR_MS,
            )

    def _fail_pending_go_to_date(self) -> None:
        if self._load_state.go_to_date_target is None:
            return
        series = self._current_series
        if series is not None:
            self._go_to_oldest_bar(series, show_earliest=False)
        else:
            self._load_state.clear_go_to_date()

    def _resolve_pending_go_to_date(self) -> None:
        target = self._load_state.go_to_date_target
        series = self._current_series
        if target is None or series is None:
            return
        if not series.bars:
            self._load_state.clear_go_to_date()
            return
        if self._waiting_for_full_day(series, target.target_ms):
            return
        if self._try_center_on_date(
            series,
            target.date,
            allow_after_end=self._load_state.phase is not ChartLoadPhase.CACHED,
            carried=target.carried,
        ):
            self._load_state.clear_go_to_date()
            return
        if (
            self._load_state.older_history_is_stopped()
            or self._load_state.phase is ChartLoadPhase.STALE
        ):
            self._go_to_oldest_bar(
                series, show_earliest=self._load_state.older_history_is_exhausted(),
            )

    def _check_older_history(self) -> None:
        bars_wanted = self._chart.older_history_bars_wanted()
        pending_ms = self._earlier_pending_history_ms()
        series = self._current_series
        if (
            pending_ms is not None
            and series is not None
            and series.bars
            and self._load_state.displayed_history_complete
        ):
            want_ms = pending_ms
            target = self._load_state.go_to_date_target
            request = self._load_state.current_request
            if (
                target is not None
                and target.carried
                and request is not None
                and request.earliest_display_start is not None
            ):
                want_ms = min(want_ms, datetime_to_ms(request.earliest_display_start))
            bars_per_day = max(1, bars_for_n_days(1, series.timeframe))
            gap = series.bars[0].timestamp - ms_to_datetime(want_ms)
            if gap > timedelta(0):
                bars_wanted = max(
                    bars_wanted,
                    math.ceil(gap.days * 5 / 7 * bars_per_day) + bars_per_day,
                )
            elif target is not None:
                bars_wanted = max(bars_wanted, bars_per_day)
        if bars_wanted > 0:
            self._on_older_history_wanted(bars_wanted)

    def _has_task_for_symbol(self, request: ChartLoadRequest) -> bool:
        key = (request.cache_namespace, request.symbol)
        return any(
            (task.request.cache_namespace, task.request.symbol) == key
            for task in self._chart_load_tasks.values()
        )

    def _on_older_history_wanted(self, bars_wanted: int) -> None:
        if (
            self._load_state.can_refresh_partial_history()
            and self._price_view_exposes_left_gap()
        ):
            self._schedule_history_refresh()
            return
        current = self._load_state.current_request
        if current is None:
            return
        key = (current.cache_namespace, current.symbol)
        settled = self._load_state.settled_for_older_history(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(current.symbol).connection,
            task_running_for_symbol=self._has_task_for_symbol(current),
            symbol_refresh_pending=key in self._symbol_refreshes,
        )
        if settled is None:
            return
        request, series = settled
        route = self._route_for_symbol(request.symbol)
        cancellation_event = threading.Event()
        worker = OlderHistoryWorker(
            self._db_path,
            route.aggregator,
            request,
            series.bars[0].timestamp,
            series.bars[-1].timestamp,
            bars_wanted,
            cancellation_event,
            registry=self._provider_registry,
            clock=lambda: datetime.now(tz=timezone.utc),
            cache_factory=lambda *args, **kwargs: Cache(*args, **kwargs),
        )
        worker.history_progress.connect(self._on_older_history_progress)
        worker.finished.connect(self._on_older_history_done)
        worker.error.connect(self._on_older_history_error)
        self._history_status_message = "Loading older history..."
        self._show_status_message(self._chart_status_text(self._history_status_message))
        self._launch_chart_task(request, worker, cancellation_event, older=True)

    def _settled_chart(self) -> tuple[ChartLoadRequest, OHLCVSeries] | None:
        request = self._load_state.current_request
        if request is None:
            return None
        key = (request.cache_namespace, request.symbol)
        return self._load_state.settled_for_live_refresh(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
            task_running_for_symbol=self._has_task_for_symbol(request),
            symbol_refresh_pending=key in self._symbol_refreshes,
        )

    def _refresh_live_bars(self) -> None:
        settled = self._settled_chart()
        if settled is None or self._extensions.interacting:
            return
        request, series = settled
        route = self._route_for_symbol(request.symbol)
        endpoint = route.aggregator.latest_history_end(
            request.timeframe,
            datetime.now(tz=timezone.utc),
        )
        if not history_policy.live_refresh_due(series.hours, endpoint):
            return
        cancellation_event = threading.Event()
        worker = LiveRefreshWorker(
            self._db_path,
            route.aggregator,
            request,
            series,
            cancellation_event,
            log_errors=not self._live_refresh_failing,
            registry=self._provider_registry,
            clock=lambda: datetime.now(tz=timezone.utc),
            cache_factory=lambda *args, **kwargs: Cache(*args, **kwargs),
        )
        worker.finished.connect(self._on_live_refresh_done)
        worker.error.connect(self._on_live_refresh_error)
        self._launch_chart_task(request, worker, cancellation_event)

    def _on_live_refresh_done(
        self,
        request: ChartLoadRequest,
        displayed: OHLCVSeries,
        series: OHLCVSeries | None,
    ) -> None:
        if not self._load_state.live_result_applies(
            request,
            displayed,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        route = self._route_for_symbol(request.symbol)
        if self._extensions.interacting:
            if self._load_state.phase is not ChartLoadPhase.STALE:
                self._live_refresh_failing = False
                self._data_source_status.set_data_source(route.display_name, "connected")
            return
        self._live_refresh_failing = False
        if (
            series is None
            or not series.bars
            or series.bars[0].timestamp != displayed.bars[0].timestamp
        ):
            self._load()
            return
        if (
            series.bars == displayed.bars
            and not self._extension_runtime.daily_references_changed(series)
        ):
            recovered = self._load_state.recover_from_stale(
                request,
                displayed,
                symbol=self._state.symbol,
                timeframe=self._state.timeframe,
                connection=route.connection,
            )
            self._data_source_status.set_data_source(route.display_name, "connected")
            if recovered:
                self._clear_history_status_message()
                self._resolve_basis_changes(route, series.symbol)
                QTimer.singleShot(0, self._check_older_history)
            return
        self._apply_history_merge(series, live=True)

    def _on_live_refresh_error(
        self, request: ChartLoadRequest, displayed: OHLCVSeries,
    ) -> None:
        if not self._load_state.live_result_applies(
            request,
            displayed,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        self._live_refresh_failing = True
        route = self._route_for_symbol(request.symbol)
        self._data_source_status.set_data_source(route.display_name, "error")

    def _on_older_history_done(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries | None,
        outcome: str,
    ) -> None:
        exhausted = outcome == bar_sync.OLDER_EXHAUSTED
        action = self._load_state.older_done(
            request,
            series,
            reset=outcome == bar_sync.OLDER_RESET,
            exhausted=exhausted,
            interacting=self._extensions.interacting,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        )
        if action is OlderDoneAction.IGNORE:
            return
        self._clear_history_status_message()
        if action is OlderDoneAction.RESET:
            pending_go_to = self._load_state.go_to_date_target
            self._load(
                carried_date=(
                    pending_go_to.date
                    if pending_go_to is not None and pending_go_to.carried
                    else None
                )
            )
            if pending_go_to is not None:
                self._start_go_to_date(
                    pending_go_to.date, carried=pending_go_to.carried,
                )
            return
        if exhausted:
            self._extension_runtime.set_older_history_may_arrive(False)
            if action is OlderDoneAction.NO_SERIES:
                if not self._release_held_draw(source_status="connected"):
                    if self._extensions.interacting:
                        # A reload now would wipe the drawing or drag preview;
                        # it runs when the interaction ends.
                        self._load_state.hold_extension_reload()
                    else:
                        self._reload_extensions(draw_bars=False)
        if action is OlderDoneAction.NO_SERIES:
            self._resolve_pending_go_to_date()
            return
        if action is OlderDoneAction.HELD:
            return
        assert series is not None
        self._apply_history_merge(series)

    def _on_older_history_error(
        self, request: ChartLoadRequest, message: str,
    ) -> None:
        if not self._load_state.older_failed(
            request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        ):
            return
        self._clear_history_status_message()
        self._release_held_draw(source_status="connected")
        self._fail_pending_go_to_date()
        self._show_status_message(message, _OLDER_HISTORY_ERROR_MS)

    def _resolve_basis_changes(self, route: DataRoute, symbol: str) -> None:
        if (
            self._basis_resolver.resolve(
                route,
                symbol,
                self,
                ask_choice=ask_basis_change_choice,
                show_warning_fn=show_warning,
            )
            and self._state.symbol == symbol
        ):
            self._load()

    def _on_fetch_error(self, message: str) -> None:
        if self._state.symbol is not None:
            route = self._route_for_symbol(self._state.symbol)
            self._data_source_status.set_data_source(route.display_name, "error")
        show_warning(self, "Load Error", message)

    # ------------------------------------------------------------------
    # Rendering & status notices
    # ------------------------------------------------------------------

    def _render(self, series: OHLCVSeries, history_complete: bool = True) -> None:
        if not series.bars:
            show_warning(
                self,
                "No Data",
                f"No bars returned for {series.symbol} "
                f"({series.timeframe.value}).\n\n"
                "The provider may not have data for this symbol or timeframe.",
            )
            return
        pm = self._chart.plot_manager
        pm.draw_candles(series)
        pm.draw_volume(series)
        render_passes = self._extensions.draw_all(series, history_complete)
        self._update_extension_notice(render_passes)
        pm.refresh()

    def _reload_extensions(
        self, *, draw_bars: bool = True, preserve_view: bool = True,
    ) -> None:
        if self._state.symbol is None or self._load_state.draw_held:
            return
        if not draw_bars and self._current_series is None:
            return
        if not draw_bars and self._current_series is not None:
            series = self._current_series
        else:
            now = datetime.now(tz=timezone.utc)
            route = self._route_for_symbol(self._state.symbol)
            hours = route.aggregator.trading_hours(self._state.symbol)
            history_end = history_policy.history_end(
                self._state.timeframe, route.aggregator, now,
            )
            history_start = history_policy.display_history_start(
                self._cache,
                route.cache_namespace,
                self._state.symbol,
                self._state.timeframe,
                history_policy.history_start(
                    self._state.timeframe, route.aggregator, history_end, hours,
                ),
                history_end,
                hours,
            )
            if (
                self._current_series is not None
                and self._current_series.bars
                and self._current_series.symbol == self._state.symbol
                and self._current_series.timeframe == self._state.timeframe
            ):
                history_start = self._current_series.bars[0].timestamp
            bars = self._cache.get_bars(
                route.cache_namespace,
                self._state.symbol,
                self._state.timeframe,
                datetime_to_ms(history_start),
                datetime_to_ms(
                    daily_read_end(hours, history_end)
                    if not self._state.timeframe.is_intraday
                    else history_end
                ),
            )
            if (
                not bars
                and self._current_series is not None
                and self._current_series.symbol == self._state.symbol
                and self._current_series.timeframe == self._state.timeframe
            ):
                series = self._current_series
                draw_bars = False
            else:
                series = route.aggregator.series(
                    symbol=self._state.symbol,
                    timeframe=self._state.timeframe,
                    bars=bars,
                )
                self._load_state.replace_displayed_series(series)

        pm = self._chart.plot_manager
        if draw_bars:
            if preserve_view:
                with pm.preserving_viewport():
                    pm.draw_candles(series)
                    pm.draw_volume(series)
            else:
                pm.draw_candles(series)
                pm.draw_volume(series)

        history_complete = self._load_state.displayed_history_complete
        if preserve_view:
            with pm.preserving_viewport():
                render_passes = self._extensions.draw_all(
                    series, history_complete,
                )
        else:
            render_passes = self._extensions.draw_all(
                series, history_complete,
            )
        self._update_extension_notice(render_passes)
        pm.refresh(preserve_view=preserve_view)
        if draw_bars:
            self._update_bar_correction_notice(series)
        if self._earlier_pending_history_ms() is not None:
            QTimer.singleShot(0, self._check_older_history)

    def _update_bar_correction_notice(self, series: OHLCVSeries) -> None:
        status_bar = self.statusBar()
        if status_bar is None:
            return
        conflict_count = 0
        if series.bars:
            route = self._route_for_symbol(series.symbol)
            conflict_count = self._cache.count_bar_correction_conflicts(
                route.cache_namespace,
                series.symbol,
                series.timeframe,
                datetime_to_ms(series.bars[0].timestamp),
                datetime_to_ms(series.bars[-1].timestamp),
            )
        if conflict_count == 0:
            previous = self._bar_correction_notice
            self._bar_correction_notice = None
            if (
                previous is not None
                and status_bar.currentMessage()
                == self._chart_status_text(previous)
            ):
                status_bar.showMessage(self._chart_status_text(self._history_status_message))
            return
        noun = "bar correction" if conflict_count == 1 else "bar corrections"
        verb = "needs" if conflict_count == 1 else "need"
        self._bar_correction_notice = (
            f"{conflict_count} {noun} {verb} review in Settings > Data Quality."
        )
        status_bar.showMessage(self._chart_status_text(self._bar_correction_notice))

    def _chart_status_text(self, message: str | None = None) -> str:
        return " ".join(text for text in (self._extension_notice, message) if text)

    def _update_extension_notice(
        self, render_passes: list[ChartExtensionRenderPass],
    ) -> None:
        status_bar = self.statusBar()
        if status_bar is None:
            return
        notices = [
            render_pass.render.notice
            for render_pass in render_passes
            if render_pass.render.notice and not is_disabled(render_pass.state.name)
        ]
        current = status_bar.currentMessage()
        other = next(
            (
                message
                for message in (self._history_status_message, self._bar_correction_notice)
                if message and current == self._chart_status_text(message)
            ),
            None,
        )
        had_notice = self._extension_notice is not None and (
            other is not None or current == self._extension_notice
        )
        self._extension_notice = " ".join(notices) or None
        if self._extension_notice is not None or had_notice:
            status_bar.showMessage(self._chart_status_text(other))

    # ------------------------------------------------------------------
    # Settings & provider switching
    # ------------------------------------------------------------------

    def _on_application_settings(self) -> None:
        if self._closing or self._load_state.stopping:
            return
        if self._provider_session.busy:
            show_information(
                self,
                "Connection Test In Progress",
                "Wait for the current provider connection test to finish.",
            )
            return
        current_route = (
            None
            if self._state.symbol is None
            else self._route_for_symbol(self._state.symbol)
        )
        previous_theme = self._cache.get_theme()
        dialog = ApplicationSettingsDialog(
            self._cache,
            self._credential_store,
            self._provider_availability,
            self,
            active_connection_id=self._selected_route.connection.connection_id,
            current_cache_namespace=(
                None if current_route is None else current_route.cache_namespace
            ),
            current_symbol=self._state.symbol,
            current_timeframe=self._state.timeframe,
            comparison_service=self._provider_session.make_comparison_service(),
            symbol_refresh=self,
            theme_names=self._theme_names,
        )
        result = dialog.exec()
        self._connections_needing_activation.update(dialog.configured_connections())
        if dialog.bars_changed():
            self._reload_extensions()
        if result == QDialog.DialogCode.Accepted:
            saved_theme = self._cache.get_theme()
            if saved_theme != previous_theme and saved_theme in self._themes:
                self._apply_theme(self._themes[saved_theme])
            self._chart.plot_manager.set_last_price_visible(
                self._cache.get_show_last_price_line()
            )
            self._chart.plot_manager.set_chart_time(
                self._cache.get_chart_time()
            )
            if self._state.symbol is not None:
                self._select_earnings_symbol(self._state.symbol)
                self._extensions.refresh_chart_event_markers()
            connection_id = dialog.selected_connection_id()
            active_id = self._selected_route.connection.connection_id
            stored_id = self._cache.get_active_provider_connection_id()
            if (
                connection_id != active_id
                or connection_id in self._connections_needing_activation
                or dialog.source_was_selected()
                or (
                    stored_id != connection_id
                    and self._cache.get_provider_connection(stored_id) is not None
                )
            ):
                self._request_provider_activation(connection_id)

    def _request_provider_activation(self, connection_id: str) -> None:
        if self._closing or self._load_state.stopping:
            return
        self._provider_session.request_activation(connection_id)

    def _on_provider_activation_failed(self, _display_name: str, message: str) -> None:
        if self._closing or self._load_state.stopping:
            return
        show_warning(self, "Connection Failed", message)

    def _commit_provider_route(self, route: DataRoute) -> None:
        if self._closing or self._load_state.stopping:
            return
        symbol = self._state.symbol
        previous_quote = (
            self._router.route(Capability.LEVEL1, symbol) if symbol is not None else None
        )
        previous_name = (
            self._router.route(Capability.COMPANY_NAME, symbol) if symbol is not None else None
        )
        self._router.selected_route = route
        self._connections_needing_activation.discard(route.connection.connection_id)
        if (
            self._quotes.note_route_committed(symbol, previous_quote, previous_name)
            and symbol is not None
        ):
            self._symbol_details.clear_company_name(symbol)
        self._symbol_details.refresh_routes()
        self._cache.set_active_provider_connection_id(route.connection.connection_id)
        self._show_status_message(f"Using {route.connection.display_name}", 5000)
        if self._state.symbol is not None:
            active_route = self._route_for_symbol(self._state.symbol)
            self._extension_runtime.set_cache_namespace(active_route.cache_namespace)
            self._load()
        self._refresh_watchlist_snapshots()
        self._refresh_level1()

    # ------------------------------------------------------------------
    # Watchlist & quotes
    # ------------------------------------------------------------------

    def _on_watchlist_symbol_selected(self, symbol: str) -> None:
        self._state.symbol = symbol
        self._symbol_bar.set_symbol(symbol)
        self._load()

    def _on_watchlist_add(self, symbol: str) -> None:
        self._cache.add_to_watchlist(symbol)
        self._watchlist.add_symbol(symbol)
        self._quotes.note_watchlist_changed()
        self._refresh_watchlist_snapshots()

    def _on_watchlist_remove(self, symbol: str) -> None:
        self._cache.remove_from_watchlist(symbol)
        self._watchlist.remove_symbol(symbol)
        self._quotes.note_watchlist_changed()
        self._refresh_watchlist_snapshots()

    def _on_watchlist_reorder(self, symbols: list[str]) -> None:
        self._cache.reorder_watchlist(symbols)

    def _refresh_watchlist_snapshots(self) -> None:
        if not (self._closing or self._load_state.stopping):
            self._quotes.refresh_snapshots()

    def _refresh_level1(self) -> None:
        if not (self._closing or self._load_state.stopping):
            self._quotes.refresh_level1()

    def _on_watchlist_snapshots_ready(
        self, changes: dict[str, float | None],
    ) -> None:
        if self._closing or self._load_state.stopping:
            return
        self._watchlist.set_percent_changes(changes)

    def _on_level1_ready(self, quote: Level1Quote) -> None:
        if self._closing or self._load_state.stopping:
            return
        self._app_header.set_quote(quote)
        self._symbol_details.update_quote(quote)

    def _open_symbol_details(self) -> None:
        symbol = self._state.symbol
        if symbol is None or self._load_state.stopping:
            return
        self._symbol_details.show(symbol, self._quotes.current_details_quote())

    # ------------------------------------------------------------------
    # Shutdown & cleanup
    # ------------------------------------------------------------------

    def _stop_data_workers(self) -> None:
        self._load_state.stop()
        self._hide_carried_overlay()
        self._market_status_bar.stop_clock()
        for component in self._background_components:
            component.stop()
        self._symbol_bar.stop_search()
        self._extensions.stop()
        if self._live_refresh_timer.isActive():
            self._live_refresh_timer.stop()
        if self._chart_load_timer.isActive():
            self._chart_load_timer.stop()
        self._history_refresh_timer.stop()
        self._drop_refresh_reload()
        for task in tuple(self._chart_load_tasks.values()):
            task.cancellation_event.set()

    def _data_workers_busy(self) -> bool:
        return bool(self._chart_load_tasks) or any(
            component.busy for component in self._background_components
        )

    def _maybe_finalize_close(self) -> None:
        if (
            not self._closing
            or self._close_finalized
            or self._close_finalize_scheduled
            or self._data_workers_busy()
        ):
            return
        self._close_finalize_scheduled = True
        QTimer.singleShot(0, self._finalize_close)

    def _finalize_close(self) -> None:
        self._close_finalize_scheduled = False
        if (
            not self._closing
            or self._close_finalized
            or self._data_workers_busy()
        ):
            return
        self._extensions.uninstall_disable_handler()
        self._cache.close()
        self._load_timing.close()
        self._close_finalized = True
        self.close_finalized.emit()
        self.close()

    def closeEvent(self, event: QCloseEvent | None) -> None:
        if self._close_finalized:
            super().closeEvent(event)
            return
        if event is not None:
            event.ignore()
        if self._closing:
            return
        self._closing = True
        for widget in (
            self._app_header,
            self._watchlist,
            self._symbol_bar,
            self._chart,
        ):
            widget.setEnabled(False)
        self._stop_data_workers()
        self.hide()
        self._maybe_finalize_close()
