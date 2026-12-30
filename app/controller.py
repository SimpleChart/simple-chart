"""
app/controller.py

MainWindow orchestration for SimpleChart.

MainWindow coordinates the workspace UI (header, watchlist, symbol bar, chart
pane, status bar) and window-level services (quotes, earnings, provider session,
task pool, symbol refresh, basis resolution, shutdown) while delegating
per-chart state and loading to app/chart_pane.py:
  - app/chart_pane.py           (ChartPane, PaneServices)
  - app/chart_task_pool.py      (ChartTaskPool)
  - app/provider_session.py     (startup routing, credentials, route switching)
  - app/quotes.py               (watchlist snapshots, Level 1, company names)
  - app/chart_workers.py        (FetchWorker, OlderHistoryWorker, LiveRefreshWorker)
  - app/basis_resolver.py       (adjustment-basis cache resolution)
  - app/extension_presenter.py  (extension rendering, drawing/drag, dialogs, notices)
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from PyQt6.QtCore import QEvent, QObject, QTimer, Qt, pyqtBoundSignal, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCloseEvent, QGuiApplication, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.application_settings import ApplicationSettingsDialog
from app.basis_resolver import BasisResolver
from app.chart_events import chart_event_markers
from app.chart_load_state import ChartLoadRequest
from app.chart_pane import ChartPane, PaneServices
from app.chart_task_pool import MAX_ACTIVE_CHART_LOADS, ChartTaskPool
from app.chart_workers import RefreshReload, SymbolRefresh
from app.data_quality import (
    SymbolRefreshPlan,
    SymbolRefreshState,
    SymbolRefreshStatus,
)
from app.data_source_status import DataSourceStatus, SourceStatus
from app.dialogs import (
    ApplicationMessageDialog,
    MessageKind,
    ask_basis_change_choice,
    ask_go_to_date,
    show_information,
    show_warning,
)
from app.earnings import EarningsFeed
from app.extension_presenter import DEFAULT_INITIAL_EXTENSIONS
from app.header_bar import AppHeader
from app.load_timing import LoadTimingLog
from app.market_status_bar import MarketStatusBar
from app.provider_session import ProviderSession
from app.quotes import QuoteFeed
from app.symbol_bar import SymbolBar
from app.symbol_details import SymbolDetails
from app.theme import Theme, apply_theme, composite_color, contrast_text, load_themes
from app.timeframe_bar import TimeframeBar
from app.watchlist import WatchlistWidget
from app.window_chrome import (
    MainWindowTitleBar,
    WindowResizeController,
    is_wayland_platform,
)
from chart.styles import LAST_PRICE_TAG_ALPHA, ChartColors
from data import history_policy
from data.cache import Cache
from data.models import ChartTimeMode, Level1Quote, OHLCVSeries, Timeframe
from data.provider import ProviderAvailability
from data.provider.credentials import CredentialStore, initialize_keyring_credential_store
from data.provider.registry import ProviderRegistry
from data.provider.routing import DataRoute
from data.provider.spec import Capability
from data.session import daily_bar_date
from simplechart.api import MarkerRender
from simplechart.extensions._drawing_store import VolatileDrawingStore
from simplechart.extensions._guard import queue_notice, set_disable_handler, take_notices

PROJECT_THEMES_DIR = Path(__file__).resolve().parent.parent / "themes"
USER_THEMES_DIR = Path.home() / ".simplechart" / "themes"

# Default initial extension set loaded on every newly opened symbol.
INITIAL_EXTENSIONS: list[tuple[str, dict[str, Any]]] = list(DEFAULT_INITIAL_EXTENSIONS)

_LIVE_REFRESH_MS = 15_000
_CHART_LOAD_DEBOUNCE_MS = 100
_MAX_ACTIVE_CHART_LOADS = MAX_ACTIVE_CHART_LOADS
_CARRIED_OVERLAY_DELAY_MS = 250
_SPLIT_PANE_MIN_WIDTH = 300
_SPLIT_HANDLE_WIDTH = 4
_SPLIT_LEFT_DEFAULT_TIMEFRAME = Timeframe.DAILY
_SPLIT_RIGHT_DEFAULT_TIMEFRAME = Timeframe.MIN30
_EXTENSION_NOTICE_TITLE = "Startup Notice"
_DEDUPED_WARNING_TITLES = frozenset(("Load Error", "No Data"))
_SOURCE_STATUS_SEVERITY: dict[SourceStatus, int] = {
    "connected": 0,
    "history": 1,
    "pending": 2,
    "error": 3,
}


def _pane_status_text(pane: ChartPane) -> str:
    secondary = pane.history_status or pane.bar_correction_notice
    return " ".join(text for text in (pane.extension_notice, secondary) if text)


def _format_pane_status(timeframe: Timeframe, text: str, *, prefixed: bool) -> str:
    if not text or not prefixed:
        return text
    if re.search(rf"\b{re.escape(timeframe.value)}\b", text, re.IGNORECASE):
        return text
    return f"{timeframe.value.capitalize()}: {text}"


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
        # UI chrome & workspace widgets
        # ------------------------------------------------------------------
        theme = self._start_theme()
        self._current_theme: Theme = theme
        self._show_last_price_line: bool = self._cache.get_show_last_price_line()
        self._chart_time: ChartTimeMode = self._cache.get_chart_time()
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
        self._chart_area = chart_area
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

        self._quotes = QuoteFeed(
            self._db_path,
            self._cache,
            self._router,
            self._provider_registry,
            get_watchlist_symbols=self._watchlist.symbols,
            get_active_symbol=lambda: self._target_pane().symbol,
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

        # ------------------------------------------------------------------
        # Task pool, refresh, shutdown, and chart pane
        # ------------------------------------------------------------------
        self._task_pool = ChartTaskPool(
            on_task_finished=self._on_chart_task_finished,
            max_active=_MAX_ACTIVE_CHART_LOADS,
        )
        self._chart_load_tasks = self._task_pool.tasks
        self._symbol_refreshes: dict[tuple[str, str], SymbolRefresh] = {}
        self._symbol_refresh_statuses: dict[tuple[str, str], SymbolRefreshStatus] = {}
        self._refresh_reload: RefreshReload | None = None
        self._pending_basis_resolves: dict[tuple[str, str], DataRoute] = {}
        self._active_basis_resolves: set[tuple[str, str]] = set()
        self._queued_basis_resolves: dict[tuple[str, str], DataRoute] = {}
        self._last_chart_status_text = ""
        self._shown_warnings: set[str] = set()
        self._notice_dialogs: list[ApplicationMessageDialog] = []
        self._notices_scheduled = False

        self._closing = False
        self._close_finalized = False
        self._close_finalize_scheduled = False

        self._live_refresh_timer = QTimer(self)
        self._live_refresh_timer.setInterval(_LIVE_REFRESH_MS)
        self._live_refresh_timer.timeout.connect(self._refresh_live_bars)

        self._volatile_drawing_store = VolatileDrawingStore()
        services = PaneServices(
            cache=self._cache,
            db_path=self._db_path,
            registry=self._provider_registry,
            route_for_symbol=self._route_for_symbol,
            get_load_timing=lambda: self._load_timing,
            task_pool=self._task_pool,
            volatile_store=self._volatile_drawing_store,
            get_event_markers=self._chart_event_markers_for,
            clock=lambda: datetime.now(tz=timezone.utc),
            local_today=lambda: datetime.now().date(),
            monotonic=lambda: time.monotonic(),
            cache_factory=lambda *args, **kwargs: Cache(*args, **kwargs),
            show_information=lambda parent, title, msg: show_information(parent, title, msg),
            ask_go_to_date=self._ask_go_to_date,
            get_initial_extensions=lambda: INITIAL_EXTENSIONS,
            chart_load_debounce_ms=_CHART_LOAD_DEBOUNCE_MS,
            carried_overlay_delay_ms=_CARRIED_OVERLAY_DELAY_MS,
            is_closing=lambda: self._closing,
            is_symbol_refresh_pending=lambda ns, sym: (ns, sym) in self._symbol_refreshes,
            status_changed=self._on_pane_status_changed,
            show_transient=self._show_transient,
            warn=self._warn,
            series_drawn=self._on_pane_series_drawn,
            timeframe_shown=self._on_pane_timeframe_shown,
            request_level1_refresh=lambda: self._refresh_level1(),
            resolve_basis=self._resolve_basis,
            store_mutated=self._on_store_mutated,
            begin_chart_entry=self._symbol_bar.begin_chart_entry,
            end_refresh_reload=self._end_refresh_reload,
            drop_refresh_reload=self._drop_refresh_reload,
        )
        self._pane_services = services
        self._chart_stack = QStackedWidget(chart_area)
        self._chart_stack.setObjectName("chartStack")
        self._single_pane = ChartPane(
            services,
            cache_namespace=self._selected_route.cache_namespace,
            colors=_chart_colors(theme),
            show_last_price=self._show_last_price_line,
            chart_time=self._chart_time,
            parent=self._chart_stack,
        )
        self._split_splitter = QSplitter(Qt.Orientation.Horizontal, self._chart_stack)
        self._split_splitter.setObjectName("splitChartSplitter")
        self._split_splitter.setChildrenCollapsible(False)
        self._split_splitter.setHandleWidth(_SPLIT_HANDLE_WIDTH)
        self._chart_stack.addWidget(self._single_pane)
        self._chart_stack.addWidget(self._split_splitter)
        self._chart_stack.setCurrentIndex(0)

        self._split_view = False
        self._left_container: QWidget | None = None
        self._right_container: QWidget | None = None
        self._left_timeframe_bar: TimeframeBar | None = None
        self._right_timeframe_bar: TimeframeBar | None = None
        self._left_pane: ChartPane | None = None
        self._right_pane: ChartPane | None = None
        self._focused_pane: ChartPane | None = None

        self._earnings.history_changed.connect(self._on_earnings_history_changed)

        chart_layout.addWidget(self._symbol_bar)
        chart_layout.addWidget(self._chart_stack, 1)
        main_layout.addWidget(chart_area)
        self.setCentralWidget(frame)

        self._focus_tracking_installed = False
        self._event_filter_installed = False
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.focusChanged.connect(self._on_app_focus_changed)
            self._focus_tracking_installed = True

        self._reset_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        self._reset_shortcut.activated.connect(self._on_reset_viewport_shortcut)
        self._go_to_date_shortcut = QShortcut(QKeySequence("Ctrl+G"), self)
        self._go_to_date_shortcut.activated.connect(self._on_go_to_date_shortcut)
        self._cancel_shortcut = QShortcut(QKeySequence("Esc"), self)
        self._cancel_shortcut.activated.connect(self._on_cancel_interaction_shortcut)

        self._symbol_bar.symbol_changed.connect(self._on_symbol_changed)
        self._symbol_bar.timeframe_changed.connect(self._on_timeframe_changed)
        self._symbol_bar.split_view_toggled.connect(self.set_split_view)
        self._symbol_bar.settings_requested.connect(self._on_application_settings)
        self._market_status_bar.messageChanged.connect(self._on_status_message_changed)

        # Announce startup plugin/theme notices once the window event loop turns.
        self._install_disable_handler()

        # Load the initial symbol: first watchlist entry, or SPY.
        watchlist = self._cache.get_watchlist()
        initial_symbol = watchlist[0] if watchlist else "SPY"
        if self._provider_session.startup_fallback_reason is not None:
            self._show_status_message(
                f"{self._provider_session.startup_fallback_reason} Using "
                f"{provider_registry.fallback_provider.display_name} for this session.",
                0,
            )
        self._select_symbol(initial_symbol, update_symbol_bar=True)
        self._quotes.start()
        self._live_refresh_timer.start()
        self._refresh_watchlist_snapshots()

    # ------------------------------------------------------------------
    # Pane addressing, split view, focus tracking & window shortcuts
    # ------------------------------------------------------------------

    def _panes(self) -> list[ChartPane]:
        panes = [self._single_pane]
        if self._left_pane is not None:
            panes.append(self._left_pane)
        if self._right_pane is not None:
            panes.append(self._right_pane)
        return panes

    def _active_panes(self) -> list[ChartPane]:
        return [pane for pane in self._panes() if pane.active]

    def _target_pane(self) -> ChartPane:
        if self._split_view and self._focused_pane is not None:
            return self._focused_pane
        return self._single_pane

    def _panes_stopping(self) -> bool:
        return all(pane.stopping for pane in self._panes())

    def _build_split_side(
        self, timeframe: Timeframe, symbol: str | None,
    ) -> tuple[QWidget, TimeframeBar, ChartPane]:
        container = QWidget(self._split_splitter)
        container.setMinimumWidth(_SPLIT_PANE_MIN_WIDTH)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        timeframe_bar = TimeframeBar(compact=True, parent=container)
        timeframe_bar.set_timeframe(timeframe)
        cache_namespace = (
            self._route_for_symbol(symbol).cache_namespace
            if symbol is not None
            else self._selected_route.cache_namespace
        )
        pane = ChartPane(
            self._pane_services,
            cache_namespace=cache_namespace,
            colors=_chart_colors(self._current_theme),
            timeframe=timeframe,
            show_last_price=self._show_last_price_line,
            chart_time=self._chart_time,
            active=False,
            parent=container,
        )
        if symbol is not None:
            pane.set_symbol(symbol)
        timeframe_bar.timeframe_changed.connect(pane.set_timeframe)

        layout.addWidget(timeframe_bar)
        layout.addWidget(pane, 1)
        self._split_splitter.addWidget(container)
        return container, timeframe_bar, pane

    def _ensure_split_panes(self) -> bool:
        if self._left_pane is not None and self._right_pane is not None:
            return False
        symbol = self._single_pane.wanted_symbol
        self._left_container, self._left_timeframe_bar, self._left_pane = (
            self._build_split_side(_SPLIT_LEFT_DEFAULT_TIMEFRAME, symbol)
        )
        self._right_container, self._right_timeframe_bar, self._right_pane = (
            self._build_split_side(_SPLIT_RIGHT_DEFAULT_TIMEFRAME, symbol)
        )
        self._split_splitter.setStretchFactor(0, 1)
        self._split_splitter.setStretchFactor(1, 1)
        return True

    def set_split_view(self, enabled: bool) -> None:
        if self._closing or self._panes_stopping() or enabled == self._split_view:
            return
        self._shown_warnings.clear()
        if enabled:
            self._single_pane.deactivate()
            created = self._ensure_split_panes()
            assert self._left_pane is not None and self._right_pane is not None
            self._split_view = True
            self._install_split_event_filter()
            self._focused_pane = self._left_pane
            self._symbol_bar.set_split_view_checked(True)
            self._symbol_bar.set_timeframes_visible(False)
            self._chart_stack.setCurrentIndex(1)
            if created:
                width = max(self._split_splitter.width(), self._chart_stack.width())
                half = max(_SPLIT_PANE_MIN_WIDTH, width // 2)
                self._split_splitter.setSizes([half, half])
            self._sync_focus_accent()
            self._left_pane.activate()
            self._right_pane.activate()
            self._sync_status_bar()
            self._sync_data_source_status()
            return

        self._split_view = False
        self._remove_split_event_filter()
        if self._left_pane is not None:
            self._left_pane.deactivate()
        if self._right_pane is not None:
            self._right_pane.deactivate()
        self._sync_focus_accent()
        self._chart_stack.setCurrentIndex(0)
        self._symbol_bar.set_split_view_checked(False)
        self._symbol_bar.set_timeframes_visible(True)
        self._symbol_bar.set_timeframe(self._single_pane.timeframe)
        self._symbol_bar.set_stock_timeframes_enabled(
            self._single_pane.allow_stock_timeframes
        )
        self._single_pane.activate()
        self._sync_status_bar()
        self._sync_data_source_status()

    def _pane_for_widget(self, widget: QWidget | None) -> ChartPane | None:
        if widget is None or not self._split_view:
            return None
        for container, pane in (
            (self._left_container, self._left_pane),
            (self._right_container, self._right_pane),
        ):
            if (
                container is not None
                and pane is not None
                and (widget is container or container.isAncestorOf(widget))
            ):
                return pane
        return None

    def _sync_focus_accent(self) -> None:
        for bar, pane in (
            (self._left_timeframe_bar, self._left_pane),
            (self._right_timeframe_bar, self._right_pane),
        ):
            if bar is not None:
                bar.set_focused(self._split_view and pane is self._focused_pane)

    def _set_focused_pane(self, pane: ChartPane) -> None:
        changed = self._focused_pane is not pane
        self._focused_pane = pane
        self._sync_focus_accent()
        if changed:
            self._sync_status_bar()
            self._sync_data_source_status()

    def _on_app_focus_changed(
        self, _old: QWidget | None, new: QWidget | None,
    ) -> None:
        if self._closing or not self._split_view:
            return
        pane = self._pane_for_widget(new)
        if pane is not None:
            self._set_focused_pane(pane)

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        if not self._split_view or self._closing or event is None:
            return False
        if (
            event.type()
            in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.Wheel,
                QEvent.Type.NativeGesture,
            )
            and isinstance(watched, QWidget)
        ):
            pane = self._pane_for_widget(watched)
            if pane is not None:
                self._set_focused_pane(pane)
        return False

    def _install_split_event_filter(self) -> None:
        if self._event_filter_installed or self._closing:
            return
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.installEventFilter(self)
            self._event_filter_installed = True

    def _remove_split_event_filter(self) -> None:
        if not self._event_filter_installed:
            return
        self._event_filter_installed = False
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.removeEventFilter(self)

    def _disconnect_focus_tracking(self) -> None:
        self._remove_split_event_filter()
        if not self._focus_tracking_installed:
            return
        self._focus_tracking_installed = False
        app = QApplication.instance()
        if isinstance(app, QApplication):
            try:
                app.focusChanged.disconnect(self._on_app_focus_changed)
            except TypeError:
                pass

    def _ask_go_to_date(self, pane: ChartPane, initial: date) -> date | None:
        if self._split_view:
            title = f"Go to Date \u2014 {pane.timeframe.value.capitalize()}"
            return ask_go_to_date(pane, initial, title=title)
        return ask_go_to_date(pane, initial)

    def _on_reset_viewport_shortcut(self) -> None:
        if not self._closing:
            self._target_pane().reset_viewport()

    def _on_go_to_date_shortcut(self) -> None:
        if not self._closing:
            self._target_pane().go_to_date()

    def _on_cancel_interaction_shortcut(self) -> None:
        if not self._closing:
            self._target_pane().cancel_interaction()

    # ------------------------------------------------------------------
    # Status bar, data-source dot, warnings, and extension notices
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

    def _compose_status_text(self) -> str:
        active = self._active_panes()
        if not active:
            return ""
        target = self._target_pane()
        ordered = (
            [target, *(pane for pane in active if pane is not target)]
            if target in active
            else list(active)
        )
        prefixed = len(active) > 1
        for pane in ordered:
            text = _pane_status_text(pane)
            if text:
                return _format_pane_status(pane.timeframe, text, prefixed=prefixed)
        return ""

    def _sync_status_bar(self) -> None:
        if self._closing:
            return
        status_bar = self.statusBar()
        if status_bar is None:
            return
        desired = self._compose_status_text()
        previous = self._last_chart_status_text
        current = status_bar.currentMessage()
        if desired:
            if desired != previous or not current:
                self._last_chart_status_text = desired
                self._show_status_message(desired)
            return
        self._last_chart_status_text = ""
        if previous and current == previous:
            self._clear_status_message()

    def _sync_data_source_status(self) -> None:
        if self._closing:
            return
        active = self._active_panes()
        if not active:
            return
        target = self._target_pane()
        ordered = (
            [target, *(pane for pane in active if pane is not target)]
            if target in active
            else list(active)
        )
        chosen = max(
            ordered,
            key=lambda pane: _SOURCE_STATUS_SEVERITY[pane.data_source_status],
        )
        self._data_source_status.set_data_source(
            chosen.data_source_name, chosen.data_source_status,
        )

    def _on_pane_status_changed(self, pane: ChartPane) -> None:
        if self._closing or not pane.active:
            return
        self._sync_status_bar()
        self._sync_data_source_status()

    def _show_transient(self, pane: ChartPane, text: str, timeout_ms: int) -> None:
        if self._closing or not pane.active:
            return
        formatted = _format_pane_status(
            pane.timeframe, text, prefixed=len(self._active_panes()) > 1,
        )
        self._show_status_message(formatted, timeout_ms)

    def _warn(self, pane: ChartPane, title: str, text: str) -> None:
        if self._closing or not pane.active:
            return
        if pane.dedupe_warnings and title in _DEDUPED_WARNING_TITLES:
            if title in self._shown_warnings:
                return
            self._shown_warnings.add(title)
        show_warning(self, title, text)

    def _on_pane_series_drawn(self, pane: ChartPane, symbol: str) -> None:
        if self._closing or not pane.active:
            return
        if pane is self._target_pane():
            self._symbol_bar.set_symbol(symbol, preserve_edit=True)
            self._watchlist.set_active_symbol(symbol)

    def _on_store_mutated(self, source: ChartPane, symbol: str) -> None:
        if self._closing:
            return
        for pane in self._panes():
            if pane is not source:
                pane.reload_drawings(symbol)

    def _on_pane_timeframe_shown(self, pane: ChartPane) -> None:
        if self._closing or not pane.active:
            return
        if pane is self._single_pane:
            self._symbol_bar.set_timeframe(pane.timeframe)
            self._symbol_bar.set_stock_timeframes_enabled(pane.allow_stock_timeframes)
        elif pane is self._left_pane and self._left_timeframe_bar is not None:
            self._left_timeframe_bar.set_timeframe(pane.timeframe)
            self._left_timeframe_bar.set_stock_timeframes_enabled(pane.allow_stock_timeframes)
        elif pane is self._right_pane and self._right_timeframe_bar is not None:
            self._right_timeframe_bar.set_timeframe(pane.timeframe)
            self._right_timeframe_bar.set_stock_timeframes_enabled(pane.allow_stock_timeframes)

    def _on_status_message_changed(self, message: str) -> None:
        if message or self._closing or self._panes_stopping():
            return
        self._last_chart_status_text = ""
        self._sync_status_bar()

    def _install_disable_handler(self) -> None:
        set_disable_handler(self._on_extensions_turned_off)
        self._schedule_notice_check()

    def _on_extensions_turned_off(self, names: frozenset[str]) -> None:
        if names:
            for pane in self._panes():
                pane.handle_extensions_turned_off(names)
        self._schedule_notice_check()

    def _schedule_notice_check(self) -> None:
        if self._notices_scheduled:
            return
        self._notices_scheduled = True
        QTimer.singleShot(0, self._show_notices)

    def _show_notices(self) -> None:
        self._notices_scheduled = False
        if self._closing:
            return
        notices = take_notices()
        if not notices:
            return
        dialog = ApplicationMessageDialog(
            _EXTENSION_NOTICE_TITLE,
            "\n".join(notices),
            MessageKind.WARNING,
            self,
        )
        dialog.setModal(False)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def untrack(_arg: object = None) -> None:
            self._notice_dialogs = [
                open_dialog
                for open_dialog in self._notice_dialogs
                if open_dialog is not dialog
            ]

        self._notice_dialogs.append(dialog)
        dialog.finished.connect(untrack)
        dialog.destroyed.connect(untrack)
        dialog.show()

    def _close_notice_dialogs(self) -> None:
        for dialog in tuple(self._notice_dialogs):
            dialog.close()
        self._notice_dialogs.clear()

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
        self._current_theme = theme
        apply_theme(app, theme)
        colors = _chart_colors(theme)
        for pane in self._panes():
            pane.apply_colors(colors)
        self._app_header.refresh_theme()
        self._watchlist.refresh_theme()
        self._data_source_status.refresh_theme()
        if self._window_title_bar is not None:
            self._window_title_bar.refresh_theme()
        self._symbol_details.refresh_theme()

    def _select_earnings_symbol(self, symbol: str) -> None:
        self._earnings.select(symbol, self._cache.get_chart_event_visibility())

    def _on_earnings_history_changed(self) -> None:
        for pane in self._panes():
            pane.refresh_event_markers()

    @pyqtSlot(str, bool, str)
    def _set_upcoming_earnings(self, label: str, highlight: bool, source: str) -> None:
        self._app_header.set_earnings_source(source)
        self._app_header.set_earnings_date(label, highlight=highlight)

    def _chart_event_markers_for(self, series: OHLCVSeries) -> list[MarkerRender]:
        if series.symbol != self._earnings.symbol:
            return []
        return chart_event_markers(series, self._earnings.history, self._earnings.visibility)

    def _select_symbol(
        self,
        symbol: str,
        *,
        update_symbol_bar: bool = False,
        route_committed: bool = False,
    ) -> None:
        self._shown_warnings.clear()
        quote_refreshed = route_committed or self._quotes.current_symbol != symbol
        if route_committed:
            cache_namespace = self._route_for_symbol(symbol).cache_namespace
            for pane in self._panes():
                pane.on_route_committed(cache_namespace, quote_refreshed=quote_refreshed)
        else:
            for pane in self._panes():
                pane.set_symbol(symbol, quote_refreshed=quote_refreshed)
        self._app_header.set_symbol(symbol)
        if self._quotes.clear_stale_details_quote():
            self._symbol_details.retain_quote()
        self._select_earnings_symbol(symbol)
        if update_symbol_bar:
            self._symbol_bar.set_symbol(symbol)
        if quote_refreshed:
            self._refresh_level1()

    def _on_symbol_changed(self, symbol: str) -> None:
        self._select_symbol(symbol)

    def _on_timeframe_changed(self, tf: Timeframe) -> None:
        self._single_pane.set_timeframe(tf)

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

    def _on_chart_task_finished(self) -> None:
        self._rewind_drained_symbols()
        for pane in self._active_panes():
            pane.dispatch_pending_if_ready()
        self._drain_pending_basis_resolves()
        self._pump_live_refresh()
        self._maybe_finalize_close()
        for pane in self._active_panes():
            pane.schedule_older_history_check()

    def _refresh_live_bars(self) -> None:
        if self._closing:
            return
        for pane in self._active_panes():
            pane.mark_live_refresh_due()
        self._pump_live_refresh()

    def _pump_live_refresh(self) -> None:
        if self._closing:
            return
        for pane in self._active_panes():
            if pane.live_refresh_due:
                pane.refresh_live_bars()

    def _resolve_basis(self, pane: ChartPane, route: DataRoute, symbol: str) -> None:
        if self._closing or not pane.active:
            return
        key = (route.cache_namespace, symbol)
        if self._task_pool.has_task_for_symbol(
            route.cache_namespace, symbol, excluding=pane,
        ):
            self._pending_basis_resolves[key] = route
            return
        self._run_basis_resolve(key, route, symbol)

    def _drain_pending_basis_resolves(self) -> None:
        if self._closing:
            return
        active = self._active_panes()
        for key, route in tuple(self._pending_basis_resolves.items()):
            ns, symbol = key
            shown = any(
                pane.symbol == symbol
                and self._route_for_symbol(symbol).cache_namespace == ns
                for pane in active
            )
            if not shown:
                self._pending_basis_resolves.pop(key, None)
                continue
            if self._task_pool.has_task_for_symbol(ns, symbol):
                continue
            if any(pane.has_pending_load_for(ns, symbol) for pane in active):
                continue
            self._pending_basis_resolves.pop(key, None)
            self._run_basis_resolve(key, route, symbol)

    def _run_basis_resolve(
        self, key: tuple[str, str], route: DataRoute, symbol: str,
    ) -> None:
        if self._closing:
            return
        self._pending_basis_resolves.pop(key, None)
        if key in self._active_basis_resolves:
            self._queued_basis_resolves[key] = route
            return
        self._active_basis_resolves.add(key)
        rescaled = False
        try:
            next_route: DataRoute | None = route
            while next_route is not None and not self._closing:
                current_route = next_route
                next_route = None
                if self._basis_resolver.resolve(
                    current_route,
                    symbol,
                    self,
                    ask_choice=ask_basis_change_choice,
                    show_warning_fn=show_warning,
                ):
                    rescaled = True
                if not self._closing:
                    next_route = self._queued_basis_resolves.pop(key, None)
        finally:
            self._queued_basis_resolves.pop(key, None)
            self._active_basis_resolves.discard(key)
        if rescaled and not self._closing:
            self._reload_panes_after_basis_rescale(key[0], symbol)

    def _reload_panes_after_basis_rescale(
        self, cache_namespace: str, symbol: str,
    ) -> None:
        self._shown_warnings.clear()
        for pane in self._panes():
            if pane.active:
                if (
                    pane.symbol == symbol
                    and self._route_for_symbol(symbol).cache_namespace == cache_namespace
                ):
                    pane.reload_after_basis_change()
            elif pane.symbol == symbol or pane.wanted_symbol == symbol:
                pane.flag_full_reload()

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

    def _finish_refresh_reload_if_empty(self) -> None:
        reload = self._refresh_reload
        if reload is None or reload.pending_generations:
            return
        self._refresh_reload = None
        if reload.any_failed:
            text = (
                f"{reload.symbol} refresh stopped: the download failed. "
                "The missing data downloads on the next load."
            )
            state: SymbolRefreshState = "failed"
        elif reload.any_succeeded:
            text = (
                f"{reload.symbol} refreshed at "
                f"{_clock_text(datetime.now(tz=timezone.utc))}. "
                "Other timeframes update when you view them."
            )
            state = "done"
        else:
            text = _refreshed_off_screen_text(reload.symbol, reload.rewound_at)
            state = "done"
        self._set_symbol_refresh_status(
            reload.cache_namespace,
            reload.symbol,
            text,
            state,
        )

    def _end_refresh_reload(self, request: ChartLoadRequest, failed: bool) -> None:
        """
        Report the end of a terminal request if it is part of the refresh reload.
        A failure never shows the error text, which can echo credentials.
        """
        reload = self._refresh_reload
        if reload is None or request.generation not in reload.pending_generations:
            return
        reload.pending_generations.discard(request.generation)
        if failed:
            reload.any_failed = True
        else:
            reload.any_succeeded = True
        self._finish_refresh_reload_if_empty()

    def _drop_refresh_reload(self, generation: int | None = None) -> None:
        reload = self._refresh_reload
        if reload is None:
            return
        if generation is None:
            reload.pending_generations.clear()
        else:
            reload.pending_generations.discard(generation)
        self._finish_refresh_reload_if_empty()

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
            and route.aggregator.older_source(symbol, timeframe) is None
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
        self._task_pool.cancel_symbol(refresh.cache_namespace, refresh.symbol)
        self._rewind_drained_symbols()
        if key in self._symbol_refreshes:
            self._set_symbol_refresh_status(
                *key,
                "Waiting for the current chart load to finish…",
                state="running",
            )

    def _rewind_drained_symbols(self) -> None:
        loading = self._task_pool.loading_symbols()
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
            route_matches = (
                self._route_for_symbol(refresh.symbol).cache_namespace
                == refresh.cache_namespace
            )
            requests: list[ChartLoadRequest] = []
            if route_matches and not self._closing:
                self._shown_warnings.clear()
                for pane in self._panes():
                    if pane.stopping:
                        continue
                    if pane.active:
                        if pane.symbol == refresh.symbol:
                            request = pane.reload_for_symbol_refresh(
                                history_starts[pane.timeframe]
                            )
                            if request is not None:
                                requests.append(request)
                    elif pane.wanted_symbol == refresh.symbol:
                        pane.flag_symbol_refresh(
                            refresh.symbol,
                            history_starts[pane.timeframe],
                        )
                    elif pane.symbol == refresh.symbol:
                        pane.flag_full_reload()
            if requests:
                self._refresh_reload = RefreshReload(
                    refresh.cache_namespace,
                    refresh.symbol,
                    (req.generation for req in requests),
                    now,
                )
                self._set_symbol_refresh_status(
                    *key, f"Refreshing {refresh.symbol}…", state="running",
                )
            else:
                self._set_symbol_refresh_status(
                    *key, _refreshed_off_screen_text(refresh.symbol, now),
                )

    # ------------------------------------------------------------------
    # Settings & provider switching
    # ------------------------------------------------------------------

    def _on_application_settings(self) -> None:
        if self._closing or self._panes_stopping():
            return
        if self._provider_session.busy:
            show_information(
                self,
                "Connection Test In Progress",
                "Wait for the current provider connection test to finish.",
            )
            return
        target = self._target_pane()
        current_symbol = target.symbol
        current_route = (
            None
            if current_symbol is None
            else self._route_for_symbol(current_symbol)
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
            current_symbol=current_symbol,
            current_timeframe=target.timeframe,
            comparison_service=self._provider_session.make_comparison_service(),
            symbol_refresh=self,
            theme_names=self._theme_names,
        )
        result = dialog.exec()
        self._connections_needing_activation.update(dialog.configured_connections())
        if dialog.bars_changed():
            self._shown_warnings.clear()
            for pane in self._panes():
                pane.reload_bars()
        if result == QDialog.DialogCode.Accepted:
            saved_theme = self._cache.get_theme()
            if saved_theme != previous_theme and saved_theme in self._themes:
                self._apply_theme(self._themes[saved_theme])
            self._show_last_price_line = self._cache.get_show_last_price_line()
            self._chart_time = self._cache.get_chart_time()
            for pane in self._panes():
                pane.apply_chart_settings(
                    show_last_price=self._show_last_price_line,
                    chart_time=self._chart_time,
                )
            symbol = self._target_pane().symbol
            if symbol is not None:
                self._select_earnings_symbol(symbol)
                for pane in self._panes():
                    pane.refresh_event_markers()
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
        if self._closing or self._panes_stopping():
            return
        self._provider_session.request_activation(connection_id)

    def _on_provider_activation_failed(self, _display_name: str, message: str) -> None:
        if self._closing or self._panes_stopping():
            return
        show_warning(self, "Connection Failed", message)

    def _commit_provider_route(self, route: DataRoute) -> None:
        if self._closing or self._panes_stopping():
            return
        symbol = self._target_pane().symbol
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
        if symbol is not None:
            self._select_symbol(symbol, route_committed=True)
        self._refresh_watchlist_snapshots()
        if symbol is None:
            self._refresh_level1()

    # ------------------------------------------------------------------
    # Watchlist & quotes
    # ------------------------------------------------------------------

    def _on_watchlist_symbol_selected(self, symbol: str) -> None:
        self._select_symbol(symbol, update_symbol_bar=True)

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
        if not (self._closing or self._panes_stopping()):
            self._quotes.refresh_snapshots()

    def _refresh_level1(self) -> None:
        if not (self._closing or self._panes_stopping()):
            self._quotes.refresh_level1()

    def _on_watchlist_snapshots_ready(
        self, changes: dict[str, float | None],
    ) -> None:
        if self._closing or self._panes_stopping():
            return
        self._watchlist.set_percent_changes(changes)

    def _on_level1_ready(self, quote: Level1Quote) -> None:
        if self._closing or self._panes_stopping():
            return
        self._app_header.set_quote(quote)
        self._symbol_details.update_quote(quote)

    def _open_symbol_details(self) -> None:
        target = self._target_pane()
        symbol = target.symbol
        if symbol is None or self._closing or target.stopping:
            return
        self._symbol_details.show(symbol, self._quotes.current_details_quote())

    # ------------------------------------------------------------------
    # Shutdown & cleanup
    # ------------------------------------------------------------------

    def _stop_data_workers(self) -> None:
        for pane in self._panes():
            pane.stop()
        self._close_notice_dialogs()
        self._market_status_bar.stop_clock()
        for component in self._background_components:
            component.stop()
        self._symbol_bar.stop_search()
        if self._live_refresh_timer.isActive():
            self._live_refresh_timer.stop()
        self._drop_refresh_reload()
        self._task_pool.cancel_all()

    def _data_workers_busy(self) -> bool:
        return self._task_pool.busy or any(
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
        self._disconnect_focus_tracking()
        set_disable_handler(None)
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
        self._disconnect_focus_tracking()
        for widget in (
            self._app_header,
            self._watchlist,
            self._symbol_bar,
            self._chart_area,
        ):
            widget.setEnabled(False)
        self._stop_data_workers()
        self.hide()
        self._maybe_finalize_close()
