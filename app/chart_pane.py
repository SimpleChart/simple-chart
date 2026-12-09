"""
app/chart_pane.py

Single-chart widget and its per-chart controller state: State, extensions,
ChartWidget, ChartLoadState, load/history/live-refresh pipeline, Go to Date,
carried timeframe switches, and chart notices.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from typing import Any, Literal

import numpy as np

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from app.chart_load_state import (
    ChartLoadPhase,
    ChartLoadRequest,
    ChartLoadState,
    FailAction,
    FinishAction,
    OlderDoneAction,
)
from app.chart_task_pool import ChartTaskPool
from app.chart_workers import (
    FetchWorker,
    LiveRefreshWorker,
    OlderHistoryWorker,
)
from app.data_source_status import SourceStatus
from app.extension_presenter import ExtensionPresenter, drawing_tool_entries
from app.extension_runtime import ChartExtensionRenderPass, ChartExtensionRuntime
from app.extension_store import ChartExtensionStore
from app.load_timing import LoadTimingLog
from app.state import State
from app.timeframe_bar import STOCK_ONLY_TIMEFRAMES
from chart.styles import ChartColors
from chart.window import ChartWidget
from data import bar_sync, history_policy
from data.cache import Cache
from data.calendar import bars_for_n_days
from data.models import Bar, ChartTimeMode, OHLCVSeries, Timeframe
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry
from data.provider.routing import DataRoute
from data.session import (
    daily_bar_date,
    daily_date_start,
    daily_read_end,
    intraday_session_dates,
)
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import TradingHours
from simplechart.api import MarkerRender, series_arrays
from simplechart.extensions._drawing_store import VolatileDrawingStore
from simplechart.extensions._guard import is_disabled

# Minimum spacing between interim re-renders while backfill unlocks content.
_HISTORY_REFRESH_INTERVAL_MS = 1000
_OLDER_HISTORY_ERROR_MS = 10_000
_STOCK_TIMEFRAME_FALLBACK = Timeframe.MIN30
_LOADING_OLDER_HISTORY_TEXT = "Loading older history..."
_DEACTIVATE_RELOAD_PHASES = frozenset(
    (
        ChartLoadPhase.QUEUED,
        ChartLoadPhase.LOADING,
        ChartLoadPhase.CACHED,
        ChartLoadPhase.PARTIAL,
        ChartLoadPhase.FAILED,
    )
)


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


@dataclass(frozen=True)
class PaneServices:
    cache: Cache
    db_path: str
    registry: ProviderRegistry
    route_for_symbol: Callable[[str], DataRoute]
    get_load_timing: Callable[[], LoadTimingLog]
    task_pool: ChartTaskPool
    volatile_store: VolatileDrawingStore
    get_event_markers: Callable[[OHLCVSeries], list[MarkerRender]]
    clock: Callable[[], datetime]
    local_today: Callable[[], date]
    monotonic: Callable[[], float]
    cache_factory: Callable[..., Cache]
    show_information: Callable[[QWidget | None, str, str], None]
    ask_go_to_date: Callable[[ChartPane, date], date | None]
    get_initial_extensions: Callable[[], list[tuple[str, dict[str, Any]]]]
    chart_load_debounce_ms: int
    carried_overlay_delay_ms: int
    is_closing: Callable[[], bool]
    is_symbol_refresh_pending: Callable[[str, str], bool]
    status_changed: Callable[[ChartPane], None]
    show_transient: Callable[[ChartPane, str, int], None]
    warn: Callable[[ChartPane, str, str], None]
    series_drawn: Callable[[ChartPane, str], None]
    timeframe_shown: Callable[[ChartPane], None]
    request_level1_refresh: Callable[[], None]
    resolve_basis: Callable[[ChartPane, DataRoute, str], None]
    store_mutated: Callable[[ChartPane, str], None]
    begin_chart_entry: Callable[[str], None]
    end_refresh_reload: Callable[[ChartLoadRequest, bool], None]
    drop_refresh_reload: Callable[[int], None]


class ChartPane(QWidget):
    """One self-contained chart widget with its load, extension, and navigation state."""

    def __init__(
        self,
        services: PaneServices,
        *,
        cache_namespace: str,
        colors: ChartColors,
        timeframe: Timeframe = Timeframe.DAILY,
        show_last_price: bool | None = None,
        chart_time: ChartTimeMode | None = None,
        active: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._services = services
        self._active = active
        self._wanted_symbol: str | None = None
        self._pending_bars_reload = False
        self._pending_events_refresh = False
        self._pending_drawings_reload = False
        self._pending_basis_check = False
        self._pending_full_reload = False
        self._pending_refresh_history_start: tuple[str, datetime] | None = None
        self._live_refresh_due = False
        self._dedupe_warnings = False
        self._allow_stock_timeframes = True

        self._state = State(timeframe=timeframe)
        self._extension_store = ChartExtensionStore(
            self._state,
            services.cache,
            volatile_store=services.volatile_store,
            on_mutated=self._on_store_mutated,
        )
        self._extension_runtime = ChartExtensionRuntime(
            self._state,
            services.cache,
            self._extension_store,
            history_policy.DEFAULT_LOOKBACK_DAYS,
            cache_namespace,
            daily_reference_window=self._daily_reference_window,
        )
        self._extensions = ExtensionPresenter(
            self,
            self._state,
            self._extension_runtime,
            get_interactive_series=self._interactive_series,
            get_current_series=lambda: self._current_series,
            get_current_request=lambda: self._load_state.current_request,
            get_event_markers=services.get_event_markers,
            reload_extensions=self._reload_extensions,
            flush_held_history_merge=self._flush_held_history_merge,
            is_stopping=lambda: services.is_closing() or self._load_state.stopping,
            is_active=lambda: self._active,
            on_inactive_cleanup=self._flag_drawings_reload,
            get_initial_extensions=services.get_initial_extensions,
            show_warning_fn=lambda _parent, title, msg: services.warn(self, title, msg),
            show_information_fn=services.show_information,
            parent=self,
        )

        self._chart = ChartWidget(
            on_toggle=self._extensions.on_extension_toggled,
            on_configure=self._extensions.on_extension_configure,
            on_remove=self._extensions.on_extension_remove,
            on_add=self._extensions.on_add_extension,
            on_drawing_tool=self._extensions.on_drawing_tool_selected,
            drawing_tools=drawing_tool_entries(),
            colors=colors,
            install_window_shortcuts=False,
        )
        self._extensions.attach_chart(self._chart)
        self._chart.plot_manager.set_last_price_visible(
            services.cache.get_show_last_price_line()
            if show_last_price is None
            else show_last_price
        )
        self._chart.plot_manager.set_chart_time(
            services.cache.get_chart_time()
            if chart_time is None
            else chart_time
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._chart)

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

        self._load_state = ChartLoadState(services.task_pool.next_generation)

        self._last_history_refresh = 0.0
        self._history_refresh_timer = QTimer(self)
        self._history_refresh_timer.setSingleShot(True)
        self._history_refresh_timer.timeout.connect(self._refresh_partial_history)

        self._carried_overlay_text = ""
        self._carried_overlay_progress: float | None = None
        self._carried_overlay_timer = QTimer(self)
        self._carried_overlay_timer.setSingleShot(True)
        self._carried_overlay_timer.setInterval(services.carried_overlay_delay_ms)
        self._carried_overlay_timer.timeout.connect(self._show_carried_overlay)

        self._quote_refreshed_generation: int | None = None
        self._chart_load_timer = QTimer(self)
        self._chart_load_timer.setSingleShot(True)
        self._chart_load_timer.setInterval(services.chart_load_debounce_ms)
        self._chart_load_timer.timeout.connect(self._dispatch_pending_chart_load)

        self._older_history_check_timer = QTimer(self)
        self._older_history_check_timer.setSingleShot(True)
        self._older_history_check_timer.setInterval(0)
        self._older_history_check_timer.timeout.connect(self._check_older_history)

        self._live_refresh_failing = False

        self._bar_correction_notice: str | None = None
        self._extension_notice: str | None = None
        self._history_status_message: str | None = None
        self._data_source_name: str = services.registry.fallback_provider.display_name
        self._data_source_status: SourceStatus = "pending"

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    @property
    def symbol(self) -> str | None:
        return self._state.symbol

    @property
    def wanted_symbol(self) -> str | None:
        if self._wanted_symbol is not None:
            return self._wanted_symbol
        return self._state.symbol

    @property
    def timeframe(self) -> Timeframe:
        return self._state.timeframe

    @property
    def active(self) -> bool:
        return self._active

    @property
    def stopping(self) -> bool:
        return self._load_state.stopping

    @property
    def extension_notice(self) -> str | None:
        return self._extension_notice

    @property
    def history_status(self) -> str | None:
        return self._history_status_message

    @property
    def bar_correction_notice(self) -> str | None:
        return self._bar_correction_notice

    @property
    def data_source_name(self) -> str:
        return self._data_source_name

    @property
    def data_source_status(self) -> SourceStatus:
        return self._data_source_status

    @property
    def allow_stock_timeframes(self) -> bool:
        return self._allow_stock_timeframes

    @property
    def dedupe_warnings(self) -> bool:
        return self._dedupe_warnings

    @property
    def live_refresh_due(self) -> bool:
        return self._live_refresh_due

    def set_symbol(self, symbol: str, *, quote_refreshed: bool = False) -> None:
        if not self._active:
            self._wanted_symbol = symbol
            if (
                self._pending_refresh_history_start is not None
                and self._pending_refresh_history_start[0] != symbol
            ):
                self._pending_refresh_history_start = None
            return
        self._wanted_symbol = None
        self._state.symbol = symbol
        self._load(quote_refreshed=quote_refreshed, dedupe_warnings=True)

    def set_timeframe(self, tf: Timeframe) -> None:
        if not self._active:
            self._state.timeframe = tf
            self._pending_full_reload = True
            return
        target_date = self._load_state.carried_go_to_date
        if target_date is None:
            price_vb = self._chart.plot_manager.price_viewbox()
            target_date = None if price_vb.at_newest_bars() else self._view_center_date()
        self._state.timeframe = tf
        self._load(carried_date=target_date, dedupe_warnings=False)
        if target_date is not None and self._load_state.awaiting_first_draw:
            self._start_go_to_date(target_date, carried=True)

    def deactivate(self) -> None:
        if not self._active:
            return
        self._active = False
        self._live_refresh_due = False
        self._services.task_pool.cancel_owner(self)
        current = self._load_state.current_request
        if current is not None:
            self._services.drop_refresh_reload(current.generation)
        if self._history_status_message == _LOADING_OLDER_HISTORY_TEXT:
            self._history_status_message = None
        self._extensions.end_interaction_sessions()
        self._flush_held_history_merge()
        if (
            self._load_state.phase in _DEACTIVATE_RELOAD_PHASES
            or self._load_state.draw_held
        ):
            self._pending_full_reload = True
            if (
                current is not None
                and current.history_start is not None
                and self._pending_refresh_history_start is None
            ):
                self._pending_refresh_history_start = (
                    current.symbol, current.history_start,
                )
        if self._chart_load_timer.isActive():
            self._chart_load_timer.stop()
        if self._history_refresh_timer.isActive():
            self._history_refresh_timer.stop()
        if self._older_history_check_timer.isActive():
            self._older_history_check_timer.stop()
        self._hide_carried_overlay()
        self._extensions.stop()
        if self._chart._older_history_timer.isActive():
            self._chart._older_history_timer.stop()

    def activate(self) -> None:
        if self._active or self._load_state.stopping or self._services.is_closing():
            return
        self._active = True
        target_symbol = self.wanted_symbol
        symbol_changed = (
            self._wanted_symbol is not None
            and self._wanted_symbol != self._state.symbol
        )
        current = self._load_state.current_request
        connection_changed = (
            target_symbol is not None
            and current is not None
            and self._route_for_symbol(target_symbol).connection != current.connection
        )
        if target_symbol is not None and (
            symbol_changed or connection_changed or self._pending_full_reload
        ):
            carried_date = (
                None if symbol_changed else self._load_state.carried_go_to_date
            )
            refresh_start = self._pending_refresh_history_start
            history_start = (
                refresh_start[1]
                if refresh_start is not None and refresh_start[0] == target_symbol
                else None
            )
            self._wanted_symbol = None
            self._state.symbol = target_symbol
            self._pending_full_reload = False
            self._pending_refresh_history_start = None
            self._pending_bars_reload = False
            self._pending_drawings_reload = False
            self._pending_events_refresh = False
            self._pending_basis_check = False
            self._load(
                history_start,
                carried_date=carried_date,
                quote_refreshed=True,
                dedupe_warnings=True,
            )
            if carried_date is not None and self._load_state.awaiting_first_draw:
                self._start_go_to_date(carried_date, carried=True)
            return

        self._wanted_symbol = None
        self._pending_refresh_history_start = None
        bars_reload = self._pending_bars_reload
        drawings_reload = self._pending_drawings_reload
        events_refresh = self._pending_events_refresh
        basis_check = self._pending_basis_check
        self._pending_bars_reload = False
        self._pending_drawings_reload = False
        self._pending_events_refresh = False
        self._pending_basis_check = False

        if drawings_reload and self._state.symbol is not None:
            self._extension_store.load_for_symbol(self._state.symbol)
        if bars_reload:
            self._reload_extensions(draw_bars=True, preserve_view=True)
        elif drawings_reload:
            self._reload_extensions(draw_bars=False, preserve_view=True)
        if events_refresh:
            self._extensions.refresh_chart_event_markers()
        if basis_check and self._state.symbol is not None:
            route = self._route_for_symbol(self._state.symbol)
            self._resolve_basis_changes(route, self._state.symbol)
        if (
            self._active
            and not self._load_state.stopping
            and not self._services.is_closing()
            and not self._load_state.awaiting_first_draw
            and self._load_state.pending_request is None
        ):
            self._live_refresh_due = True
            self._check_older_history()

    def reload_bars(self) -> None:
        if not self._active:
            self._pending_bars_reload = True
            return
        self._reload_extensions()

    def reload_drawings(self, symbol: str) -> None:
        if (
            self._load_state.stopping
            or self._state.symbol != symbol
            or self._load_state.awaiting_first_draw
            or self._load_state.draw_held
            or self._current_series is None
        ):
            return
        self._pending_drawings_reload = True
        if self._active:
            self._flush_held_history_merge()

    def reload_for_symbol_refresh(
        self, history_start: datetime,
    ) -> ChartLoadRequest | None:
        self._load(history_start, quote_refreshed=False, dedupe_warnings=True)
        return self._load_state.current_request

    def flag_symbol_refresh(self, symbol: str, history_start: datetime) -> None:
        self._pending_full_reload = True
        self._pending_refresh_history_start = (symbol, history_start)

    def flag_full_reload(self) -> None:
        self._pending_full_reload = True

    def reload_after_basis_change(self) -> None:
        self._load(quote_refreshed=False, dedupe_warnings=True)

    def on_route_committed(
        self, cache_namespace: str, *, quote_refreshed: bool = False,
    ) -> None:
        self._extension_runtime.set_cache_namespace(cache_namespace)
        if not self._active:
            self._pending_full_reload = True
            return
        self._load(quote_refreshed=quote_refreshed, dedupe_warnings=True)

    def refresh_event_markers(self) -> None:
        if not self._active:
            self._pending_events_refresh = True
            return
        self._extensions.refresh_chart_event_markers()

    def handle_extensions_turned_off(self, names: frozenset[str]) -> None:
        self._extensions.on_extensions_turned_off(names)

    def has_pending_load_for(self, cache_namespace: str, symbol: str) -> bool:
        pending = self._load_state.pending_request
        return pending is not None and (
            pending.cache_namespace, pending.symbol,
        ) == (cache_namespace, symbol)

    def mark_live_refresh_due(self) -> None:
        if self._active and not self._load_state.stopping:
            self._live_refresh_due = True

    def dispatch_pending_if_ready(self) -> None:
        if (
            self._active
            and not self._load_state.stopping
            and not self._chart_load_timer.isActive()
        ):
            self._dispatch_pending_chart_load()

    def schedule_older_history_check(self) -> None:
        if self._active and not self._load_state.stopping:
            self._older_history_check_timer.start()

    def persistent_status_text(self) -> str:
        return self._chart_status_text(
            self._history_status_message or self._bar_correction_notice
        )

    def apply_colors(self, colors: ChartColors) -> None:
        self._chart.set_colors(colors)

    def apply_chart_settings(
        self, *, show_last_price: bool, chart_time: ChartTimeMode,
    ) -> None:
        self._chart.plot_manager.set_last_price_visible(show_last_price)
        self._chart.plot_manager.set_chart_time(chart_time)

    def reset_viewport(self) -> None:
        self._chart.reset_viewport()

    def go_to_date(self) -> None:
        self._on_go_to_date_requested()

    def cancel_interaction(self) -> None:
        self._chart.cancel_interaction()

    def stop(self) -> None:
        self._load_state.stop()
        self._live_refresh_due = False
        self._hide_carried_overlay()
        self._extensions.stop()
        if self._chart_load_timer.isActive():
            self._chart_load_timer.stop()
        self._history_refresh_timer.stop()
        self._older_history_check_timer.stop()

    # ------------------------------------------------------------------
    # Internal helpers & chart notices
    # ------------------------------------------------------------------

    def _flag_drawings_reload(self) -> None:
        self._pending_drawings_reload = True

    def _on_store_mutated(self, symbol: str) -> None:
        self._services.store_mutated(self, symbol)

    def _route_for_symbol(self, symbol: str) -> DataRoute:
        return self._services.route_for_symbol(symbol)

    def _set_data_source(self, name: str, status: SourceStatus) -> None:
        self._data_source_name = name
        self._data_source_status = status
        self._services.status_changed(self)

    def _clear_chart_status_messages(self) -> None:
        self._extension_notice = None
        self._history_status_message = None
        self._bar_correction_notice = None
        self._services.status_changed(self)

    @property
    def _current_series(self) -> OHLCVSeries | None:
        return self._load_state.displayed_series

    def _interactive_series(self) -> OHLCVSeries | None:
        """Displayed series chart input resolves against; None while a load replaces it."""
        return self._load_state.interactive_series

    def _on_chart_symbol_entry(self, first_character: str) -> bool:
        if not self._active or self._services.is_closing() or self._extensions.interacting:
            return False
        self._services.begin_chart_entry(first_character)
        return True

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
        quote_refreshed: bool = False,
        dedupe_warnings: bool = True,
    ) -> None:
        """
        Kick off a background fetch for the current symbol and timeframe.
        Clears the chart immediately so the user sees a clean slate while
        loading, rather than stale data from the previous symbol.
        """
        if not self._active or self._load_state.stopping or self._state.symbol is None:
            return
        requested_at = self._services.monotonic()
        self._live_refresh_failing = False
        self._live_refresh_due = False
        self._pending_drawings_reload = False
        self._dedupe_warnings = dedupe_warnings

        self._extensions.end_interaction_sessions()
        route = self._route_for_symbol(self._state.symbol)
        hours = route.aggregator.trading_hours(self._state.symbol)
        allow_stock_timeframes = hours is None or hours.stock_session
        self._allow_stock_timeframes = allow_stock_timeframes
        if not allow_stock_timeframes and self._state.timeframe in STOCK_ONLY_TIMEFRAMES:
            self._state.timeframe = _STOCK_TIMEFRAME_FALLBACK
            history_start = None
        earliest_display_start = (
            history_policy.carried_display_start(carried_date, self._state.timeframe, hours)
            if carried_date is not None
            else None
        )
        previous_request = self._load_state.current_request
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
        self._extension_notice = None
        self._history_status_message = None
        self._bar_correction_notice = None
        self._data_source_name = route.display_name
        self._data_source_status = "pending"
        self._services.timeframe_shown(self)
        self._services.status_changed(self)

        self._services.task_pool.cancel_owner(self)
        self._record_load_step(request, "load requested")
        self._quote_refreshed_generation = (
            request.generation if quote_refreshed else None
        )
        if previous_request is not None:
            self._services.drop_refresh_reload(previous_request.generation)
        self._extension_runtime.set_older_history_may_arrive(True)
        self._history_refresh_timer.stop()
        self._older_history_check_timer.stop()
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
        hours = self._route_for_symbol(symbol).aggregator.trading_hours(symbol)
        return ChartLoadRequest(
            generation=self._load_state.next_generation(),
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
            requested_at=requested_at or self._services.monotonic(),
            lookback_bars=self._extensions.lookback_bars_for(symbol, timeframe, hours),
            history_start=history_start,
            earliest_display_start=earliest_display_start,
        )

    def _dispatch_pending_chart_load(self) -> None:
        if not self._active:
            return
        request = self._load_state.pending_request
        if (
            self._load_state.stopping
            or request is None
            or self._services.task_pool.at_capacity
            or self._services.is_symbol_refresh_pending(
                request.cache_namespace, request.symbol,
            )
            or self._services.task_pool.older_running_for_symbol(
                request.cache_namespace, request.symbol,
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
                self._services.end_refresh_reload(request, True)
                self._on_fetch_error(
                    "The data source changed before the chart load started."
                )
            return

        self._record_load_step(request, "dispatched")
        cancellation_event = threading.Event()
        worker = FetchWorker(
            db_path=self._services.db_path,
            aggregator=route.aggregator,
            request=request,
            cancellation_event=cancellation_event,
            load_timing=self._services.get_load_timing(),
            registry=self._services.registry,
            clock=self._services.clock,
            cache_factory=self._services.cache_factory,
        )
        worker.cached_ready.connect(self._on_chart_cached_ready)
        worker.recent_ready.connect(self._on_chart_recent_ready)
        worker.history_progress.connect(self._on_chart_history_progress)
        worker.finished.connect(self._on_chart_fetch_done)
        worker.error.connect(self._on_chart_fetch_error)
        self._services.task_pool.launch(self, request, worker, cancellation_event)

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
        self._data_source_name = route.display_name
        self._data_source_status = source_status
        self._history_status_message = (
            None if history_complete else _LOADING_OLDER_HISTORY_TEXT
        )
        self._services.status_changed(self)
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
            self._set_data_source(route.display_name, source_status)
            self._update_bar_correction_notice(series)
            self._clear_history_status_message()
        if settle:
            route = self._route_for_symbol(series.symbol)
            self._resolve_basis_changes(route, series.symbol)
        if not held:
            self._resolve_pending_go_to_date()
        if settle and self._active:
            self.schedule_older_history_check()
        return not held

    def _show_carried_overlay(self) -> None:
        if (
            not self._active
            or not self._load_state.draw_held
            or self._services.is_closing()
            or self._load_state.stopping
        ):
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
        if not self._active:
            return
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
        if not self._active:
            return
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
        if not self._active:
            return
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
        if not self._active:
            return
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
        if not self._active or self._history_refresh_timer.isActive():
            return
        elapsed_ms = (self._services.monotonic() - self._last_history_refresh) * 1000
        self._history_refresh_timer.start(
            max(0, int(_HISTORY_REFRESH_INTERVAL_MS - elapsed_ms))
        )

    def _refresh_partial_history(self) -> None:
        if not self._active:
            return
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
        bars = self._services.cache.get_bars(
            request.cache_namespace,
            request.symbol,
            request.timeframe,
            start_ms,
            datetime_to_ms(displayed.bars[-1].timestamp),
        )
        if len(bars) <= len(displayed.bars):
            return
        self._last_history_refresh = self._services.monotonic()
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
        if not self._active:
            return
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
        self._services.end_refresh_reload(request, False)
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
        if not self._active:
            return
        action = self._load_state.failed(
            request,
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
        )
        if action is FailAction.IGNORE:
            return
        self._record_load_step(request, "error delivered")
        self._services.end_refresh_reload(request, True)
        if action is FailAction.LOAD_ERROR:
            self._hide_carried_overlay()
            self._on_fetch_error(message)
            return
        if not self._release_held_draw(source_status="error"):
            route = self._route_for_symbol(request.symbol)
            self._set_data_source(route.display_name, "error")
        if action is FailAction.CACHED_ERROR:
            self._history_status_message = (
                f"{request.symbol} {request.timeframe.value}: showing cached bars. "
                f"The refresh failed: {message}"
            )
            self._services.status_changed(self)
            self._resolve_pending_go_to_date()
            return
        self._history_status_message = (
            f"Older history could not be loaded: {message} "
            "It will be retried on the next load."
        )
        self._services.status_changed(self)
        self._fail_pending_go_to_date()

    def _flush_held_history_merge(self) -> None:
        if self._extensions.interacting:
            return
        drawings_reload = (
            self._active
            and self._pending_drawings_reload
            and self._state.symbol is not None
            and not self._load_state.awaiting_first_draw
            and not self._load_state.draw_held
            and self._current_series is not None
        )
        if drawings_reload:
            self._pending_drawings_reload = False
            assert self._state.symbol is not None
            self._extension_store.load_for_symbol(self._state.symbol)
        if self._load_state.take_held_extension_reload() or drawings_reload:
            self._reload_extensions(draw_bars=False, preserve_view=True)
        if self._active and self._load_state.take_deferred_history_refresh():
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
        self._services.get_load_timing().record(
            request.generation,
            request.symbol,
            request.timeframe.value,
            step,
            request.requested_at,
        )

    def _record_render_steps(self, request: ChartLoadRequest) -> None:
        if not self._services.get_load_timing().enabled:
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
            self._data_source_name = route.display_name
            self._data_source_status = source_status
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
        self._history_status_message = None
        self._services.status_changed(self)

    def _draw_initial_series(
        self,
        series: OHLCVSeries,
        *,
        history_complete: bool,
        source_status: SourceStatus,
    ) -> DataRoute:
        self._extensions.switch_symbol_state(series.symbol)
        route = self._route_for_symbol(series.symbol)
        self._set_data_source(route.display_name, source_status)
        self._extension_runtime.set_cache_namespace(route.cache_namespace)
        self._pending_drawings_reload = False
        self._extension_store.load_for_symbol(series.symbol)
        self._render(series, history_complete)
        self._update_bar_correction_notice(series)
        if history_complete:
            self._clear_history_status_message()
        else:
            self._history_status_message = _LOADING_OLDER_HISTORY_TEXT
            self._services.status_changed(self)
        self._services.series_drawn(self, series.symbol)
        request = self._load_state.current_request
        if (
            request is None
            or self._quote_refreshed_generation != request.generation
        ):
            if request is not None:
                self._quote_refreshed_generation = request.generation
            self._services.request_level1_refresh()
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
            daily_bars = self._services.cache.get_bars(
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
        return self._services.local_today() if center is None else center

    def _on_go_to_date_requested(self) -> None:
        if not self._active or self._services.is_closing() or self._load_state.stopping:
            return
        chosen = self._services.ask_go_to_date(self, self._default_go_to_date())
        if chosen is None or self._services.is_closing() or self._load_state.stopping:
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
            self._services.show_transient(
                self,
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
        if not self._active:
            return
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

    def _on_older_history_wanted(self, bars_wanted: int) -> None:
        if not self._active:
            return
        if (
            self._load_state.can_refresh_partial_history()
            and self._price_view_exposes_left_gap()
        ):
            self._schedule_history_refresh()
            return
        current = self._load_state.current_request
        if current is None:
            return
        settled = self._load_state.settled_for_older_history(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(current.symbol).connection,
            task_running_for_symbol=self._services.task_pool.has_task_for_symbol(
                current.cache_namespace, current.symbol,
            ),
            symbol_refresh_pending=self._services.is_symbol_refresh_pending(
                current.cache_namespace, current.symbol,
            ),
        )
        if settled is None:
            return
        request, series = settled
        route = self._route_for_symbol(request.symbol)
        cancellation_event = threading.Event()
        worker = OlderHistoryWorker(
            self._services.db_path,
            route.aggregator,
            request,
            series.bars[0].timestamp,
            series.bars[-1].timestamp,
            bars_wanted,
            cancellation_event,
            registry=self._services.registry,
            clock=self._services.clock,
            cache_factory=self._services.cache_factory,
        )
        worker.history_progress.connect(self._on_older_history_progress)
        worker.finished.connect(self._on_older_history_done)
        worker.error.connect(self._on_older_history_error)
        self._history_status_message = _LOADING_OLDER_HISTORY_TEXT
        self._services.status_changed(self)
        self._services.task_pool.launch(self, request, worker, cancellation_event, older=True)

    def _settled_chart(
        self, *, ignore_other_owners: bool = False,
    ) -> tuple[ChartLoadRequest, OHLCVSeries] | None:
        request = self._load_state.current_request
        if request is None:
            return None
        task_running = (
            self._services.task_pool.has_task_for_owner(
                self, request.cache_namespace, request.symbol,
            )
            if ignore_other_owners
            else self._services.task_pool.has_task_for_symbol(
                request.cache_namespace, request.symbol,
            )
        )
        return self._load_state.settled_for_live_refresh(
            symbol=self._state.symbol,
            timeframe=self._state.timeframe,
            connection=self._route_for_symbol(request.symbol).connection,
            task_running_for_symbol=task_running,
            symbol_refresh_pending=self._services.is_symbol_refresh_pending(
                request.cache_namespace, request.symbol,
            ),
        )

    def refresh_live_bars(self) -> None:
        if not self._active or self._extensions.interacting:
            self._live_refresh_due = False
            return
        settled = self._settled_chart(ignore_other_owners=True)
        if settled is None:
            self._live_refresh_due = False
            return
        request, series = settled
        route = self._route_for_symbol(request.symbol)
        endpoint = route.aggregator.latest_history_end(
            request.timeframe,
            self._services.clock(),
        )
        if not history_policy.live_refresh_due(series.hours, endpoint):
            self._live_refresh_due = False
            return
        if self._services.task_pool.has_task_for_symbol(
            request.cache_namespace, request.symbol, excluding=self,
        ):
            return
        self._live_refresh_due = False
        cancellation_event = threading.Event()
        worker = LiveRefreshWorker(
            self._services.db_path,
            route.aggregator,
            request,
            series,
            cancellation_event,
            log_errors=not self._live_refresh_failing,
            registry=self._services.registry,
            clock=self._services.clock,
            cache_factory=self._services.cache_factory,
        )
        worker.finished.connect(self._on_live_refresh_done)
        worker.error.connect(self._on_live_refresh_error)
        self._services.task_pool.launch(self, request, worker, cancellation_event)

    def _on_live_refresh_done(
        self,
        request: ChartLoadRequest,
        displayed: OHLCVSeries,
        series: OHLCVSeries | None,
    ) -> None:
        if not self._active:
            return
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
                self._set_data_source(route.display_name, "connected")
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
            self._set_data_source(route.display_name, "connected")
            if recovered:
                self._clear_history_status_message()
                self._resolve_basis_changes(route, series.symbol)
                self.schedule_older_history_check()
            return
        self._apply_history_merge(series, live=True)

    def _on_live_refresh_error(
        self, request: ChartLoadRequest, displayed: OHLCVSeries,
    ) -> None:
        if not self._active:
            return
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
        self._set_data_source(route.display_name, "error")

    def _on_older_history_done(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries | None,
        outcome: str,
    ) -> None:
        if not self._active:
            return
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
        if not self._active:
            return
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
        self._services.show_transient(self, message, _OLDER_HISTORY_ERROR_MS)

    def _resolve_basis_changes(self, route: DataRoute, symbol: str) -> None:
        if not self._active:
            self._pending_basis_check = True
            return
        self._services.resolve_basis(self, route, symbol)

    def _on_fetch_error(self, message: str) -> None:
        if self._state.symbol is not None:
            route = self._route_for_symbol(self._state.symbol)
            self._set_data_source(route.display_name, "error")
        self._services.warn(self, "Load Error", message)

    # ------------------------------------------------------------------
    # Rendering & status notices
    # ------------------------------------------------------------------

    def _render(self, series: OHLCVSeries, history_complete: bool = True) -> None:
        if not series.bars:
            self._services.warn(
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
            now = self._services.clock()
            route = self._route_for_symbol(self._state.symbol)
            hours = route.aggregator.trading_hours(self._state.symbol)
            history_end = history_policy.history_end(
                self._state.timeframe, route.aggregator, now,
            )
            history_start = history_policy.display_history_start(
                self._services.cache,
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
            bars = self._services.cache.get_bars(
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
        if self._active and self._earlier_pending_history_ms() is not None:
            self.schedule_older_history_check()

    def _update_bar_correction_notice(self, series: OHLCVSeries) -> None:
        conflict_count = 0
        if series.bars:
            route = self._route_for_symbol(series.symbol)
            conflict_count = self._services.cache.count_bar_correction_conflicts(
                route.cache_namespace,
                series.symbol,
                series.timeframe,
                datetime_to_ms(series.bars[0].timestamp),
                datetime_to_ms(series.bars[-1].timestamp),
            )
        if conflict_count == 0:
            self._bar_correction_notice = None
            self._services.status_changed(self)
            return
        noun = "bar correction" if conflict_count == 1 else "bar corrections"
        verb = "needs" if conflict_count == 1 else "need"
        self._bar_correction_notice = (
            f"{conflict_count} {noun} {verb} review in Settings > Data Quality."
        )
        self._services.status_changed(self)

    def _chart_status_text(self, message: str | None = None) -> str:
        return " ".join(text for text in (self._extension_notice, message) if text)

    def _update_extension_notice(
        self, render_passes: list[ChartExtensionRenderPass],
    ) -> None:
        notices = [
            render_pass.render.notice
            for render_pass in render_passes
            if render_pass.render.notice and not is_disabled(render_pass.state.name)
        ]
        self._extension_notice = " ".join(notices) or None
        self._services.status_changed(self)
