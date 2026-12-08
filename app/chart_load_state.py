"""
app/chart_load_state.py

Qt-free state machine for the chart-load, partial-backfill, older-history,
and live-refresh lifecycle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

from data.models import OHLCVSeries, Timeframe
from data.provider.config import ProviderConnection


@dataclass(frozen=True)
class ChartLoadRequest:
    generation: int
    symbol: str
    timeframe: Timeframe
    connection: ProviderConnection
    # time.monotonic() at the user action; only for the opt-in timing log.
    requested_at: float = field(default=0.0, compare=False)
    # Longest history lookback (chart bars) among the chart's extensions;
    # widens the first fetch of a two-phase load.
    lookback_bars: int = field(default=0, compare=False)
    # History start a symbol refresh rewound this chart's timeframe to; None
    # reads the clock.
    history_start: datetime | None = None
    # Earlier display floor for a carried timeframe-switch date; lowers only
    # display_history_start's lookback cutoff when cache coverage reaches it.
    earliest_display_start: datetime | None = field(default=None, compare=False)

    @property
    def cache_namespace(self) -> str:
        return self.connection.cache_namespace


class ChartLoadPhase(Enum):
    IDLE = "idle"
    QUEUED = "queued"
    LOADING = "loading"
    CACHED = "cached"
    PARTIAL = "partial"
    PARTIAL_FAILED = "partial_failed"
    STALE = "stale"
    SETTLED = "settled"
    FAILED = "failed"


class FinishAction(Enum):
    IGNORE = "ignore"
    DRAW = "draw"
    REDRAW = "redraw"
    EMPTY = "empty"
    UNCHANGED = "unchanged"
    MERGE = "merge"
    HOLD_MERGE = "hold_merge"


class FailAction(Enum):
    IGNORE = "ignore"
    LOAD_ERROR = "load_error"
    PARTIAL_ERROR = "partial_error"
    CACHED_ERROR = "cached_error"


class OlderDoneAction(Enum):
    IGNORE = "ignore"
    RESET = "reset"
    NO_SERIES = "no_series"
    HELD = "held"
    MERGE = "merge"


@dataclass(frozen=True)
class HeldMerge:
    request: ChartLoadRequest
    series: OHLCVSeries
    live: bool = False


@dataclass(frozen=True)
class GoToDateTarget:
    date: date
    target_ms: int
    carried: bool = False


class ChartLoadState:
    """Single source of truth for the chart-load lifecycle."""

    def __init__(
        self,
        next_generation: Callable[[], int] | None = None,
    ) -> None:
        self._phase = ChartLoadPhase.IDLE
        self._generation = 0
        self._next_generation = next_generation
        self._current_request: ChartLoadRequest | None = None
        self._pending_request: ChartLoadRequest | None = None
        self._displayed_series: OHLCVSeries | None = None
        self._displayed_history_complete = True
        self._stopping = False
        self._history_progress_ms: int | None = None
        self._history_refresh_deferred = False
        self._extension_reload_held = False
        self._held_history_merge: HeldMerge | None = None
        self._held_older_merge: HeldMerge | None = None
        self._older_history_stopped: ChartLoadRequest | None = None
        self._older_history_exhausted: ChartLoadRequest | None = None
        self._go_to_date_target: GoToDateTarget | None = None
        self._draw_held = False

    @property
    def phase(self) -> ChartLoadPhase:
        return self._phase

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def current_request(self) -> ChartLoadRequest | None:
        return self._current_request

    @property
    def pending_request(self) -> ChartLoadRequest | None:
        return self._pending_request

    @property
    def displayed_series(self) -> OHLCVSeries | None:
        return self._displayed_series

    @property
    def stopping(self) -> bool:
        return self._stopping

    @property
    def history_progress_ms(self) -> int | None:
        return self._history_progress_ms

    @property
    def history_refresh_deferred(self) -> bool:
        return self._history_refresh_deferred

    @property
    def held_history_merge(self) -> HeldMerge | None:
        return self._held_history_merge

    @property
    def held_older_merge(self) -> HeldMerge | None:
        return self._held_older_merge

    @property
    def older_history_stopped(self) -> ChartLoadRequest | None:
        return self._older_history_stopped

    @property
    def older_history_exhausted(self) -> ChartLoadRequest | None:
        return self._older_history_exhausted

    @property
    def go_to_date_target(self) -> GoToDateTarget | None:
        return self._go_to_date_target

    @property
    def carried_go_to_date(self) -> date | None:
        target = self._go_to_date_target
        if target is None or not target.carried:
            return None
        return target.date

    @property
    def awaiting_first_draw(self) -> bool:
        return self._phase in (
            ChartLoadPhase.QUEUED,
            ChartLoadPhase.LOADING,
            ChartLoadPhase.FAILED,
        )

    @property
    def draw_held(self) -> bool:
        return self._draw_held

    @property
    def interactive_series(self) -> OHLCVSeries | None:
        return (
            None
            if self.awaiting_first_draw or self._draw_held
            else self._displayed_series
        )

    @property
    def displayed_history_complete(self) -> bool:
        return self._displayed_history_complete

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_terminal(self, request: ChartLoadRequest) -> bool:
        return self._current_request == request and (
            self._phase
            in (
                ChartLoadPhase.SETTLED,
                ChartLoadPhase.FAILED,
                ChartLoadPhase.PARTIAL_FAILED,
                ChartLoadPhase.STALE,
            )
            or (
                self._phase in (ChartLoadPhase.PARTIAL, ChartLoadPhase.CACHED)
                and self._held_history_merge is not None
            )
        )

    def is_current_request(
        self,
        request: ChartLoadRequest,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        return (
            not self._stopping
            and self._current_request == request
            and self._phase
            in (
                ChartLoadPhase.QUEUED,
                ChartLoadPhase.LOADING,
                ChartLoadPhase.CACHED,
                ChartLoadPhase.PARTIAL,
            )
            and self._held_history_merge is None
            and symbol == request.symbol
            and timeframe == request.timeframe
            and connection == request.connection
        )

    def is_partial_request(self, request: ChartLoadRequest | None) -> bool:
        return (
            request is not None
            and self._phase is ChartLoadPhase.PARTIAL
            and self._current_request == request
        )

    def older_history_is_stopped(self) -> bool:
        return (
            self._current_request is not None
            and self._older_history_stopped == self._current_request
        )

    def older_history_is_exhausted(self) -> bool:
        return (
            self._current_request is not None
            and self._older_history_exhausted == self._current_request
        )

    def can_refresh_partial_history(self) -> bool:
        return (
            not self._stopping
            and self._phase is ChartLoadPhase.PARTIAL
            and self._held_history_merge is None
            and self._history_progress_ms is not None
        )

    def partial_refresh_target(
        self,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection | None,
    ) -> tuple[ChartLoadRequest, int, OHLCVSeries] | None:
        request = self._current_request
        start_ms = self._history_progress_ms
        displayed = self._displayed_series
        if (
            request is None
            or self._phase is not ChartLoadPhase.PARTIAL
            or start_ms is None
            or displayed is None
            or not displayed.bars
            or connection is None
            or not self.is_current_request(
                request,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
        ):
            return None
        return request, start_ms, displayed

    def _settled_state_matches(
        self,
        request: ChartLoadRequest,
        *,
        allow_stale: bool,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        phases = (
            (ChartLoadPhase.SETTLED, ChartLoadPhase.STALE)
            if allow_stale
            else (ChartLoadPhase.SETTLED,)
        )
        return (
            not self._stopping
            and self._phase in phases
            and request == self._current_request
            and symbol == request.symbol
            and timeframe == request.timeframe
            and connection == request.connection
            and self._displayed_series is not None
            and self._held_history_merge is None
            and self._held_older_merge is None
        )

    def older_result_applies(
        self,
        request: ChartLoadRequest,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        return self._settled_state_matches(
            request,
            allow_stale=False,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        )

    def live_result_applies(
        self,
        request: ChartLoadRequest,
        displayed: OHLCVSeries,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        return (
            self._settled_state_matches(
                request,
                allow_stale=True,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
            and self._displayed_series is displayed
        )

    def _settled_pair(
        self,
        *,
        allow_stale: bool,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection | None,
        task_running_for_symbol: bool,
        symbol_refresh_pending: bool = False,
    ) -> tuple[ChartLoadRequest, OHLCVSeries] | None:
        request = self._current_request
        series = self._displayed_series
        if (
            request is None
            or series is None
            or not series.bars
            or series.symbol != request.symbol
            or series.timeframe != request.timeframe
            or self._pending_request is not None
            or task_running_for_symbol
            or symbol_refresh_pending
            or connection is None
            or not self._settled_state_matches(
                request,
                allow_stale=allow_stale,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
        ):
            return None
        return request, series

    def settled_for_live_refresh(
        self,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection | None,
        task_running_for_symbol: bool,
        symbol_refresh_pending: bool = False,
    ) -> tuple[ChartLoadRequest, OHLCVSeries] | None:
        if self._draw_held:
            return None
        return self._settled_pair(
            allow_stale=True,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
            task_running_for_symbol=task_running_for_symbol,
            symbol_refresh_pending=symbol_refresh_pending,
        )

    def settled_for_older_history(
        self,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection | None,
        task_running_for_symbol: bool,
        symbol_refresh_pending: bool = False,
    ) -> tuple[ChartLoadRequest, OHLCVSeries] | None:
        settled = self._settled_pair(
            allow_stale=False,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
            task_running_for_symbol=task_running_for_symbol,
            symbol_refresh_pending=symbol_refresh_pending,
        )
        if settled is None or self.older_history_is_stopped():
            return None
        return settled

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def next_generation(self) -> int:
        if self._next_generation is None:
            self._generation += 1
            return self._generation
        generation = self._next_generation()
        if generation > self._generation:
            self._generation = generation
        return generation

    def requested(self, request: ChartLoadRequest) -> bool:
        if self._stopping:
            return False
        if request.generation > self._generation:
            self._generation = request.generation
        self._phase = ChartLoadPhase.QUEUED
        self._current_request = request
        self._pending_request = request
        self._held_history_merge = None
        self._held_older_merge = None
        self._go_to_date_target = None
        self._draw_held = False
        self._history_progress_ms = None
        self._history_refresh_deferred = False
        self._extension_reload_held = False
        self._older_history_stopped = None
        self._older_history_exhausted = None
        return True

    def dispatched(self) -> ChartLoadRequest | None:
        if (
            self._stopping
            or self._phase is not ChartLoadPhase.QUEUED
            or self._pending_request is None
        ):
            return None
        request = self._pending_request
        self._pending_request = None
        self._phase = ChartLoadPhase.LOADING
        return request

    def cached_shown(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        if (
            self._phase not in (ChartLoadPhase.QUEUED, ChartLoadPhase.LOADING)
            or not self.is_current_request(
                request,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
        ):
            return False
        self._phase = ChartLoadPhase.CACHED
        self._pending_request = None
        self._displayed_series = series
        self._displayed_history_complete = True
        return True

    def recent_shown(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        if not self.is_current_request(
            request,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        ):
            return False
        self._phase = ChartLoadPhase.PARTIAL
        self._pending_request = None
        self._displayed_series = series
        self._displayed_history_complete = False
        return True

    def history_progress(
        self,
        request: ChartLoadRequest,
        earliest_ms: int,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        if (
            not self.is_partial_request(request)
            or not self.is_current_request(
                request,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
        ):
            return False
        self._history_progress_ms = earliest_ms
        return True

    def defer_history_refresh(self) -> None:
        if self._phase is ChartLoadPhase.PARTIAL and not self._stopping:
            self._history_refresh_deferred = True

    def take_deferred_history_refresh(self) -> bool:
        if not self._history_refresh_deferred:
            return False
        self._history_refresh_deferred = False
        return True

    def hold_extension_reload(self) -> None:
        if not self._stopping:
            self._extension_reload_held = True

    def take_held_extension_reload(self) -> bool:
        held = self._extension_reload_held
        self._extension_reload_held = False
        return held

    def finished(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
        live: bool = False,
        interacting: bool = False,
        references_changed: bool = False,
    ) -> FinishAction:
        if not self.is_current_request(
            request,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        ):
            return FinishAction.IGNORE
        if self._phase is ChartLoadPhase.PARTIAL:
            self._held_history_merge = HeldMerge(request, series, live=live)
            return FinishAction.HOLD_MERGE
        if self._phase is ChartLoadPhase.CACHED:
            displayed = self._displayed_series
            if not series.bars:
                self._phase = ChartLoadPhase.SETTLED
                self._pending_request = None
                self._history_progress_ms = None
                self._history_refresh_deferred = False
                return FinishAction.EMPTY
            if (
                displayed is None
                or not displayed.bars
                or series.bars[0] != displayed.bars[0]
            ):
                self._phase = ChartLoadPhase.SETTLED
                self._pending_request = None
                self._history_progress_ms = None
                self._history_refresh_deferred = False
                return FinishAction.REDRAW
            if interacting:
                self._held_history_merge = HeldMerge(request, series, live=True)
                return FinishAction.HOLD_MERGE
            self._phase = ChartLoadPhase.SETTLED
            self._pending_request = None
            self._history_progress_ms = None
            self._history_refresh_deferred = False
            if series.bars == displayed.bars and not references_changed:
                return FinishAction.UNCHANGED
            return FinishAction.MERGE
        self._phase = ChartLoadPhase.SETTLED
        self._pending_request = None
        self._history_progress_ms = None
        self._history_refresh_deferred = False
        return FinishAction.DRAW

    def failed(
        self,
        request: ChartLoadRequest,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> FailAction:
        if not self.is_current_request(
            request,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        ):
            return FailAction.IGNORE
        if self._phase is ChartLoadPhase.PARTIAL:
            self._phase = ChartLoadPhase.PARTIAL_FAILED
            self._older_history_stopped = request
            return FailAction.PARTIAL_ERROR
        if self._phase is ChartLoadPhase.CACHED:
            self._phase = ChartLoadPhase.STALE
            self._pending_request = None
            return FailAction.CACHED_ERROR
        self._phase = ChartLoadPhase.FAILED
        self._pending_request = None
        self._go_to_date_target = None
        self._draw_held = False
        return FailAction.LOAD_ERROR

    def pop_held_older_merge(self) -> HeldMerge | None:
        held = self._held_older_merge
        self._held_older_merge = None
        return held

    def pop_held_history_merge(
        self,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection | None,
    ) -> HeldMerge | None:
        held = self._held_history_merge
        if held is None:
            return None
        self._held_history_merge = None
        request = held.request
        if (
            self._stopping
            or self._phase not in (ChartLoadPhase.PARTIAL, ChartLoadPhase.CACHED)
            or request != self._current_request
            or symbol != request.symbol
            or timeframe != request.timeframe
            or connection != request.connection
        ):
            if not self._stopping and request == self._current_request:
                if self._phase is ChartLoadPhase.PARTIAL:
                    self._phase = ChartLoadPhase.PARTIAL_FAILED
                elif self._phase is ChartLoadPhase.CACHED:
                    self._phase = ChartLoadPhase.STALE
            return None
        return held

    def settle_cached_unchanged(self) -> None:
        self._phase = ChartLoadPhase.SETTLED
        self._pending_request = None
        self._history_progress_ms = None
        self._history_refresh_deferred = False

    def recover_from_stale(
        self,
        request: ChartLoadRequest,
        displayed: OHLCVSeries,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        if (
            self._phase is not ChartLoadPhase.STALE
            or not self.live_result_applies(
                request,
                displayed,
                symbol=symbol,
                timeframe=timeframe,
                connection=connection,
            )
        ):
            return False
        self._phase = ChartLoadPhase.SETTLED
        return True

    def history_merged(
        self, series: OHLCVSeries, *, history_complete: bool = True,
    ) -> None:
        self._displayed_series = series
        self._displayed_history_complete = history_complete
        if history_complete:
            self._phase = ChartLoadPhase.SETTLED
            self._history_progress_ms = None
            self._history_refresh_deferred = False
        else:
            self._phase = ChartLoadPhase.PARTIAL

    def display_fetched(
        self, series: OHLCVSeries, *, history_complete: bool = True,
    ) -> None:
        self._displayed_series = series
        self._displayed_history_complete = history_complete
        self._pending_request = None
        if history_complete:
            self._phase = ChartLoadPhase.SETTLED
            self._history_progress_ms = None
            self._history_refresh_deferred = False
        else:
            self._phase = ChartLoadPhase.PARTIAL

    def replace_displayed_series(self, series: OHLCVSeries) -> None:
        self._displayed_series = series

    def older_done(
        self,
        request: ChartLoadRequest,
        series: OHLCVSeries | None,
        *,
        reset: bool = False,
        exhausted: bool = False,
        interacting: bool = False,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
        live: bool = False,
    ) -> OlderDoneAction:
        if not self.older_result_applies(
            request,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        ):
            return OlderDoneAction.IGNORE
        if reset:
            return OlderDoneAction.RESET
        if exhausted:
            self._older_history_stopped = request
            self._older_history_exhausted = request
        if series is None:
            return OlderDoneAction.NO_SERIES
        if interacting:
            self._held_older_merge = HeldMerge(request, series, live=live)
            return OlderDoneAction.HELD
        return OlderDoneAction.MERGE

    def older_failed(
        self,
        request: ChartLoadRequest,
        *,
        symbol: str | None,
        timeframe: Timeframe,
        connection: ProviderConnection,
    ) -> bool:
        if not self.older_result_applies(
            request,
            symbol=symbol,
            timeframe=timeframe,
            connection=connection,
        ):
            return False
        self._older_history_stopped = request
        return True

    def go_to_date_requested(
        self,
        target: date,
        target_ms: int,
        *,
        carried: bool = False,
    ) -> bool:
        if self._stopping:
            return False
        self._go_to_date_target = GoToDateTarget(target, target_ms, carried)
        return True

    def clear_go_to_date(self) -> None:
        self._go_to_date_target = None

    def hold_carried_draw(
        self,
        *,
        earliest_session: date | None,
        waiting_for_full_day: bool = False,
    ) -> bool:
        if (
            self._stopping
            or self._displayed_series is None
            or self._phase
            not in (
                ChartLoadPhase.CACHED,
                ChartLoadPhase.PARTIAL,
                ChartLoadPhase.SETTLED,
            )
            or self.older_history_is_stopped()
        ):
            return False
        target = self._go_to_date_target
        if target is None or not target.carried or earliest_session is None:
            return False
        if not (target.date < earliest_session or waiting_for_full_day):
            return False
        self._draw_held = True
        return True

    def release_draw_hold(self) -> bool:
        if not self._draw_held:
            return False
        self._draw_held = False
        return True

    def stop(self) -> None:
        self._stopping = True
        if self._held_history_merge is not None:
            if self._phase is ChartLoadPhase.PARTIAL:
                self._phase = ChartLoadPhase.PARTIAL_FAILED
            elif self._phase is ChartLoadPhase.CACHED:
                self._phase = ChartLoadPhase.STALE
        self._pending_request = None
        self._held_history_merge = None
        self._held_older_merge = None
        self._go_to_date_target = None
        self._draw_held = False
        self._history_progress_ms = None
        self._history_refresh_deferred = False
        self._extension_reload_held = False
