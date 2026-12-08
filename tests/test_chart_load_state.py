from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from app.chart_load_state import (
    ChartLoadPhase,
    ChartLoadRequest,
    ChartLoadState,
    FailAction,
    FinishAction,
    GoToDateTarget,
    HeldMerge,
    OlderDoneAction,
)
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.config import ProviderConnection

_CONN = ProviderConnection(
    connection_id="alpaca-paper",
    display_name="Alpaca Paper",
    provider_name="alpaca",
    options=(),
    cache_namespace="alpaca:paper",
)
_OTHER_CONN = ProviderConnection(
    connection_id="yahoo",
    display_name="Yahoo Finance",
    provider_name="yfinance",
    options=(),
    cache_namespace="yfinance",
)


def _series(
    symbol: str = "XBI",
    timeframe: Timeframe = Timeframe.MIN5,
    count: int = 5,
    start: datetime | None = None,
) -> OHLCVSeries:
    first = start or datetime(2026, 6, 1, 13, 30, tzinfo=UTC)
    bars = [
        Bar(first + timedelta(minutes=5 * i), 100.0, 101.0, 99.0, 100.5, 1_000)
        for i in range(count)
    ]
    return OHLCVSeries(symbol, timeframe, bars)


def _request(
    state: ChartLoadState,
    symbol: str = "XBI",
    timeframe: Timeframe = Timeframe.MIN5,
    connection: ProviderConnection = _CONN,
) -> ChartLoadRequest:
    return ChartLoadRequest(state.next_generation(), symbol, timeframe, connection)


def _phase(state: ChartLoadState) -> ChartLoadPhase:
    return state.phase


def _reach_phase(
    phase: ChartLoadPhase,
) -> tuple[ChartLoadState, ChartLoadRequest | None, OHLCVSeries]:
    state = ChartLoadState()
    recent = _series(count=3, start=datetime(2026, 6, 1, 14, 0, tzinfo=UTC))
    full = _series(count=6, start=datetime(2026, 6, 1, 13, 30, tzinfo=UTC))
    if phase is ChartLoadPhase.IDLE:
        return state, None, full
    req = _request(state)
    state.requested(req)
    if phase is ChartLoadPhase.QUEUED:
        return state, req, full
    assert state.dispatched() == req
    if phase is ChartLoadPhase.LOADING:
        return state, req, full
    if phase is ChartLoadPhase.FAILED:
        assert state.failed(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is FailAction.LOAD_ERROR
        return state, req, full
    if phase is ChartLoadPhase.SETTLED:
        assert state.finished(
            req, full, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is FinishAction.DRAW
        state.display_fetched(full)
        return state, req, full
    if phase is ChartLoadPhase.CACHED:
        assert state.cached_shown(
            req, full, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        )
        return state, req, full
    if phase is ChartLoadPhase.STALE:
        assert state.cached_shown(
            req, full, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        )
        assert state.failed(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is FailAction.CACHED_ERROR
        return state, req, full
    assert state.recent_shown(
        req, recent, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
    )
    if phase is ChartLoadPhase.PARTIAL:
        return state, req, recent
    assert phase is ChartLoadPhase.PARTIAL_FAILED
    assert state.failed(
        req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
    ) is FailAction.PARTIAL_ERROR
    return state, req, recent


def test_chart_load_state_has_no_qt_chart_or_cache_imports() -> None:
    path = Path(__file__).resolve().parents[1] / "app" / "chart_load_state.py"
    tree = ast.parse(path.read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
    for name in imported:
        assert not name.startswith("PyQt6")
        assert name != "chart" and not name.startswith("chart.")
        assert name != "data.cache" and not name.startswith("data.cache.")


def test_idle_initial_state_invariants() -> None:
    state = ChartLoadState()
    assert state.phase is ChartLoadPhase.IDLE
    assert state.generation == 0
    assert state.current_request is None
    assert state.pending_request is None
    assert state.displayed_series is None
    assert state.interactive_series is None
    assert state.awaiting_first_draw is False
    assert state.displayed_history_complete is True
    assert state.stopping is False
    assert state.held_history_merge is None
    assert state.held_older_merge is None
    assert state.go_to_date_target is None
    assert state.carried_go_to_date is None
    assert state.older_history_is_stopped() is False
    assert state.older_history_is_exhausted() is False
    assert state.can_refresh_partial_history() is False
    assert state.dispatched() is None
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None


def test_single_phase_load_lifecycle_and_settled_queries() -> None:
    state = ChartLoadState()
    req = _request(state)
    assert state.requested(req) is True
    assert state.phase is ChartLoadPhase.QUEUED
    assert state.current_request == req
    assert state.pending_request == req
    assert state.awaiting_first_draw is True
    assert state.interactive_series is None
    assert state.displayed_history_complete is True
    assert state.is_terminal(req) is False
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True

    assert state.dispatched() == req
    assert _phase(state) is ChartLoadPhase.LOADING
    assert state.pending_request is None
    assert state.dispatched() is None
    assert state.awaiting_first_draw is True
    assert state.interactive_series is None
    assert state.displayed_history_complete is True

    series = _series()
    assert state.finished(
        req, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.DRAW
    assert state.displayed_series is None
    state.display_fetched(series)
    assert _phase(state) is ChartLoadPhase.SETTLED
    assert state.displayed_series is series
    assert state.interactive_series is series
    assert state.awaiting_first_draw is False
    assert state.displayed_history_complete is True
    assert state.is_terminal(req) is True
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False

    # Duplicate delivery after settle is ignored.
    assert state.finished(
        req, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.IGNORE
    assert state.failed(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.IGNORE

    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, series)
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, series)
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=True,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=True,
    ) is None
    assert state.settled_for_live_refresh(
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
        task_running_for_symbol=False,
        symbol_refresh_pending=True,
    ) is None
    assert state.live_result_applies(
        req, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.live_result_applies(
        req, _series(), symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False


def test_two_phase_partial_progress_held_merge_and_settle() -> None:
    state = ChartLoadState()
    req = _request(state)
    state.requested(req)
    assert state.dispatched() == req

    recent = _series(count=3, start=datetime(2026, 6, 1, 14, 0, tzinfo=UTC))
    interim = _series(count=4, start=datetime(2026, 6, 1, 13, 55, tzinfo=UTC))
    full = _series(count=6, start=datetime(2026, 6, 1, 13, 30, tzinfo=UTC))

    assert state.recent_shown(
        req, recent, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.phase is ChartLoadPhase.PARTIAL
    assert state.is_partial_request(req) is True
    assert state.is_terminal(req) is False
    assert state.awaiting_first_draw is False
    assert state.interactive_series is recent
    assert state.displayed_history_complete is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None

    assert state.history_progress(
        req, 1_700_000_000_000, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.history_progress_ms == 1_700_000_000_000
    assert state.can_refresh_partial_history() is True
    assert state.partial_refresh_target(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) == (req, 1_700_000_000_000, recent)

    state.defer_history_refresh()
    assert state.history_refresh_deferred is True
    assert state.take_deferred_history_refresh() is True
    assert state.take_deferred_history_refresh() is False

    state.history_merged(interim, history_complete=False)
    assert state.phase is ChartLoadPhase.PARTIAL
    assert state.displayed_series is interim
    assert state.history_progress_ms == 1_700_000_000_000

    # Full history arrives while PARTIAL -> held until flushed.
    assert state.finished(
        req, full, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, live=False,
    ) is FinishAction.HOLD_MERGE
    assert state.phase is ChartLoadPhase.PARTIAL
    assert state.held_history_merge == HeldMerge(req, full, live=False)
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.is_terminal(req) is True
    assert state.can_refresh_partial_history() is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        req, interim, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False

    flushed = state.pop_held_history_merge(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    )
    assert flushed == HeldMerge(req, full, live=False)
    assert state.held_history_merge is None

    state.history_merged(full, history_complete=True)
    assert state.phase is ChartLoadPhase.SETTLED
    assert state.displayed_series is full
    assert state.displayed_history_complete is True
    assert state.history_progress_ms is None
    assert state.history_refresh_deferred is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, full)
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, full)


def test_held_history_merge_preserves_live_flag_and_discards_on_view_mismatch() -> None:
    state, req, _recent = _reach_phase(ChartLoadPhase.PARTIAL)
    assert req is not None
    full = _series(count=6)
    assert state.finished(
        req, full, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, live=True,
    ) is FinishAction.HOLD_MERGE
    assert state.held_history_merge == HeldMerge(req, full, live=True)

    # View changed without a new load: flush discards and does not re-open request.
    assert state.pop_held_history_merge(
        symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is None
    assert state.held_history_merge is None
    assert state.phase is ChartLoadPhase.PARTIAL_FAILED
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False


def test_failed_from_loading_and_from_partial_remain_distinct_and_block_settled() -> None:
    # Seed a previously displayed series, then request a replacement load that fails while LOADING.
    state = ChartLoadState()
    first = _request(state, symbol="SPY")
    state.requested(first)
    prev_series = _series(symbol="SPY")
    state.finished(
        first, prev_series, symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    )
    state.display_fetched(prev_series)

    loading_req = _request(state, symbol="XBI")
    state.requested(loading_req)
    assert state.displayed_series is prev_series
    assert state.interactive_series is None
    assert state.dispatched() == loading_req
    state.go_to_date_requested(date(2026, 5, 1), 1_700_000_000_000)

    assert state.failed(
        loading_req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.LOAD_ERROR
    assert state.phase is ChartLoadPhase.FAILED
    assert state.is_terminal(loading_req) is True
    assert state.awaiting_first_draw is True
    assert state.interactive_series is None
    assert state.displayed_series is prev_series
    assert state.displayed_history_complete is True
    assert state.go_to_date_target is None
    assert state.older_history_is_stopped() is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        loading_req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        loading_req, prev_series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False

    # Now fail while PARTIAL: recent window remains interactive, older history stops.
    partial_req = _request(state, symbol="XBI")
    state.requested(partial_req)
    assert state.dispatched() == partial_req
    recent = _series(symbol="XBI", count=3)
    assert state.recent_shown(
        partial_req, recent, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    state.go_to_date_requested(date(2026, 4, 1), 1_690_000_000_000)

    assert state.failed(
        partial_req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.PARTIAL_ERROR
    assert _phase(state) is ChartLoadPhase.PARTIAL_FAILED
    assert state.is_terminal(partial_req) is True
    assert state.awaiting_first_draw is False
    assert state.interactive_series is recent
    assert state.displayed_history_complete is False
    assert state.older_history_is_stopped() is True
    assert state.older_history_is_exhausted() is False
    # Target kept so the controller can jump to the oldest bar before clearing.
    assert state.go_to_date_target == GoToDateTarget(date(2026, 4, 1), 1_690_000_000_000, False)
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        partial_req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        partial_req, recent, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False


def test_older_done_held_merge_blocks_settled_queries_and_exhausted_only_blocks_older() -> None:
    state, req, full = _reach_phase(ChartLoadPhase.SETTLED)
    assert req is not None
    older = _series(count=10, start=datetime(2026, 6, 1, 13, 0, tzinfo=UTC))

    # Held older merge blocks both settled queries and further older/live results.
    assert state.older_done(
        req,
        older,
        interacting=True,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
    ) is OlderDoneAction.HELD
    assert state.held_older_merge == HeldMerge(req, older, live=False)
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        req, full, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False

    popped = state.pop_held_older_merge()
    assert popped == HeldMerge(req, older, live=False)
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    state.history_merged(older, history_complete=True)
    assert state.displayed_series is older

    # Exhausted with no series stops older history while keeping live refresh enabled.
    assert state.older_done(
        req,
        None,
        exhausted=True,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
    ) is OlderDoneAction.NO_SERIES
    assert state.older_history_is_stopped() is True
    assert state.older_history_is_exhausted() is True
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, older)

    # Reset outcome returns RESET without stopping older history on its own.
    state2, req2, _full2 = _reach_phase(ChartLoadPhase.SETTLED)
    assert req2 is not None
    assert state2.older_done(
        req2, None, reset=True, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is OlderDoneAction.RESET
    assert state2.older_failed(
        req2, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state2.older_history_is_stopped() is True
    assert state2.older_history_is_exhausted() is False
    assert state2.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state2.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req2, _full2)


def test_stale_generations_and_view_mismatches_are_ignored() -> None:
    state = ChartLoadState()
    stale = _request(state, symbol="XBI")
    state.requested(stale)
    current = _request(state, symbol="XBI")
    state.requested(current)
    assert state.dispatched() == current

    series = _series()
    assert state.recent_shown(
        stale, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.finished(
        stale, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.IGNORE
    assert state.failed(
        stale, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.IGNORE
    assert state.history_progress(
        stale, 1000, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False

    # Wrong symbol, timeframe, or connection for the current request is ignored.
    assert state.finished(
        current, series, symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.IGNORE
    assert state.finished(
        current, series, symbol="XBI", timeframe=Timeframe.DAILY, connection=_CONN,
    ) is FinishAction.IGNORE
    assert state.finished(
        current, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_OTHER_CONN,
    ) is FinishAction.IGNORE
    assert state.phase is ChartLoadPhase.LOADING

    # Settle current, then verify stale older/live callbacks are ignored.
    assert state.finished(
        current, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.DRAW
    state.display_fetched(series)
    assert state.older_done(
        stale, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is OlderDoneAction.IGNORE
    assert state.older_failed(
        stale, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        stale, series, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False


@pytest.mark.parametrize("phase", list(ChartLoadPhase))
def test_stop_from_every_phase_clears_transient_state_and_blocks_events(
    phase: ChartLoadPhase,
) -> None:
    state, req, series = _reach_phase(phase)
    state.go_to_date_requested(date(2026, 5, 1), 1_700_000_000_000, carried=True)
    if phase is ChartLoadPhase.PARTIAL and req is not None:
        state.history_progress(
            req, 1_700_000_000_000, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        )
        state.defer_history_refresh()
        state.finished(
            req, _series(count=6), symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        )
    elif phase is ChartLoadPhase.SETTLED and req is not None:
        state.older_done(
            req,
            _series(count=8),
            interacting=True,
            symbol=req.symbol,
            timeframe=req.timeframe,
            connection=req.connection,
        )

    was_terminal = req is not None and state.is_terminal(req)

    state.stop()

    assert state.stopping is True
    if was_terminal and req is not None:
        assert state.is_terminal(req) is True
    assert state.pending_request is None
    assert state.held_history_merge is None
    assert state.held_older_merge is None
    assert state.go_to_date_target is None
    assert state.history_progress_ms is None
    assert state.history_refresh_deferred is False
    assert state.can_refresh_partial_history() is False
    assert state.dispatched() is None
    assert state.go_to_date_requested(date(2026, 5, 2), 1_700_000_000_000) is False

    new_req = _request(state)
    assert state.requested(new_req) is False
    assert state.current_request != new_req

    if req is not None:
        assert state.is_current_request(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.cached_shown(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.recent_shown(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.finished(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is FinishAction.IGNORE
        assert state.failed(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is FailAction.IGNORE
        assert state.recover_from_stale(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.older_result_applies(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.live_result_applies(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
        assert state.older_done(
            req, series, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is OlderDoneAction.IGNORE
        assert state.older_failed(
            req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
        ) is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None


def test_go_to_date_target_cleared_by_requested_and_carried_across_timeframe_switch() -> None:
    state = ChartLoadState()
    req1 = _request(state, symbol="XBI", timeframe=Timeframe.MIN5)
    state.requested(req1)

    target_day = date(2026, 4, 15)
    target_ms = 1_776_259_800_000
    assert state.go_to_date_requested(target_day, target_ms, carried=False) is True
    assert state.go_to_date_target == GoToDateTarget(target_day, target_ms, False)
    assert state.carried_go_to_date is None

    # A new load clears a non-carried target.
    req2 = _request(state, symbol="SPY", timeframe=Timeframe.MIN5)
    state.requested(req2)
    assert state.go_to_date_target is None

    # Carrying across a timeframe switch: read carried_go_to_date, request new load, re-apply.
    assert state.go_to_date_requested(target_day, target_ms, carried=True) is True
    assert state.carried_go_to_date == target_day
    carried = state.carried_go_to_date
    req3 = _request(state, symbol="SPY", timeframe=Timeframe.DAILY)
    state.requested(req3)
    assert state.go_to_date_target is None
    assert carried is not None
    state.go_to_date_requested(carried, target_ms, carried=True)
    assert state.go_to_date_target == GoToDateTarget(target_day, target_ms, True)

    state.clear_go_to_date()
    assert state.go_to_date_target is None


def test_replace_displayed_series_keeps_phase_and_incomplete_status() -> None:
    state, req, recent = _reach_phase(ChartLoadPhase.PARTIAL)
    assert req is not None
    replacement = _request(state, symbol="XBI")
    state.requested(replacement)
    assert state.phase is ChartLoadPhase.QUEUED
    assert state.displayed_series is recent
    assert state.displayed_history_complete is False

    edited = _series(count=3, start=recent.bars[0].timestamp)
    state.replace_displayed_series(edited)
    assert state.displayed_series is edited
    assert state.phase is ChartLoadPhase.QUEUED
    assert state.displayed_history_complete is False
    assert state.interactive_series is None


def test_displayed_history_complete_follows_displayed_series_not_request_phase() -> None:
    # Settled chart -> requested -> dispatched -> failed from LOADING stays complete.
    state, _settled_req, settled = _reach_phase(ChartLoadPhase.SETTLED)
    assert state.displayed_series is settled
    assert state.displayed_history_complete is True

    next_req = _request(state, symbol="SPY")
    assert state.requested(next_req) is True
    assert _phase(state) is ChartLoadPhase.QUEUED
    assert state.displayed_history_complete is True

    assert state.dispatched() == next_req
    assert _phase(state) is ChartLoadPhase.LOADING
    assert state.displayed_history_complete is True

    assert state.failed(
        next_req, symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.LOAD_ERROR
    assert _phase(state) is ChartLoadPhase.FAILED
    assert state.displayed_series is settled
    assert state.displayed_history_complete is True

    # Partial chart -> requested -> dispatched -> failed stays not complete.
    partial_state, _partial_req, recent = _reach_phase(ChartLoadPhase.PARTIAL)
    assert partial_state.displayed_series is recent
    assert partial_state.displayed_history_complete is False

    replacement = _request(partial_state, symbol="XBI")
    assert partial_state.requested(replacement) is True
    assert partial_state.phase is ChartLoadPhase.QUEUED
    assert partial_state.displayed_history_complete is False

    assert partial_state.dispatched() == replacement
    assert partial_state.displayed_history_complete is False
    assert partial_state.failed(
        replacement, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.LOAD_ERROR
    assert partial_state.displayed_history_complete is False


def test_stop_from_partial_with_held_merge_remains_terminal() -> None:
    state, req, _recent = _reach_phase(ChartLoadPhase.PARTIAL)
    assert req is not None
    full = _series(count=6)
    assert state.finished(
        req, full, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.HOLD_MERGE
    assert state.is_terminal(req) is True

    state.stop()

    assert state.stopping is True
    assert state.held_history_merge is None
    assert state.phase is ChartLoadPhase.PARTIAL_FAILED
    assert state.is_terminal(req) is True


def test_cached_phase_queries_and_stale_generation_ignored() -> None:
    state = ChartLoadState()
    stale = _request(state)
    state.requested(stale)
    req = _request(state)
    state.requested(req)
    assert state.dispatched() == req
    cached = _series(count=6)

    assert state.cached_shown(
        stale, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.cached_shown(
        req, cached, symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.cached_shown(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.phase is ChartLoadPhase.CACHED
    assert state.displayed_series is cached
    assert state.interactive_series is cached
    assert state.awaiting_first_draw is False
    assert state.displayed_history_complete is True
    assert state.is_terminal(req) is False
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.is_partial_request(req) is False
    # Duplicate cached_shown is ignored once already in CACHED.
    assert state.cached_shown(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    # Live refresh and older-history paging wait while CACHED.
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.live_result_applies(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    # Stale generation callbacks while CACHED are ignored.
    assert state.finished(
        stale, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.IGNORE
    assert state.failed(
        stale, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.IGNORE
    assert state.phase is ChartLoadPhase.CACHED


def test_cached_finished_classifications() -> None:
    # Unchanged bars and references -> UNCHANGED -> SETTLED.
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    same = OHLCVSeries(cached.symbol, cached.timeframe, list(cached.bars))
    assert state.finished(
        req, same, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.UNCHANGED
    assert state.phase is ChartLoadPhase.SETTLED
    assert state.is_terminal(req) is True

    # Identical bars but daily references changed -> MERGE.
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    assert state.finished(
        req,
        same,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
        references_changed=True,
    ) is FinishAction.MERGE
    assert state.phase is ChartLoadPhase.SETTLED

    # Same bar 0, appended bar -> MERGE -> history_merged updates displayed series.
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    appended = _series(count=7)
    assert state.finished(
        req, appended, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FinishAction.MERGE
    state.history_merged(appended, history_complete=True)
    assert state.phase is ChartLoadPhase.SETTLED
    assert state.displayed_series is appended

    # Bar 0 value changed (same timestamp, e.g. split) -> REDRAW even mid-drag.
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    first = cached.bars[0]
    rescaled = OHLCVSeries(
        cached.symbol,
        cached.timeframe,
        [
            Bar(first.timestamp, first.open * 0.5, first.high * 0.5, first.low * 0.5, first.close * 0.5, first.volume * 2),
            *cached.bars[1:],
        ],
    )
    assert state.finished(
        req,
        rescaled,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
        interacting=True,
    ) is FinishAction.REDRAW
    assert state.phase is ChartLoadPhase.SETTLED
    assert state.held_history_merge is None

    # Bar 0 timestamp changed -> REDRAW even mid-drag.
    state, req, _cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    shifted = _series(count=6, start=datetime(2026, 6, 1, 13, 35, tzinfo=UTC))
    assert state.finished(
        req,
        shifted,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
        interacting=True,
    ) is FinishAction.REDRAW
    assert state.phase is ChartLoadPhase.SETTLED

    # Empty result -> EMPTY even mid-drag.
    state, req, _cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    empty = OHLCVSeries("XBI", Timeframe.MIN5, [])
    assert state.finished(
        req,
        empty,
        symbol="XBI",
        timeframe=Timeframe.MIN5,
        connection=_CONN,
        interacting=True,
    ) is FinishAction.EMPTY
    assert state.phase is ChartLoadPhase.SETTLED
    assert state.held_history_merge is None


def test_cached_recent_shown_transitions_to_partial_for_basis_reset() -> None:
    state, req, _cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    recent = _series(count=3, start=datetime(2026, 6, 1, 14, 0, tzinfo=UTC))

    assert state.recent_shown(
        req, recent, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert state.phase is ChartLoadPhase.PARTIAL
    assert state.displayed_series is recent
    assert state.displayed_history_complete is False


def test_cached_held_results_unchanged_merge_mismatch_and_stop() -> None:
    # Unchanged result held during drag stays CACHED until flushed.
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    same = OHLCVSeries(cached.symbol, cached.timeframe, list(cached.bars))
    assert state.finished(
        req, same, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, interacting=True,
    ) is FinishAction.HOLD_MERGE
    assert state.phase is ChartLoadPhase.CACHED
    assert state.held_history_merge == HeldMerge(req, same, live=True)
    assert state.is_terminal(req) is True
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None

    flushed = state.pop_held_history_merge(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    )
    assert flushed == HeldMerge(req, same, live=True)
    state.settle_cached_unchanged()
    assert _phase(state) is ChartLoadPhase.SETTLED
    assert state.displayed_series is cached

    # View mismatch on flush discards and transitions to STALE without reopening.
    state2, req2, _cached2 = _reach_phase(ChartLoadPhase.CACHED)
    assert req2 is not None
    updated = _series(count=7)
    assert state2.finished(
        req2, updated, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, interacting=True,
    ) is FinishAction.HOLD_MERGE
    assert state2.pop_held_history_merge(
        symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is None
    assert state2.phase is ChartLoadPhase.STALE
    assert state2.is_terminal(req2) is True

    # Stop from CACHED with held result stays terminal.
    state3, req3, _cached3 = _reach_phase(ChartLoadPhase.CACHED)
    assert req3 is not None
    assert state3.finished(
        req3, updated, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, interacting=True,
    ) is FinishAction.HOLD_MERGE
    assert state3.is_terminal(req3) is True
    state3.stop()
    assert state3.stopping is True
    assert state3.held_history_merge is None
    assert state3.phase is ChartLoadPhase.STALE
    assert state3.is_terminal(req3) is True


def test_stale_blocks_older_without_stopping_it_and_recovers_on_live_success() -> None:
    state, req, cached = _reach_phase(ChartLoadPhase.CACHED)
    assert req is not None
    target_day = date(2026, 4, 1)
    state.go_to_date_requested(target_day, 1_690_000_000_000)

    assert state.failed(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is FailAction.CACHED_ERROR
    assert state.phase is ChartLoadPhase.STALE
    assert state.is_terminal(req) is True
    assert state.is_current_request(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.awaiting_first_draw is False
    assert state.interactive_series is cached
    assert state.displayed_history_complete is True
    # Pending Go to Date target stays so controller can resolve it against cached bars.
    assert state.go_to_date_target == GoToDateTarget(target_day, 1_690_000_000_000, False)
    # STALE blocks older-history paging but does not mark older history as stopped.
    assert state.older_history_is_stopped() is False
    assert state.older_history_is_exhausted() is False
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) is None
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    # Live refresh is permitted while STALE so recovery can run.
    assert state.settled_for_live_refresh(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, cached)
    assert state.live_result_applies(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True

    # Stale generation / wrong displayed series / view mismatch cannot recover.
    stale_req = ChartLoadRequest(req.generation - 1, req.symbol, req.timeframe, req.connection)
    assert state.recover_from_stale(
        stale_req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.recover_from_stale(
        req, _series(count=6), symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.recover_from_stale(
        req, cached, symbol="SPY", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.phase is ChartLoadPhase.STALE

    # Unchanged live-refresh recovery transitions STALE -> SETTLED and re-enables older history.
    assert state.recover_from_stale(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True
    assert _phase(state) is ChartLoadPhase.SETTLED
    assert state.recover_from_stale(
        req, cached, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is False
    assert state.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req, cached)
    assert state.older_result_applies(
        req, symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN,
    ) is True

    # Merged live-refresh recovery also transitions STALE -> SETTLED.
    state2, req2, _cached2 = _reach_phase(ChartLoadPhase.STALE)
    assert req2 is not None
    updated = _series(count=7)
    state2.history_merged(updated, history_complete=True)
    assert state2.phase is ChartLoadPhase.SETTLED
    assert state2.displayed_series is updated
    assert state2.settled_for_older_history(
        symbol="XBI", timeframe=Timeframe.MIN5, connection=_CONN, task_running_for_symbol=False,
    ) == (req2, updated)


@pytest.mark.parametrize(
    "phase",
    [ChartLoadPhase.CACHED, ChartLoadPhase.PARTIAL, ChartLoadPhase.SETTLED],
)
def test_carried_draw_hold_enter_blocks_interaction_and_releases(
    phase: ChartLoadPhase,
) -> None:
    state, req, series = _reach_phase(phase)
    assert req is not None
    assert state.draw_held is False
    assert state.interactive_series is series
    assert state.release_draw_hold() is False

    target_day = date(2026, 5, 1)
    assert state.go_to_date_requested(target_day, 1_777_642_200_000, carried=True) is True
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is True
    assert state.draw_held is True
    assert state.displayed_series is series
    assert state.awaiting_first_draw is False
    assert state.interactive_series is None

    if phase is ChartLoadPhase.SETTLED:
        assert state.settled_for_live_refresh(
            symbol="XBI",
            timeframe=Timeframe.MIN5,
            connection=_CONN,
            task_running_for_symbol=False,
        ) is None
        assert state.settled_for_older_history(
            symbol="XBI",
            timeframe=Timeframe.MIN5,
            connection=_CONN,
            task_running_for_symbol=False,
        ) == (req, series)

    assert state.release_draw_hold() is True
    assert state.draw_held is False
    assert state.interactive_series is series
    assert state.release_draw_hold() is False

    if phase is ChartLoadPhase.SETTLED:
        assert state.settled_for_live_refresh(
            symbol="XBI",
            timeframe=Timeframe.MIN5,
            connection=_CONN,
            task_running_for_symbol=False,
        ) == (req, series)


def test_carried_draw_hold_waiting_for_full_day_and_covered_target() -> None:
    state, _req, series = _reach_phase(ChartLoadPhase.PARTIAL)
    target_day = date(2026, 6, 1)
    assert state.go_to_date_requested(target_day, 1_780_320_600_000, carried=True) is True

    # Covered target with complete day is not held.
    assert state.hold_carried_draw(
        earliest_session=target_day, waiting_for_full_day=False,
    ) is False
    assert state.draw_held is False
    assert state.interactive_series is series

    # Same first session while still waiting for the full day enters the hold.
    assert state.hold_carried_draw(
        earliest_session=target_day, waiting_for_full_day=True,
    ) is True
    assert state.draw_held is True
    assert state.interactive_series is None

    # Once covered, hold_carried_draw returns False while keeping draw_held until released.
    assert state.hold_carried_draw(
        earliest_session=target_day, waiting_for_full_day=False,
    ) is False
    assert state.draw_held is True
    assert state.release_draw_hold() is True
    assert state.draw_held is False
    assert state.interactive_series is series


@pytest.mark.parametrize(
    "phase",
    [
        ChartLoadPhase.IDLE,
        ChartLoadPhase.QUEUED,
        ChartLoadPhase.LOADING,
        ChartLoadPhase.FAILED,
        ChartLoadPhase.STALE,
        ChartLoadPhase.PARTIAL_FAILED,
    ],
)
def test_carried_draw_hold_rejects_disallowed_phases(phase: ChartLoadPhase) -> None:
    state, _req, _series = _reach_phase(phase)
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state.draw_held is False


def test_carried_draw_hold_rejects_non_carried_empty_or_stopped_older_history() -> None:
    state, req, _series = _reach_phase(ChartLoadPhase.SETTLED)
    assert req is not None

    # No target.
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state.draw_held is False

    # Non-carried Ctrl+G target never enters hold.
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=False)
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state.draw_held is False

    # Empty series (earliest_session=None) never enters hold.
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state.hold_carried_draw(earliest_session=None) is False
    assert state.draw_held is False

    # Stopped/exhausted older history never enters hold.
    assert state.older_done(
        req,
        None,
        exhausted=True,
        symbol=req.symbol,
        timeframe=req.timeframe,
        connection=req.connection,
    ) is OlderDoneAction.NO_SERIES
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state.draw_held is False


def test_carried_draw_hold_cleared_by_requested_and_stop() -> None:
    state, _req, _series = _reach_phase(ChartLoadPhase.CACHED)
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is True
    assert state.draw_held is True

    # A new load automatically clears the hold.
    next_req = _request(state, symbol="SPY")
    assert state.requested(next_req) is True
    assert state.draw_held is False

    # stop() clears an active hold and prevents re-entering one.
    state2, _req2, _series2 = _reach_phase(ChartLoadPhase.SETTLED)
    state2.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state2.hold_carried_draw(earliest_session=date(2026, 6, 1)) is True
    assert state2.draw_held is True
    state2.stop()
    assert state2.draw_held is False
    assert state2.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state2.draw_held is False


@pytest.mark.parametrize(
    ("phase", "expected_action"),
    [
        (ChartLoadPhase.CACHED, FailAction.CACHED_ERROR),
        (ChartLoadPhase.PARTIAL, FailAction.PARTIAL_ERROR),
    ],
)
def test_carried_draw_hold_survives_cached_or_partial_failure_for_explicit_release(
    phase: ChartLoadPhase,
    expected_action: FailAction,
) -> None:
    state, req, series = _reach_phase(phase)
    assert req is not None
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is True

    assert state.failed(
        req, symbol=req.symbol, timeframe=req.timeframe, connection=req.connection,
    ) is expected_action
    assert state.draw_held is True
    assert state.interactive_series is None
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is False
    assert state.release_draw_hold() is True
    assert state.draw_held is False
    assert state.interactive_series is series


def test_clear_go_to_date_keeps_draw_hold_for_explicit_release() -> None:
    state, _req, series = _reach_phase(ChartLoadPhase.SETTLED)
    state.go_to_date_requested(date(2026, 5, 1), 1_777_642_200_000, carried=True)
    assert state.hold_carried_draw(earliest_session=date(2026, 6, 1)) is True

    state.clear_go_to_date()
    assert state.go_to_date_target is None
    assert state.draw_held is True
    assert state.interactive_series is None

    assert state.release_draw_hold() is True
    assert state.draw_held is False
    assert state.interactive_series is series


def test_held_extension_reload_is_taken_once_and_cleared_by_a_new_load_or_stop() -> None:
    state = ChartLoadState()
    state.requested(_request(state))
    state.hold_extension_reload()
    assert state.take_held_extension_reload() is True
    assert state.take_held_extension_reload() is False

    state.hold_extension_reload()
    state.requested(_request(state, "SPY"))
    assert state.take_held_extension_reload() is False

    state.hold_extension_reload()
    state.stop()
    assert state.take_held_extension_reload() is False
    state.hold_extension_reload()
    assert state.take_held_extension_reload() is False
