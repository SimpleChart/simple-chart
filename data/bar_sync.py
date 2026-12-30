"""
data/bar_sync.py

Cache-backed bar synchronization, chunked history fetching, concurrent
daily-reference refreshes, synthesized timeframe materialization, basis
change validation, and on-demand older-history fetching.

Pure data-layer engine with no Qt or UI dependencies. Callers pass an
explicit clock (`now`) and optional `threading.Event` for cancellation.
"""

from __future__ import annotations

import contextvars
import logging
import os
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta

from data import history_policy as policy
from data.adjustment import BasisChange, detect_basis_change, history_join_agrees
from data.aggregator import Aggregator
from data.cache import Cache
from data.errors import describe
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.base import (
    HistoryJoinError,
    HistoryUnavailableError,
    RequestCancelledError,
    background_request_order_scope,
)
from data.session import (
    daily_bar_date,
    daily_date_start,
    daily_read_end,
    exchange_day_start,
    first_session_open_at_or_after,
)
from data.temporary_daily import refresh_temporary_daily_bars
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import US_EQUITY, TradingHours

_LOGGER = logging.getLogger(__name__)

# Concurrent history chunk requests per range fetch. Also bounds chunks
# dispatched ahead of the committed run.
HISTORY_FETCH_WORKERS = 4

OLDER_MORE = "more"
OLDER_EXHAUSTED = "exhausted"
OLDER_RESET = "reset"

_LOCK_POLL_INTERVAL_SECONDS = 0.01

_SyncLockKey = tuple[str | int, str, str, str]


class SyncCancelled(Exception):
    """Raised when a bar-sync or background data operation is cancelled."""


class BasisReset(Exception):
    """
    A paged timeframe's cache was reset for a new adjustment basis; the
    chart load starts over so the re-download renders recent bars first.
    """


def check_cancelled(cancellation_event: threading.Event | None) -> None:
    if cancellation_event is not None and cancellation_event.is_set():
        raise SyncCancelled


class _FifoSyncLock:
    """Non-reentrant FIFO lock whose waiters poll a cancellation event."""

    __slots__ = ("_cond", "_held", "_next_ticket", "_waiters")

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._held = False
        self._next_ticket = 0
        self._waiters: deque[int] = deque()

    def acquire(self, cancellation_event: threading.Event | None) -> None:
        check_cancelled(cancellation_event)
        with self._cond:
            if not self._held and not self._waiters:
                self._held = True
                return
            ticket = self._next_ticket
            self._next_ticket += 1
            self._waiters.append(ticket)
            try:
                while self._held or self._waiters[0] != ticket:
                    check_cancelled(cancellation_event)
                    if cancellation_event is None:
                        self._cond.wait()
                    else:
                        self._cond.wait(timeout=_LOCK_POLL_INTERVAL_SECONDS)
                check_cancelled(cancellation_event)
            except BaseException:
                self._waiters.remove(ticket)
                if not self._held:
                    self._cond.notify_all()
                raise
            self._waiters.popleft()
            self._held = True

    def release(self) -> None:
        with self._cond:
            if not self._held:
                raise RuntimeError("Sync lock released while not held")
            self._held = False
            self._cond.notify_all()


_SYNC_LOCKS_GUARD = threading.Lock()
_SYNC_LOCKS: dict[_SyncLockKey, _FifoSyncLock] = {}


def _cache_lock_key(cache: Cache) -> str | int:
    db_path = getattr(cache, "db_path", None)
    if not isinstance(db_path, str) or not db_path or db_path == ":memory:":
        return id(cache)
    return os.path.abspath(db_path)


def _sync_group_for_native(native: Timeframe) -> str:
    if native in (Timeframe.DAILY, Timeframe.WEEKLY):
        return "daily"
    return native.value


def _sync_group(aggregator: Aggregator, timeframe: Timeframe) -> str:
    return _sync_group_for_native(aggregator.native_timeframe(timeframe))


def _get_sync_lock(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    group: str,
) -> _FifoSyncLock:
    key: _SyncLockKey = (_cache_lock_key(cache), cache_namespace, symbol, group)
    with _SYNC_LOCKS_GUARD:
        lock = _SYNC_LOCKS.get(key)
        if lock is None:
            lock = _FifoSyncLock()
            _SYNC_LOCKS[key] = lock
        return lock


@contextmanager
def _sync_lock(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    group: str,
    cancellation_event: threading.Event | None,
) -> Iterator[None]:
    lock = _get_sync_lock(cache, cache_namespace, symbol, group)
    lock.acquire(cancellation_event)
    try:
        yield
    finally:
        lock.release()


@dataclass(frozen=True, slots=True)
class _MaterializationRange:
    range_start_ms: int
    range_end_ms: int
    coverage_start_ms: int
    coverage_end_ms: int


def refresh_daily_references(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    now: datetime,
    cancellation_event: threading.Event | None,
) -> None:
    daily_end = policy.history_end(Timeframe.DAILY, aggregator, now)
    daily_start = policy.history_start(
        Timeframe.DAILY, aggregator, daily_end, aggregator.trading_hours(symbol),
    )
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group(aggregator, Timeframe.DAILY),
        cancellation_event,
    ):
        _fetch_and_cache_bars(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            Timeframe.DAILY,
            daily_start,
            daily_end,
            cancellation_event=cancellation_event,
        )
        refresh_temporary_daily(
            aggregator, cache, cache_namespace, symbol, now, cancellation_event,
        )


def refresh_temporary_daily(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    now: datetime,
    cancellation_event: threading.Event | None,
) -> None:
    check_cancelled(cancellation_event)
    try:
        refresh_temporary_daily_bars(
            aggregator, cache, cache_namespace, symbol, now, cancellation_event,
        )
    except sqlite3.Error as exc:
        _LOGGER.debug(
            "Updating temporary daily bars for %s failed: %s", symbol, describe(exc),
        )
    check_cancelled(cancellation_event)


def fetch_series_with_concurrent_references(
    aggregator: Aggregator,
    db_path: str,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    now: datetime,
    *,
    history_start: datetime | None = None,
    earliest_display_start: datetime | None = None,
    cancellation_event: threading.Event | None = None,
    on_references_done: Callable[[], None] | None = None,
    cache_factory: Callable[..., Cache] = Cache,
) -> OHLCVSeries:
    """
    Refresh daily references for intraday and weekly charts. Intraday fetches
    and daily reference refreshes run concurrently; weekly fetches references
    first because a Daily basis change can invalidate Weekly bars.

    The reference thread owns its own Cache connection, and both branches
    finish before this returns or raises. When both fail, the intraday error
    is raised.
    """
    check_cancelled(cancellation_event)
    if timeframe == Timeframe.WEEKLY:
        refresh_daily_references(
            aggregator, cache, cache_namespace, symbol, now, cancellation_event,
        )
        if on_references_done is not None:
            on_references_done()
        check_cancelled(cancellation_event)
    if not timeframe.is_intraday:
        return fetch_series(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            now,
            history_start=history_start,
            earliest_display_start=earliest_display_start,
            cancellation_event=cancellation_event,
        )

    def refresh_references() -> None:
        with cache_factory(db_path, registry=cache.registry) as reference_cache:
            refresh_daily_references(
                aggregator,
                reference_cache,
                cache_namespace,
                symbol,
                now,
                cancellation_event,
            )
        if on_references_done is not None:
            on_references_done()

    # Leaving the with-block waits for the reference thread on every path.
    with ThreadPoolExecutor(max_workers=1) as executor:
        references = executor.submit(
            contextvars.copy_context().run,
            refresh_references,
        )
        series = fetch_series(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            now,
            history_start=history_start,
            earliest_display_start=earliest_display_start,
            cancellation_event=cancellation_event,
        )
    references.result()
    check_cancelled(cancellation_event)
    return series


def read_cached_series(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    history_end: datetime,
    *,
    include_older_contiguous: bool = True,
    earliest_display_start: datetime | None = None,
) -> OHLCVSeries:
    """Read the chart's display range from cache and wrap it as an OHLCVSeries."""
    hours = aggregator.trading_hours(symbol)
    display_start = (
        policy.display_history_start(
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            history_end,
            hours,
            earliest_display_start=earliest_display_start,
        )
        if include_older_contiguous
        else history_start
    )
    read_end = daily_read_end(hours, history_end) if not timeframe.is_intraday else history_end
    bars = cache.get_bars(
        cache_namespace,
        symbol,
        timeframe,
        datetime_to_ms(display_start),
        datetime_to_ms(read_end),
    )
    return aggregator.series(symbol=symbol, timeframe=timeframe, bars=bars)


def fetch_series(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    now: datetime,
    *,
    history_start: datetime | None = None,
    earliest_display_start: datetime | None = None,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> OHLCVSeries:
    """
    Fetch the history window from history_start (by default the full history
    start) and return its bars. A window that starts at or before the full
    history start shows contiguous cached history before it as well; a
    narrower window, such as the recent phase of a two-phase load, is shown
    as requested.
    """
    check_cancelled(cancellation_event)
    hours = aggregator.trading_hours(symbol)
    history_end = policy.history_end(timeframe, aggregator, now)
    full_start = policy.history_start(timeframe, aggregator, history_end, hours)
    if history_start is None:
        history_start = full_start
    include_older = history_start <= full_start
    native = aggregator.native_timeframe(timeframe)
    series: OHLCVSeries | None = None
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group_for_native(native),
        cancellation_event,
    ):
        if native != timeframe:
            series = _fetch_synthesized_series_unlocked(
                aggregator,
                cache,
                cache_namespace,
                symbol,
                timeframe,
                history_start,
                history_end,
                cancellation_event=cancellation_event,
                on_history_progress=on_history_progress,
            )
            if include_older:
                _materialize_older_cached_history_unlocked(
                    aggregator,
                    cache,
                    cache_namespace,
                    symbol,
                    timeframe,
                    history_start,
                    history_end,
                    earliest_display_start=earliest_display_start,
                    cancellation_event=cancellation_event,
                )
                check_cancelled(cancellation_event)
        else:
            _fetch_and_cache_bars(
                aggregator,
                cache,
                cache_namespace,
                symbol,
                timeframe,
                history_start,
                history_end,
                cancellation_event=cancellation_event,
                on_history_progress=on_history_progress,
            )
            check_cancelled(cancellation_event)
            if timeframe == Timeframe.DAILY:
                refresh_temporary_daily(
                    aggregator, cache, cache_namespace, symbol, now, cancellation_event,
                )
        if series is not None:
            display_start = (
                policy.display_history_start(
                    cache,
                    cache_namespace,
                    symbol,
                    timeframe,
                    history_start,
                    history_end,
                    hours,
                    earliest_display_start=earliest_display_start,
                )
                if include_older
                else history_start
            )
            if display_start == history_start:
                return series
        return read_cached_series(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            history_end,
            include_older_contiguous=include_older,
            earliest_display_start=earliest_display_start,
        )


def fetch_older_history(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    displayed_start: datetime,
    displayed_end: datetime,
    bars_wanted: int,
    now: datetime,
    cancellation_event: threading.Event | None,
    *,
    on_history_progress: Callable[[int], None] | None = None,
) -> tuple[OHLCVSeries | None, str]:
    """
    Extend the displayed series [displayed_start, displayed_end] back by at
    least bars_wanted bars where history exists: cached contiguous history
    first, then the provider (never before its history limit). Returns the
    extended series (None when nothing older exists) and an outcome:
    OLDER_RESET, OLDER_EXHAUSTED, or OLDER_MORE.
    """
    hours = aggregator.trading_hours(symbol)
    native = aggregator.native_timeframe(timeframe)
    want = policy.older_history_start(timeframe, displayed_start, bars_wanted, hours)
    open_older = aggregator.older_source(symbol, native)
    limit = aggregator.earliest_history_start(native, now) if open_older is None else None
    if limit is None:
        floor = policy.OLDEST_HISTORY_START
    elif native.is_intraday:
        floor = first_session_open_at_or_after(limit, hours)
    else:
        floor = limit
    floor_ms = datetime_to_ms(floor)
    want_ms = datetime_to_ms(want)
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group_for_native(native),
        cancellation_event,
    ):
        coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, native)
        if coverage is None:
            return None, OLDER_EXHAUSTED
        if (
            want_ms < coverage[0]
            and not policy.older_history_exhausted(
                cache, cache_namespace, symbol, native, coverage, floor_ms,
            )
        ):
            seam = seam_validation_bars(
                cache,
                cache_namespace,
                symbol,
                native,
                coverage[0],
                hours,
                policy.revisable_daily_start(hours, native, now),
            )
            if open_older is not None and not seam:
                return None, OLDER_EXHAUSTED
            if open_older is None and seam:
                # The seam range has cached bars, so the provider has them too:
                # a refusal here is an error, not missing history.
                fetched = aggregator.fetch_bars(
                    symbol,
                    native,
                    seam[0].timestamp,
                    seam[-1].timestamp + policy.bar_span(native),
                )
                change = detect_basis_change(seam, fetched)
                if change is not None:
                    reset_for_basis_change(
                        aggregator,
                        cache,
                        cache_namespace,
                        symbol,
                        native,
                        change,
                        policy.history_start(native, aggregator, now, hours),
                        now,
                        cancellation_event=cancellation_event,
                    )
                    return None, OLDER_RESET
            check_cancelled(cancellation_event)
            coverage_start = ms_to_datetime(coverage[0])
            with open_older() if open_older is not None else nullcontext(aggregator) as source:
                try:
                    if open_older is not None:
                        fetched = source.fetch_bars(
                            symbol, native, seam[0].timestamp, seam[-1].timestamp + policy.bar_span(native),
                        )
                        check_cancelled(cancellation_event)
                        if not fetched:
                            return None, OLDER_EXHAUSTED
                        if not history_join_agrees(seam, fetched):
                            raise HistoryJoinError()
                    fetch_bar_range(
                        source,
                        cache,
                        cache_namespace,
                        symbol,
                        native,
                        ms_to_datetime(max(want_ms, floor_ms)),
                        coverage_start,
                        coverage_end=coverage_start,
                        replace_bars=open_older is not None,
                        cancellation_event=cancellation_event,
                        on_history_progress=on_history_progress,
                    )
                except HistoryUnavailableError:
                    return None, OLDER_EXHAUSTED
            coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, native)
            assert coverage is not None
        exhausted = policy.older_history_exhausted(
            cache, cache_namespace, symbol, native, coverage, floor_ms,
        )
        if native != timeframe:
            rebuild_start = first_session_open_at_or_after(
                ms_to_datetime(max(want_ms, coverage[0])),
                hours,
            )
            _materialize_synthesized_history_unlocked(
                aggregator,
                cache,
                cache_namespace,
                symbol,
                timeframe,
                datetime_to_ms(rebuild_start),
                cancellation_event=cancellation_event,
            )
            target_coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, timeframe)
            if target_coverage is not None:
                coverage = target_coverage
        coverage_start = ms_to_datetime(coverage[0])
        if timeframe.is_intraday:
            coverage_start = first_session_open_at_or_after(coverage_start, hours)
        display_start = max(want, coverage_start)
        if display_start >= displayed_start:
            return None, OLDER_EXHAUSTED
        series = aggregator.series(
            symbol,
            timeframe,
            cache.get_bars(
                cache_namespace,
                symbol,
                timeframe,
                datetime_to_ms(display_start),
                datetime_to_ms(displayed_end),
            ),
        )
        if not series.bars or series.bars[0].timestamp >= displayed_start:
            return None, OLDER_EXHAUSTED
        if exhausted and display_start == coverage_start:
            return series, OLDER_EXHAUSTED
        return series, OLDER_MORE


def fetch_synthesized_series(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    history_end: datetime,
    *,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> OHLCVSeries:
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group(aggregator, timeframe),
        cancellation_event,
    ):
        return _fetch_synthesized_series_unlocked(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            history_end,
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )


def _fetch_synthesized_series_unlocked(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    history_end: datetime,
    *,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> OHLCVSeries:
    hours = aggregator.trading_hours(symbol)
    requested_start_ms = datetime_to_ms(history_start)
    requested_end_ms = datetime_to_ms(history_end)
    base_timeframe = aggregator.native_timeframe(timeframe)
    while True:
        check_cancelled(cancellation_event)
        existing = cache.get_bars(
            cache_namespace,
            symbol,
            timeframe,
            requested_start_ms,
            requested_end_ms,
        )
        target_coverage = cache.get_bar_fetch_coverage(
            cache_namespace,
            symbol,
            timeframe,
        )
        base_coverage = cache.get_bar_fetch_coverage(
            cache_namespace,
            symbol,
            base_timeframe,
        )
        target_refresh_start: datetime | None = None
        target_coverage_is_legacy = False
        if target_coverage is not None:
            target_coverage_is_legacy = policy.is_legacy_target_coverage(
                aggregator,
                timeframe,
                target_coverage,
                hours,
            )
        if existing and target_coverage is not None:
            target_coverage_end = ms_to_datetime(target_coverage[1])
            target_refresh_start = policy.cached_tail_refresh_start(
                aggregator,
                symbol,
                timeframe,
                history_start,
                target_coverage_end,
                existing[-1].timestamp,
                history_end,
            )
        base_coverage_start = (
            ms_to_datetime(base_coverage[0]) if base_coverage is not None else None
        )
        base_coverage_end = (
            ms_to_datetime(base_coverage[1]) if base_coverage is not None else None
        )
        base_history_start = _choose_synthesized_base_start(
            requested_start_ms,
            history_start,
            existing[0].timestamp if existing else None,
            target_coverage[0] if target_coverage is not None else None,
            target_coverage_is_legacy,
            base_coverage_start,
            base_coverage_end,
            target_refresh_start,
        )
        if base_history_start is None:
            return aggregator.series(symbol, timeframe, existing)
        try:
            if _fetch_and_cache_bars(
                aggregator,
                cache,
                cache_namespace,
                symbol,
                base_timeframe,
                base_history_start,
                history_end,
                cancellation_event=cancellation_event,
                on_history_progress=on_history_progress,
            ):
                continue
        except HistoryUnavailableError:
            if base_coverage is None:
                if not existing:
                    raise
                return aggregator.series(symbol, timeframe, existing)
        break

    base_coverage = cache.get_bar_fetch_coverage(
        cache_namespace,
        symbol,
        base_timeframe,
    )
    if base_coverage is None:
        return aggregator.series(symbol, timeframe, existing)
    source_start_ms = max(requested_start_ms, base_coverage[0])
    source_end_ms = min(requested_end_ms, base_coverage[1])
    if source_start_ms > source_end_ms:
        return aggregator.series(symbol, timeframe, existing)

    completed_target_end = aggregator.completed_history_end(
        timeframe,
        ms_to_datetime(source_end_ms),
        hours,
    )
    target_end_ms = datetime_to_ms(completed_target_end)
    materialization = _materialization_range(
        source_start_ms,
        source_end_ms,
        target_end_ms,
        target_coverage,
        target_coverage_is_legacy,
        bool(existing),
        hours,
    )
    raw_bars = cache.get_raw_bars(
        cache_namespace,
        symbol,
        base_timeframe,
        materialization.range_start_ms,
        materialization.range_end_ms,
    )
    check_cancelled(cancellation_event)
    materialized = _synthesize_cached(aggregator, raw_bars, timeframe, hours)
    check_cancelled(cancellation_event)
    if not materialized:
        return aggregator.series(symbol, timeframe, existing)

    cache.replace_materialized_bars(
        cache_namespace,
        symbol,
        timeframe,
        materialization.range_start_ms,
        materialization.range_end_ms,
        materialized,
        materialization.coverage_start_ms,
        materialization.coverage_end_ms,
    )
    bars = cache.get_bars(
        cache_namespace,
        symbol,
        timeframe,
        requested_start_ms,
        requested_end_ms,
    )
    return aggregator.series(symbol, timeframe, bars)


def materialize_older_cached_history(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    fetch_start: datetime,
    end: datetime,
    *,
    earliest_display_start: datetime | None = None,
    cancellation_event: threading.Event | None = None,
) -> None:
    """
    Build a synthesized timeframe's bars from the base timeframe's contiguous
    cached history older than the target's own coverage, so both show the
    same history depth. Local only.
    """
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group(aggregator, timeframe),
        cancellation_event,
    ):
        _materialize_older_cached_history_unlocked(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            fetch_start,
            end,
            earliest_display_start=earliest_display_start,
            cancellation_event=cancellation_event,
        )


def _materialize_older_cached_history_unlocked(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    fetch_start: datetime,
    end: datetime,
    *,
    earliest_display_start: datetime | None = None,
    cancellation_event: threading.Event | None = None,
) -> None:
    check_cancelled(cancellation_event)
    target_coverage = cache.get_bar_fetch_coverage(
        cache_namespace,
        symbol,
        timeframe,
    )
    if target_coverage is None:
        return
    base_timeframe = aggregator.native_timeframe(timeframe)
    start_ms = datetime_to_ms(
        policy.display_history_start(
            cache,
            cache_namespace,
            symbol,
            base_timeframe,
            fetch_start,
            end,
            aggregator.trading_hours(symbol),
            earliest_display_start=earliest_display_start,
        )
    )
    if not target_coverage[0] <= datetime_to_ms(fetch_start):
        return
    _materialize_synthesized_history_unlocked(
        aggregator,
        cache,
        cache_namespace,
        symbol,
        timeframe,
        start_ms,
        cancellation_event=cancellation_event,
    )


def materialize_synthesized_history(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    start_ms: int,
    *,
    cancellation_event: threading.Event | None = None,
) -> None:
    """
    Build a synthesized timeframe's bars from start_ms to the first whole
    session of its coverage from the base timeframe's cached raw bars, and
    move its coverage start back to start_ms. Local only.
    """
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group(aggregator, timeframe),
        cancellation_event,
    ):
        _materialize_synthesized_history_unlocked(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            start_ms,
            cancellation_event=cancellation_event,
        )


def _materialize_synthesized_history_unlocked(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    start_ms: int,
    *,
    cancellation_event: threading.Event | None = None,
) -> None:
    check_cancelled(cancellation_event)
    target_coverage = cache.get_bar_fetch_coverage(
        cache_namespace,
        symbol,
        timeframe,
    )
    if target_coverage is None or start_ms >= target_coverage[0]:
        return
    hours = aggregator.trading_hours(symbol)
    base_timeframe = aggregator.native_timeframe(timeframe)
    rebuild_end = first_session_open_at_or_after(
        ms_to_datetime(target_coverage[0]),
        hours,
    )
    end_ms = datetime_to_ms(rebuild_end) - 1
    raw_bars = cache.get_raw_bars(
        cache_namespace,
        symbol,
        base_timeframe,
        start_ms,
        end_ms,
    )
    check_cancelled(cancellation_event)
    materialized = _synthesize_cached(aggregator, raw_bars, timeframe, hours)
    check_cancelled(cancellation_event)
    if not materialized:
        return
    cache.replace_materialized_bars(
        cache_namespace,
        symbol,
        timeframe,
        start_ms,
        end_ms,
        materialized,
        start_ms,
        target_coverage[1],
        prune_corrections=aggregator.older_source(symbol, base_timeframe) is not None,
    )


def fetch_and_cache_bars(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    now: datetime,
    *,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> bool:
    """
    Fetch the timeframe's history from history_start to now into the cache.
    True when the provider moved the cached history to a new adjustment
    basis and it was downloaded again; paged timeframes raise BasisReset
    after the reset so the load restarts recent-first.
    """
    check_cancelled(cancellation_event)
    if aggregator.native_timeframe(timeframe) != timeframe:
        raise ValueError(
            f"Synthesized timeframe {timeframe.value} must use the cache path."
        )
    with _sync_lock(
        cache,
        cache_namespace,
        symbol,
        _sync_group_for_native(timeframe),
        cancellation_event,
    ):
        return _fetch_and_cache_bars(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            now,
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )


def _fetch_and_cache_bars(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    now: datetime,
    *,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> bool:
    check_cancelled(cancellation_event)
    if aggregator.native_timeframe(timeframe) != timeframe:
        raise ValueError(
            f"Synthesized timeframe {timeframe.value} must use the cache path."
        )
    requested_start_ms = datetime_to_ms(history_start)
    requested_end_ms = datetime_to_ms(now)
    hours = aggregator.trading_hours(symbol)
    revisable_start = policy.revisable_daily_start(hours, timeframe, now)
    if timeframe == Timeframe.DAILY and hours is not None and hours.open_previous_day:
        cache.prune_daily_bars(cache_namespace, symbol, hours)
    if timeframe == Timeframe.WEEKLY and any(
        daily_bar_date(ms_to_datetime(stamp), hours).weekday() != 0
        for stamp in cache.bar_timestamps(cache_namespace, symbol, timeframe)
    ):
        check_cancelled(cancellation_event)
        cache.rewind_symbol_history(
            cache_namespace,
            symbol,
            {Timeframe.WEEKLY: policy.OLDEST_TIMESTAMP_MS},
            (),
            hours=hours,
        )
    completed_end = policy.completed_coverage_end(
        hours,
        timeframe,
        now,
        aggregator.completed_history_end(timeframe, now, hours),
    )
    coverage = cache.get_bar_fetch_coverage(
        cache_namespace,
        symbol,
        timeframe,
    )
    if coverage is None:
        oldest_ts = cache.oldest_cached_timestamp(cache_namespace, symbol, timeframe)
        newest_ts = cache.newest_cached_timestamp(cache_namespace, symbol, timeframe)
        fetch_bar_range(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            now,
            coverage_end=completed_end,
            replace_coverage=(oldest_ts is not None and newest_ts is not None),
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )
        return False

    coverage_start_ms, coverage_end_ms = coverage
    coverage_end = ms_to_datetime(coverage_end_ms)
    if revisable_start is not None:
        normalized_coverage_end = min(
            daily_date_start(daily_bar_date(coverage_end, hours), hours),
            revisable_start,
        )
    elif timeframe == Timeframe.WEEKLY and hours is not None and hours != US_EQUITY:
        normalized_coverage_end = policy.exchange_week_start(hours, coverage_end)
    else:
        normalized_coverage_end = aggregator.completed_history_end(
            timeframe, coverage_end, hours,
        )
    normalized_coverage_end_ms = datetime_to_ms(normalized_coverage_end)
    if normalized_coverage_end_ms != coverage_end_ms:
        check_cancelled(cancellation_event)
        cache.replace_bar_fetch_coverage(
            cache_namespace,
            symbol,
            timeframe,
            coverage_start_ms,
            normalized_coverage_end_ms,
        )
        coverage_end_ms = normalized_coverage_end_ms

    if coverage_end_ms < requested_start_ms:
        fetch_bar_range(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            now,
            coverage_end=completed_end,
            replace_coverage=True,
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )
        return False

    # The tail is refreshed before older history is fetched, so a changed
    # adjustment basis is detected before anything is written.
    if (
        requested_end_ms > coverage_end_ms
        or (
            timeframe == Timeframe.DAILY
            and hours is not None
            and hours.regular_session_only
        )
    ):
        newest_ts = cache.newest_cached_timestamp(cache_namespace, symbol, timeframe)
        newest_cached = None if newest_ts is None else ms_to_datetime(newest_ts)
        refresh_start = policy.cached_tail_refresh_start(
            aggregator,
            symbol,
            timeframe,
            history_start,
            ms_to_datetime(coverage_end_ms),
            newest_cached,
            now,
        )
        if refresh_start is not None and refresh_cached_tail(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            refresh_start,
            coverage_start_ms,
            coverage_end_ms,
            now,
            completed_end,
            cancellation_event,
        ):
            if aggregator.history_page_span(timeframe) is not None:
                raise BasisReset
            check_cancelled(cancellation_event)
            redownload_start = history_start
            if aggregator.earliest_history_start(timeframe, now) is None:
                redownload_start = min(history_start, ms_to_datetime(coverage_start_ms))
            fetch_bar_range(
                aggregator,
                cache,
                cache_namespace,
                symbol,
                timeframe,
                redownload_start,
                now,
                coverage_end=completed_end,
                cancellation_event=cancellation_event,
                on_history_progress=on_history_progress,
            )
            return True

    if requested_start_ms < coverage_start_ms:
        coverage_start = ms_to_datetime(coverage_start_ms)
        fetch_bar_range(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            coverage_start,
            coverage_end=coverage_start,
            cancellation_event=cancellation_event,
            on_history_progress=on_history_progress,
        )
    return False


def refresh_cached_tail(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    history_start: datetime,
    refresh_start: datetime,
    coverage_start_ms: int,
    coverage_end_ms: int,
    now: datetime,
    completed_end: datetime,
    cancellation_event: threading.Event | None,
) -> bool:
    """
    Fetch the cached tail from refresh_start together with settled validation
    bars before it. Returns True (and resets cache) on a detected basis change.
    """
    check_cancelled(cancellation_event)
    hours = aggregator.trading_hours(symbol)
    validation_bars = basis_validation_bars(
        cache,
        cache_namespace,
        symbol,
        timeframe,
        coverage_start_ms,
        coverage_end_ms,
        hours,
    )
    window_start = min(history_start, policy.history_start(timeframe, aggregator, now, hours))
    request_start = (
        min(refresh_start, max(validation_bars[0].timestamp, window_start))
        if validation_bars
        else refresh_start
    )
    try:
        fetched = aggregator.fetch_bars(symbol, timeframe, request_start, now)
    except HistoryUnavailableError:
        return False
    change = detect_basis_change(validation_bars, fetched)
    if change is not None:
        reset_for_basis_change(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            change,
            window_start,
            now,
            cancellation_event=cancellation_event,
        )
        return True
    check_cancelled(cancellation_event)
    tail = [bar for bar in fetched if bar.timestamp >= refresh_start]
    replace_futures_tail = (
        timeframe == Timeframe.DAILY and hours is not None and hours.open_previous_day
    )
    if not fetched or (not tail and not replace_futures_tail):
        return False
    cache.put_bars(
        cache_namespace,
        symbol,
        timeframe,
        tail,
        hours=hours,
        replace_futures_tail_from=refresh_start if replace_futures_tail else None,
    )
    cache.extend_bar_fetch_coverage(
        cache_namespace,
        symbol,
        timeframe,
        datetime_to_ms(refresh_start),
        datetime_to_ms(completed_end),
    )
    return False


def reset_for_basis_change(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    change: BasisChange,
    window_start: datetime,
    now: datetime,
    *,
    cancellation_event: threading.Event | None = None,
) -> None:
    """Reset a native timeframe's cache and dependents for a new adjustment basis."""
    check_cancelled(cancellation_event)
    hours = aggregator.trading_hours(symbol)
    if (
        aggregator.older_source(symbol, timeframe) is not None
        or aggregator.earliest_history_start(timeframe, now) is None
    ):
        boundary_ms = policy.OLDEST_TIMESTAMP_MS
        shown_from_ms = policy.OLDEST_TIMESTAMP_MS
    else:
        boundary_ms = datetime_to_ms(window_start)
        shown_from_ms = datetime_to_ms(
            first_session_open_at_or_after(
                now - timedelta(days=policy.DEFAULT_LOOKBACK_DAYS),
                hours,
            )
        )
    cache.begin_basis_change(
        cache_namespace,
        symbol,
        timeframe,
        policy.dependent_timeframes(aggregator, timeframe),
        change,
        boundary_ms,
        shown_from_ms,
        hours=hours,
    )


def basis_validation_bars(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    coverage_start_ms: int,
    coverage_end_ms: int,
    hours: TradingHours | None,
) -> list[Bar]:
    """
    Settled cached bars compared against the provider for a basis change:
    intraday, the last two cached sessions before coverage_end; daily, last
    ten bars; weekly, last four.
    """
    lookback = (
        policy.BASIS_VALIDATION_INTRADAY_LOOKBACK
        if timeframe.is_intraday
        else policy.BASIS_VALIDATION_LOOKBACK[timeframe]
    )
    bars = cache.get_raw_bars(
        cache_namespace,
        symbol,
        timeframe,
        max(coverage_start_ms, coverage_end_ms - int(lookback.total_seconds() * 1000)),
        coverage_end_ms - 1,
    )
    if not timeframe.is_intraday:
        return bars[-policy.BASIS_VALIDATION_BARS[timeframe]:]
    sessions = sorted({exchange_day_start(bar.timestamp, hours) for bar in bars})
    if not sessions:
        return []
    first_session = sessions[-policy.BASIS_VALIDATION_SESSIONS:][0]
    return [bar for bar in bars if bar.timestamp >= first_session]


def seam_validation_bars(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    coverage_start_ms: int,
    hours: TradingHours | None,
    revisable_start: datetime | None = None,
) -> list[Bar]:
    """
    Oldest cached bars compared against the provider before older bars are
    joined to them: first cached session intraday, first ten daily or four
    weekly bars.
    """
    lookback = (
        policy.BASIS_VALIDATION_INTRADAY_LOOKBACK
        if timeframe.is_intraday
        else policy.BASIS_VALIDATION_LOOKBACK[timeframe]
    )
    end_ms = coverage_start_ms + int(lookback.total_seconds() * 1000)
    if revisable_start is not None:
        end_ms = min(end_ms, datetime_to_ms(revisable_start) - 1)
    bars = cache.get_raw_bars(
        cache_namespace,
        symbol,
        timeframe,
        coverage_start_ms,
        end_ms,
    )
    if not timeframe.is_intraday:
        return bars[: policy.BASIS_VALIDATION_BARS[timeframe]]
    if not bars:
        return []
    first_session = exchange_day_start(bars[0].timestamp, hours)
    return [
        bar for bar in bars if exchange_day_start(bar.timestamp, hours) == first_session
    ]


def fetch_bar_range(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    start: datetime,
    end: datetime,
    *,
    coverage_end: datetime | None = None,
    replace_coverage: bool = False,
    replace_bars: bool = False,
    cancellation_event: threading.Event | None = None,
    on_history_progress: Callable[[int], None] | None = None,
) -> None:
    check_cancelled(cancellation_event)
    page_span = aggregator.history_page_span(timeframe)
    effective_end_ms = datetime_to_ms(end if coverage_end is None else coverage_end)
    if page_span is not None and end - start > page_span:
        fetch_bar_range_chunked(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_chunks(start, end, page_span),
            effective_end_ms,
            replace_coverage,
            cancellation_event,
            on_history_progress,
            replace_bars=replace_bars,
        )
        return
    new_bars = aggregator.fetch_bars(symbol, timeframe, start, end)
    start_ms = datetime_to_ms(start)
    if replace_bars:
        cache.replace_history_bars(cache_namespace, symbol, timeframe, start_ms, datetime_to_ms(end), new_bars)
    elif new_bars:
        cache.put_bars(
            cache_namespace, symbol, timeframe, new_bars, hours=aggregator.trading_hours(symbol),
        )
    if replace_coverage:
        check_cancelled(cancellation_event)
    coverage_writer = (
        cache.replace_bar_fetch_coverage
        if replace_coverage
        else cache.extend_bar_fetch_coverage
    )
    coverage_writer(
        cache_namespace,
        symbol,
        timeframe,
        start_ms,
        effective_end_ms,
    )
    if on_history_progress is not None:
        on_history_progress(start_ms)


def history_chunks(
    start: datetime,
    end: datetime,
    span: timedelta,
) -> list[tuple[datetime, datetime]]:
    """Split [start, end] into page-span chunks, newest first."""
    chunks: list[tuple[datetime, datetime]] = []
    chunk_end = end
    while chunk_end > start:
        chunk_start = max(start, chunk_end - span)
        chunks.append((chunk_start, chunk_end))
        chunk_end = chunk_start
    return chunks


def fetch_bar_range_chunked(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    chunks: list[tuple[datetime, datetime]],
    coverage_end_ms: int,
    replace_coverage: bool,
    cancellation_event: threading.Event | None,
    on_progress: Callable[[int], None] | None = None,
    *,
    replace_bars: bool = False,
) -> None:
    """
    Fetch newest-first chunks concurrently and commit them in order.

    Pool threads only call the provider; this thread owns the cache. Coverage
    grows only over the contiguous run of completed chunks ending at the range
    end, so it never claims an unfetched gap. On failure or cancellation, the
    run completed so far stays committed.
    """
    results: dict[int, list[Bar]] = {}
    in_flight: dict[Future[list[Bar]], int] = {}
    committed = 0
    next_chunk = 0
    replace_next = replace_coverage
    failure: Exception | None = None
    hours = aggregator.trading_hours(symbol)

    def commit_contiguous() -> None:
        nonlocal committed, replace_next
        while committed in results:
            bars = results.pop(committed)
            chunk_start, chunk_end = chunks[committed]
            chunk_start_ms = datetime_to_ms(chunk_start)
            if replace_bars:
                cache.replace_history_bars(
                    cache_namespace, symbol, timeframe, chunk_start_ms, datetime_to_ms(chunk_end), bars,
                )
            elif bars:
                cache.put_bars(cache_namespace, symbol, timeframe, bars, hours=hours)
            if replace_next:
                check_cancelled(cancellation_event)
            coverage_writer = (
                cache.replace_bar_fetch_coverage
                if replace_next
                else cache.extend_bar_fetch_coverage
            )
            coverage_writer(
                cache_namespace,
                symbol,
                timeframe,
                chunk_start_ms,
                coverage_end_ms,
            )
            replace_next = False
            committed += 1
            if on_progress is not None:
                on_progress(chunk_start_ms)

    def is_cancelled() -> bool:
        return cancellation_event is not None and cancellation_event.is_set()

    executor = ThreadPoolExecutor(max_workers=HISTORY_FETCH_WORKERS)
    try:
        while committed < len(chunks) and not is_cancelled():
            while (
                next_chunk < len(chunks)
                and next_chunk - committed < HISTORY_FETCH_WORKERS
            ):
                chunk_start, chunk_end = chunks[next_chunk]
                # Preserve the caller's request priority (foreground/background)
                # and tag each chunk with its commit index so rate limiters admit
                # newest chunks first rather than starving commit_contiguous().
                with background_request_order_scope(next_chunk):
                    future = executor.submit(
                        contextvars.copy_context().run,
                        aggregator.fetch_bars,
                        symbol,
                        timeframe,
                        chunk_start,
                        chunk_end,
                    )
                in_flight[future] = next_chunk
                next_chunk += 1
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                index = in_flight.pop(future)
                try:
                    results[index] = future.result()
                except Exception as exc:
                    failure = exc
            if failure is not None:
                break
            commit_contiguous()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    for future, index in in_flight.items():
        if not future.cancelled() and future.exception() is None:
            results[index] = future.result()
    commit_contiguous()
    if failure is not None and not (
        isinstance(failure, RequestCancelledError) and is_cancelled()
    ):
        raise failure
    check_cancelled(cancellation_event)


def _synthesize_cached(
    aggregator: Aggregator,
    raw_bars: list[Bar],
    timeframe: Timeframe,
    hours: TradingHours | None,
) -> list[Bar]:
    if hours is not None and hours.regular_session_only:
        raw_bars = [bar for bar in raw_bars if policy.is_regular_session_bar(bar, hours)]
    return aggregator.synthesize_cached_bars(raw_bars, timeframe, hours)


def _choose_synthesized_base_start(
    requested_start_ms: int,
    history_start: datetime,
    existing_first_timestamp: datetime | None,
    target_coverage_start_ms: int | None,
    target_coverage_is_legacy: bool,
    base_coverage_start: datetime | None,
    base_coverage_end: datetime | None,
    target_refresh_start: datetime | None,
) -> datetime | None:
    base_history_start = history_start
    target_covers_head = False
    if (
        existing_first_timestamp is not None
        and target_coverage_start_ms is not None
    ):
        target_covers_head = target_coverage_start_ms <= requested_start_ms
        if (
            target_covers_head
            and target_refresh_start is None
            and (base_coverage_start is None or not target_coverage_is_legacy)
        ):
            return None
        if target_covers_head and target_refresh_start is not None:
            base_history_start = max(history_start, target_refresh_start)

    preserved_target_covers_head = target_covers_head or (
        existing_first_timestamp is not None
        and existing_first_timestamp <= history_start
    )
    if (
        preserved_target_covers_head
        and base_coverage_start is not None
        and base_coverage_end is not None
    ):
        if target_refresh_start is None:
            base_history_start = max(history_start, base_coverage_start)
        elif base_history_start > base_coverage_end:
            base_history_start = max(history_start, base_coverage_end)
    return base_history_start


def _materialization_range(
    source_start_ms: int,
    source_end_ms: int,
    target_end_ms: int,
    target_coverage: tuple[int, int] | None,
    target_coverage_is_legacy: bool,
    has_existing_target: bool,
    hours: TradingHours | None,
) -> _MaterializationRange:
    rebuild_start_ms = source_start_ms
    if target_coverage is not None and not target_coverage_is_legacy:
        target_start_ms, previous_end_ms = target_coverage
        if source_start_ms >= target_start_ms:
            rebuild_start_ms = min(previous_end_ms, target_end_ms)
    aligned_start_ms = max(
        source_start_ms,
        datetime_to_ms(exchange_day_start(ms_to_datetime(rebuild_start_ms), hours)),
    )
    coverage_start_ms = min(
        aligned_start_ms,
        (
            target_coverage[0]
            if target_coverage is not None and has_existing_target
            else aligned_start_ms
        ),
    )
    return _MaterializationRange(
        aligned_start_ms,
        source_end_ms,
        coverage_start_ms,
        target_end_ms,
    )
