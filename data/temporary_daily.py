import logging
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from threading import Event

import numpy as np

from data.aggregator import Aggregator, combine_bars
from data.cache import Cache
from data.errors import describe
from data.models import Bar, Timeframe
from data.provider.base import (
    HistoryUnavailableError,
    RequestCancelledError,
    UnsupportedTimeframeError,
    cancellable_requests,
)
from data.session import DAILY_SETTLEMENT_DELAY, daily_bar_date, daily_date_start, daily_read_end, intraday_session_dates
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import TradingHours


_LOGGER = logging.getLogger(__name__)
_DAY = timedelta(days=1)
_RETRY_DELAY = timedelta(hours=1)
_LOOKBACK_SESSIONS = 5


@dataclass(frozen=True)
class _Session:
    day: date
    stamp: datetime
    start: datetime
    end: datetime
    last_slot: datetime


def _recent_finished_sessions(hours: TradingHours, endpoint: datetime) -> list[_Session]:
    sessions: list[_Session] = []
    day = endpoint.astimezone(hours.timezone).date()
    while len(sessions) < _LOOKBACK_SESSIONS:
        if day.weekday() in hours.weekdays:
            midnight = datetime.combine(day, time.min, tzinfo=hours.timezone)
            open_day = day - _DAY if hours.open_previous_day else day
            start = datetime.combine(open_day, hours.open, tzinfo=hours.timezone)
            close = hours.close_on(day)
            scheduled_close = datetime.combine(day, close, tzinfo=hours.timezone)
            if scheduled_close <= start:
                scheduled_close += _DAY
            last_slot = scheduled_close - hours.closing_gap - timedelta(minutes=5)
            # Evening sessions accept bars until rollover, including the hour after close.
            end = (
                datetime.combine(day, hours.rollover, tzinfo=hours.timezone)
                if hours.open_previous_day else scheduled_close
            )
            # Wait for the last 5m bar to be final: a built bar is kept.
            if endpoint >= end + DAILY_SETTLEMENT_DELAY:
                sessions.append(_Session(day, midnight.astimezone(UTC), start, end, last_slot))
        day -= _DAY
    return sessions[::-1]


def _build_bars(
    hours: TradingHours,
    sessions: list[_Session],
    bars: list[Bar],
    daily: list[Bar],
) -> list[Bar]:
    complete: dict[date, Bar] = {}
    for session in sessions:
        window = [bar for bar in bars if session.start <= bar.timestamp < session.end]
        if (
            window
            and window[0].timestamp <= session.start + timedelta(minutes=30)
            and window[-1].timestamp >= session.last_slot
        ):
            complete[session.day] = combine_bars(window, timestamp=session.stamp)
    if not hours.open_previous_day or not complete:
        return list(complete.values())

    # Only complete sessions add daily anchors; intraday_session_dates then
    # rolls any preceding closure or weekend bars into the next available anchor.
    anchors = sorted([*daily, *complete.values()], key=lambda bar: bar.timestamp)
    dates = intraday_session_dates(
        np.array([datetime_to_ms(bar.timestamp) for bar in bars], dtype=np.int64), hours, anchors,
    ).tolist()
    groups: dict[date, list[Bar]] = {day: [] for day in complete}
    for day, bar in zip(dates, bars, strict=True):
        if day in groups:
            groups[day].append(bar)
    return [combine_bars(groups[day], timestamp=bar.timestamp) for day, bar in complete.items()]


def _cached_five_minute_bars(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    hours: TradingHours,
    attempt_day: date,
    now: datetime,
    start_ms: int,
    end_ms: int,
    settled_ms: int,
) -> list[Bar] | None:
    """The current session's own 5m rows cannot predate a later ex-date, so they share the daily basis.
    An empty settled range is safe to reuse because basis adjustments only rescale existing bars."""
    coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, Timeframe.MIN5)
    if coverage is None or coverage[0] > start_ms or coverage[1] < settled_ms:
        return None
    cached = cache.get_raw_bars(cache_namespace, symbol, Timeframe.MIN5, start_ms, end_ms - 1)
    if not cached or attempt_day == hours.session_date(now):
        return cached
    return None


def refresh_temporary_daily_bars(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    now: datetime,
    cancellation: Event | None,
) -> None:
    hours = aggregator.trading_hours(symbol)
    if hours is None:
        return
    oldest = cache.oldest_cached_timestamp(cache_namespace, symbol, Timeframe.DAILY)
    if oldest is None:
        return
    try:
        endpoint = aggregator.latest_history_end(Timeframe.MIN5, now)
    except UnsupportedTimeframeError:
        return
    oldest_day = daily_bar_date(ms_to_datetime(oldest), hours)
    sessions = [session for session in _recent_finished_sessions(hours, endpoint) if session.day > oldest_day]
    if not sessions:
        return
    daily = cache.get_bars(
        cache_namespace, symbol, Timeframe.DAILY, datetime_to_ms(daily_date_start(sessions[0].day, hours)),
        max(datetime_to_ms(daily_read_end(hours, now)), datetime_to_ms(daily_date_start(sessions[-1].day + _DAY, hours)) - 1),
    )
    present = {daily_bar_date(bar.timestamp, hours) for bar in daily}
    missing = [session for session in sessions if session.day not in present]
    if not missing or (cancellation is not None and cancellation.is_set()):
        return
    deferred = cache.deferred_temporary_daily_dates(cache_namespace, symbol, datetime_to_ms(now), hours)
    attempts = [session for session in missing if session.day not in deferred]
    if not attempts:
        return
    start = attempts[0].start
    if hours.open_previous_day:
        for session in reversed(sessions[:sessions.index(attempts[0])]):
            if session.day in present:
                break
            start = session.start
        while start.weekday() not in hours.weekdays:
            start -= _DAY
    start_utc = start.astimezone(UTC)
    end_utc = attempts[-1].end.astimezone(UTC)
    start_ms = datetime_to_ms(start_utc)
    end_ms = datetime_to_ms(end_utc)
    settled_ms = datetime_to_ms(end_utc + DAILY_SETTLEMENT_DELAY)
    bars = _cached_five_minute_bars(
        cache, cache_namespace, symbol, hours, attempts[0].day, now, start_ms, end_ms, settled_ms,
    )
    try:
        if bars is None:
            with cancellable_requests(cancellation) if cancellation is not None else nullcontext():
                bars = aggregator.fetch_bars(symbol, Timeframe.MIN5, start_utc, endpoint)
        if cancellation is not None and cancellation.is_set():
            return
        built = _build_bars(hours, attempts, bars, daily)
    except HistoryUnavailableError:
        built = []
    except RequestCancelledError:
        return
    except Exception as exc:
        _LOGGER.debug("Building temporary daily bars for %s failed: %s", symbol, describe(exc))
        built = []
    if cancellation is None or not cancellation.is_set():
        cache.store_temporary_daily_bars(
            cache_namespace, symbol, [session.stamp for session in attempts],
            datetime_to_ms(now + _RETRY_DELAY), built, cancellation, hours,
        )
