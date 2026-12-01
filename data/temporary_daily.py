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
from data.provider.base import HistoryUnavailableError, RequestCancelledError, UnsupportedTimeframeError, background_requests
from data.session import (
    DAILY_SETTLEMENT_DELAY,
    REGULAR_SESSION_OPEN,
    SessionKind,
    daily_read_end,
    intraday_session_dates,
    regular_session_close,
    session_kind,
    uses_regular_equity_session,
)
from data.timestamps import ms_to_datetime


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


def _recent_finished_sessions(kind: SessionKind, endpoint: datetime) -> list[_Session]:
    sessions: list[_Session] = []
    day = endpoint.astimezone(kind.zone).date()
    while len(sessions) < _LOOKBACK_SESSIONS:
        if kind == SessionKind.CRYPTO or day.weekday() < 5:
            midnight = datetime.combine(day, time.min, tzinfo=kind.zone)
            if kind == SessionKind.FUTURES:
                start = midnight - timedelta(hours=6)
                end = midnight + timedelta(hours=18)
                last_slot = midnight + timedelta(hours=16, minutes=55)
            elif kind == SessionKind.CRYPTO:
                start, end = midnight, midnight + _DAY
                last_slot = end - timedelta(minutes=5)
            else:
                start = datetime.combine(day, REGULAR_SESSION_OPEN, tzinfo=kind.zone)
                end = datetime.combine(day, regular_session_close(day), tzinfo=kind.zone)
                last_slot = end - timedelta(minutes=5)
            # Wait for the last 5m bar to be final: a built bar is kept.
            if endpoint >= end + DAILY_SETTLEMENT_DELAY:
                sessions.append(_Session(day, midnight.astimezone(UTC), start, end, last_slot))
        day -= _DAY
    return sessions[::-1]


def _build_bars(
    symbol: str,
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
    if session_kind(symbol) != SessionKind.FUTURES or not complete:
        return list(complete.values())

    # Only complete sessions add daily anchors. Part A then rolls any
    # preceding closure or weekend bars into the next available anchor.
    anchors = sorted([*daily, *complete.values()], key=lambda bar: bar.timestamp)
    dates = intraday_session_dates(
        np.array([_ms(bar.timestamp) for bar in bars], dtype=np.int64), symbol, anchors,
    ).tolist()
    groups: dict[date, list[Bar]] = {day: [] for day in complete}
    for day, bar in zip(dates, bars, strict=True):
        if day in groups:
            groups[day].append(bar)
    return [combine_bars(groups[day], timestamp=bar.timestamp) for day, bar in complete.items()]


def refresh_temporary_daily_bars(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    now: datetime,
    cancellation: Event | None,
) -> None:
    kind = session_kind(symbol)
    if kind == SessionKind.EASTERN and not uses_regular_equity_session(symbol):
        return
    oldest = cache.oldest_cached_timestamp(cache_namespace, symbol, Timeframe.DAILY)
    if oldest is None:
        return
    try:
        endpoint = aggregator.latest_history_end(Timeframe.MIN5, now)
    except UnsupportedTimeframeError:
        return
    oldest_day = ms_to_datetime(oldest).date()
    sessions = [session for session in _recent_finished_sessions(kind, endpoint) if session.day > oldest_day]
    if not sessions:
        return
    daily = cache.get_bars(
        cache_namespace, symbol, Timeframe.DAILY, _utc_day_ms(sessions[0].day),
        max(_ms(daily_read_end(symbol, now)), _utc_day_ms(sessions[-1].day + _DAY) - 1),
    )
    present = {bar.timestamp.astimezone(UTC).date() for bar in daily}
    missing = [session for session in sessions if session.day not in present]
    if not missing or (cancellation is not None and cancellation.is_set()):
        return
    deferred = cache.deferred_temporary_daily_dates(cache_namespace, symbol, _ms(now))
    attempts = [session for session in missing if _utc_day_ms(session.day) not in deferred]
    if not attempts:
        return
    start = attempts[0].start
    if kind == SessionKind.FUTURES:
        for session in reversed(sessions[:sessions.index(attempts[0])]):
            if session.day in present:
                break
            start = session.start
        if start.weekday() == 6:
            start -= 2 * _DAY
    try:
        with background_requests(cancellation) if cancellation is not None else nullcontext():
            bars = aggregator.fetch_bars(symbol, Timeframe.MIN5, start.astimezone(UTC), endpoint)
        if cancellation is not None and cancellation.is_set():
            return
        built = _build_bars(symbol, attempts, bars, daily)
    except HistoryUnavailableError:
        built = []
    except RequestCancelledError:
        return
    except Exception as exc:
        _LOGGER.debug("Building temporary daily bars for %s failed: %s", symbol, describe(exc))
        built = []
    if cancellation is None or not cancellation.is_set():
        cache.store_temporary_daily_bars(
            cache_namespace, symbol, [_ms(session.stamp) for session in attempts],
            _ms(now + _RETRY_DELAY), built, cancellation,
        )


def _utc_day_ms(day: date) -> int:
    return _ms(datetime.combine(day, time.min, tzinfo=UTC))


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)
