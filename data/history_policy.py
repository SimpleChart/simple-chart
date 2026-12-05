"""
data/history_policy.py

History-window, coverage, rewind, basis-change, and live-refresh policy rules
for bar caching and display. Most functions are pure; display_history_start,
older_history_exhausted, and needs_history_backfill read from Cache.

No Qt, network, or application-layer dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction

from data.adjustment import BasisChangeRecord
from data.aggregator import Aggregator
from data.cache import Cache
from data.calendar import bars_for_n_days, session_date_anchor
from data.models import CHART_TIMEFRAMES, Bar, Timeframe
from data.provider.base import UnsupportedTimeframeError
from data.session import (
    DAILY_SETTLEMENT_DELAY,
    MARKET_TIMEZONE,
    completed_week_start,
    daily_date_start,
    daily_session_is_settled,
    exchange_day_start,
    expected_last_session_bar_start,
    first_session_open_at_or_after,
    is_regular_session_timestamp,
    latest_expected_regular_session,
    regular_session_settled_at,
)
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import US_EQUITY, TradingHours

DEFAULT_LOOKBACK_DAYS = 600
DAILY_HISTORY_START = datetime(2016, 1, 1, tzinfo=timezone.utc)
MAX_RECENT_WINDOW_DAYS = 125
# Bars shown by the initial view of a freshly loaded chart.
INITIAL_VISIBLE_BARS = 200
# Opening span (trading sessions) for a carried timeframe-switch date: target
# session plus two sessions on each side.
CARRIED_DATE_SESSIONS = 5
_DEFAULT_RIGHT_MARGIN_BARS = 5

# Maximum elapsed age of cached coverage to draw before the network sync.
CACHED_FIRST_MAX_AGE_INTRADAY = timedelta(days=5)
CACHED_FIRST_MAX_AGE_DAILY = timedelta(days=10)
CACHED_FIRST_MAX_AGE_WEEKLY = timedelta(days=14)

OLDEST_HISTORY_START = datetime(1900, 1, 1, tzinfo=timezone.utc)
OLDER_HISTORY_CHUNK = timedelta(days=120)
# A chunk's span less session alignment (weekends, holidays): coverage this
# far older than its oldest bar means an older request returned nothing.
EMPTY_OLDER_SPAN = OLDER_HISTORY_CHUNK - timedelta(days=7)
# Below every bar timestamp (UTC ms), including history before 1970.
OLDEST_TIMESTAMP_MS = -(2**63)

LIVE_REFRESH_GRACE = DAILY_SETTLEMENT_DELAY + timedelta(minutes=1)

# Records of one split or dividend found on different timeframes measure
# its ratio from different bars; within this relative tolerance they are
# the same event and share one answer.
SAME_BASIS_EVENT_TOLERANCE = 2e-3
BASIS_VALIDATION_SESSIONS = 2
BASIS_VALIDATION_BARS: dict[Timeframe, int] = {
    Timeframe.DAILY: 10,
    Timeframe.WEEKLY: 4,
}
BASIS_VALIDATION_INTRADAY_LOOKBACK = timedelta(days=10)
BASIS_VALIDATION_LOOKBACK: dict[Timeframe, timedelta] = {
    Timeframe.DAILY: timedelta(days=31),
    Timeframe.WEEKLY: timedelta(days=60),
}


def session_days_to_calendar_days(session_days: float, *, margin: int = 7) -> int:
    """Convert trading-session count to calendar days with weekend and holiday slack."""
    return math.ceil(session_days * 7 / 5) + margin


def bar_span(timeframe: Timeframe) -> timedelta:
    if timeframe == Timeframe.WEEKLY:
        return timedelta(days=7)
    if timeframe == Timeframe.DAILY:
        return timedelta(days=1)
    minutes = timeframe.minutes
    assert minutes is not None
    return timedelta(minutes=minutes)


def is_regular_session_bar(bar: Bar, hours: TradingHours = US_EQUITY) -> bool:
    return is_regular_session_timestamp(bar.timestamp, hours)


def history_start(
    timeframe: Timeframe,
    aggregator: Aggregator,
    end: datetime,
    hours: TradingHours | None,
) -> datetime:
    """
    Start of the history window ending at end. Intraday windows start at the
    first session open at or after the lookback cutoff, so a window never
    begins inside a session and splits a synthesized period.
    """
    desired = (
        end - timedelta(days=DEFAULT_LOOKBACK_DAYS)
        if timeframe.is_intraday
        else DAILY_HISTORY_START
    )
    provider_limit = aggregator.earliest_history_start(timeframe, end)
    cutoff = desired if provider_limit is None else max(desired, provider_limit)
    if not timeframe.is_intraday:
        return cutoff
    return first_session_open_at_or_after(cutoff, hours)


def carried_display_start(
    target: date,
    timeframe: Timeframe,
    hours: TradingHours | None,
) -> datetime | None:
    """
    Earliest display start needed to open timeframe centred on target at the
    carried-date opening width without hitting the left-edge older-history
    threshold.
    """
    if not timeframe.is_intraday:
        return None
    bars_per_session = bars_for_n_days(1, timeframe)
    opening_sessions = max(
        float(CARRIED_DATE_SESSIONS),
        (INITIAL_VISIBLE_BARS + _DEFAULT_RIGHT_MARGIN_BARS) / bars_per_session,
    )
    lookback_days = session_days_to_calendar_days(opening_sessions * 1.5)
    return daily_date_start(target - timedelta(days=lookback_days), hours)


def display_history_start(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    fetch_start: datetime,
    end: datetime,
    hours: TradingHours | None,
    *,
    earliest_display_start: datetime | None = None,
) -> datetime:
    """
    Start of the bars a chart shows once its history from fetch_start has been
    fetched: the first session open of contiguously fetched cached history when
    it reaches back past fetch_start, floored at the intraday lookback cutoff
    (or earliest_display_start when earlier).
    """
    if not timeframe.is_intraday:
        return fetch_start
    coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, timeframe)
    fetch_start_ms = datetime_to_ms(fetch_start)
    if coverage is None or not coverage[0] < fetch_start_ms <= coverage[1]:
        return fetch_start
    cutoff = end - timedelta(days=DEFAULT_LOOKBACK_DAYS)
    if earliest_display_start is not None and earliest_display_start < cutoff:
        cutoff = earliest_display_start
    floor = first_session_open_at_or_after(cutoff, hours)
    coverage_start = first_session_open_at_or_after(
        ms_to_datetime(coverage[0]),
        hours,
    )
    return min(fetch_start, max(floor, coverage_start))


def history_end(
    timeframe: Timeframe,
    aggregator: Aggregator,
    end: datetime,
) -> datetime:
    return aggregator.latest_history_end(timeframe, end)


def refresh_history_starts(
    aggregator: Aggregator,
    symbol: str,
    now: datetime,
) -> dict[Timeframe, datetime]:
    """
    history_start of every chart timeframe the route serves and of each base
    timeframe it synthesizes from.
    """
    hours = aggregator.trading_hours(symbol)
    starts: dict[Timeframe, datetime] = {}
    for timeframe in CHART_TIMEFRAMES:
        try:
            native = aggregator.native_timeframe(timeframe)
        except UnsupportedTimeframeError:
            continue
        for fetched in (timeframe, native):
            starts[fetched] = history_start(
                fetched,
                aggregator,
                history_end(fetched, aggregator, now),
                hours,
            )
    return starts


def rewind_boundaries(
    history_starts: Mapping[Timeframe, datetime],
) -> dict[Timeframe, int]:
    """
    UTC ms from which a symbol refresh replaces each timeframe's cached bars:
    its history start, or for weekly bars the first week start at or after
    it, so the week bar the refill does not request is kept.
    """
    boundaries: dict[Timeframe, int] = {}
    for timeframe, start in history_starts.items():
        boundary = start
        if timeframe == Timeframe.WEEKLY:
            boundary = completed_week_start(start)
            if boundary != start:
                # Wall-clock arithmetic in the exchange time zone keeps the
                # next week start at local midnight across daylight saving.
                boundary = (
                    boundary.astimezone(MARKET_TIMEZONE) + timedelta(weeks=1)
                ).astimezone(start.tzinfo)
        boundaries[timeframe] = datetime_to_ms(boundary)
    return boundaries


def recent_history_start(
    timeframe: Timeframe,
    full_history_start: datetime,
    end: datetime,
    lookback_bars: int = 0,
    *,
    hours: TradingHours | None,
    visible_bars: int = INITIAL_VISIBLE_BARS,
) -> datetime:
    """
    Start of the recent window that fills the chart's initial view plus
    lookback_bars (capped at MAX_RECENT_WINDOW_DAYS), aligned to a session day.
    """
    bars_per_session = bars_for_n_days(1, timeframe)
    view_days = math.ceil(visible_bars / bars_per_session)
    total_days = math.ceil((visible_bars + lookback_bars) / bars_per_session)
    view_calendar_days = session_days_to_calendar_days(view_days)
    calendar_days = max(
        view_calendar_days,
        min(session_days_to_calendar_days(total_days), MAX_RECENT_WINDOW_DAYS),
    )
    return max(
        full_history_start,
        exchange_day_start(end - timedelta(days=calendar_days), hours),
    )


def older_history_start(
    timeframe: Timeframe,
    displayed_start: datetime,
    bars_wanted: int,
    hours: TradingHours | None,
) -> datetime:
    """
    Start of the next older chunk: intraday at least OLDER_HISTORY_CHUNK
    before displayed_start (more when the view wants more bars), at a
    session open; daily and weekly everything (they are one request).
    """
    if not timeframe.is_intraday:
        return OLDEST_HISTORY_START
    days = session_days_to_calendar_days(bars_wanted / bars_for_n_days(1, timeframe))
    span = max(OLDER_HISTORY_CHUNK, timedelta(days=days))
    return first_session_open_at_or_after(displayed_start - span, hours)


def older_history_exhausted(
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    coverage: tuple[int, int],
    floor_ms: int,
) -> bool:
    """
    True when no older history can be fetched: coverage reaches the
    provider's floor, or an older request returned nothing.
    """
    if coverage[0] <= floor_ms:
        return True
    oldest = cache.oldest_cached_timestamp(
        cache_namespace,
        symbol,
        timeframe,
        coverage[0],
    )
    if oldest is None:
        return True
    return oldest - coverage[0] >= EMPTY_OLDER_SPAN.total_seconds() * 1000


def is_legacy_target_coverage(
    aggregator: Aggregator,
    timeframe: Timeframe,
    target_coverage: tuple[int, int],
    hours: TradingHours | None,
) -> bool:
    previous_end_ms = target_coverage[1]
    previous_end = ms_to_datetime(previous_end_ms)
    aligned_previous_end_ms = datetime_to_ms(
        aggregator.completed_history_end(timeframe, previous_end, hours)
    )
    return aligned_previous_end_ms != previous_end_ms


def needs_history_backfill(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    full_history_start: datetime,
    recent_start: datetime,
) -> bool:
    """
    True when a load should render its recent window before fetching older
    history: the provider pages history by date and the fetched timeframe's
    cache does not reach the history start.
    """
    if not timeframe.is_intraday or recent_start <= full_history_start:
        return False
    if aggregator.history_page_span(timeframe) is None:
        return False
    history_start_ms = datetime_to_ms(full_history_start)
    fetched_timeframe = aggregator.native_timeframe(timeframe)
    coverage = cache.get_bar_fetch_coverage(
        cache_namespace,
        symbol,
        fetched_timeframe,
    )
    if coverage is not None and coverage[0] <= history_start_ms:
        return False
    if fetched_timeframe != timeframe:
        target_coverage = cache.get_bar_fetch_coverage(
            cache_namespace,
            symbol,
            timeframe,
        )
        if target_coverage is not None and (
            target_coverage[0] <= history_start_ms
            or is_legacy_target_coverage(
                aggregator,
                timeframe,
                target_coverage,
                aggregator.trading_hours(symbol),
            )
        ):
            return False
    return True


def can_draw_cached_first(
    aggregator: Aggregator,
    cache: Cache,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    full_history_start: datetime,
    recent_start: datetime,
    end: datetime,
    *,
    explicit_history_start: datetime | None = None,
) -> bool:
    """
    True when cached bars for timeframe can be drawn immediately before the
    network sync (rules 1-5, coverage metadata only). Callers check rule 6
    (bar count) on the display read.
    """
    if explicit_history_start is not None:
        return False
    if needs_history_backfill(
        aggregator,
        cache,
        cache_namespace,
        symbol,
        timeframe,
        full_history_start,
        recent_start,
    ):
        return False
    history_start_ms = datetime_to_ms(full_history_start)
    coverage = cache.get_bar_fetch_coverage(cache_namespace, symbol, timeframe)
    if coverage is None or coverage[0] > history_start_ms:
        return False
    base_timeframe = aggregator.native_timeframe(timeframe)
    if base_timeframe != timeframe:
        hours = aggregator.trading_hours(symbol)
        if is_legacy_target_coverage(aggregator, timeframe, coverage, hours):
            return False
        base_coverage = cache.get_bar_fetch_coverage(
            cache_namespace, symbol, base_timeframe,
        )
        if base_coverage is None or base_coverage[0] > history_start_ms:
            return False
    max_age = (
        CACHED_FIRST_MAX_AGE_INTRADAY
        if timeframe.is_intraday
        else (
            CACHED_FIRST_MAX_AGE_DAILY
            if timeframe == Timeframe.DAILY
            else CACHED_FIRST_MAX_AGE_WEEKLY
        )
    )
    return end - ms_to_datetime(coverage[1]) <= max_age


def exchange_week_start(hours: TradingHours, moment: datetime) -> datetime:
    """No later than the stamp of the exchange's week containing moment."""
    day = moment.astimezone(hours.timezone).date()
    return daily_date_start(session_date_anchor(day, Timeframe.WEEKLY), hours)


def revisable_daily_start(
    hours: TradingHours | None,
    timeframe: Timeframe,
    endpoint: datetime,
) -> datetime | None:
    if timeframe != Timeframe.DAILY or hours is None or hours == US_EQUITY:
        return None
    day = endpoint.astimezone(hours.timezone).date() - timedelta(days=3)
    return daily_date_start(day, hours)


def completed_coverage_end(
    hours: TradingHours | None,
    timeframe: Timeframe,
    endpoint: datetime,
    completed_end: datetime,
) -> datetime:
    revisable_start = revisable_daily_start(hours, timeframe, endpoint)
    if revisable_start is not None:
        return revisable_start
    if timeframe != Timeframe.DAILY or hours is None or not hours.regular_session_only:
        return completed_end
    if not daily_session_is_settled(endpoint, hours):
        return completed_end
    session_date, _ = latest_expected_regular_session(endpoint, hours)
    return regular_session_settled_at(
        timeframe,
        session_date,
        endpoint.tzinfo,
        hours,
    )


def cached_tail_refresh_start(
    aggregator: Aggregator,
    symbol: str,
    timeframe: Timeframe,
    full_history_start: datetime,
    coverage_end: datetime,
    newest_cached: datetime | None,
    endpoint: datetime,
) -> datetime | None:
    hours = aggregator.trading_hours(symbol)
    coverage_overlap = aggregator.refresh_start(timeframe, coverage_end, hours)
    if timeframe == Timeframe.WEEKLY or hours is None or not hours.regular_session_only:
        return coverage_overlap

    session_date, session_active = latest_expected_regular_session(endpoint, hours)
    if session_active:
        return coverage_overlap

    expected_last_bar = expected_last_session_bar_start(
        timeframe,
        session_date,
        endpoint.tzinfo,
        hours,
    )
    settled_at = regular_session_settled_at(
        timeframe,
        session_date,
        endpoint.tzinfo,
        hours,
    )
    coverage_is_settled = (
        coverage_end >= settled_at
        if timeframe == Timeframe.DAILY
        else coverage_end > settled_at
    )
    if (
        newest_cached is not None
        and newest_cached >= expected_last_bar
        and coverage_is_settled
    ):
        return None
    if newest_cached is None:
        if timeframe == Timeframe.DAILY:
            return max(full_history_start, min(coverage_overlap, expected_last_bar))
        return coverage_overlap
    newest_overlap = aggregator.refresh_start(timeframe, newest_cached, hours)
    return max(full_history_start, min(coverage_overlap, newest_overlap))


def live_refresh_due(hours: TradingHours | None, endpoint: datetime) -> bool:
    """Whether the chart can have new bars up to the provider's endpoint."""
    if hours is None or not hours.regular_session_only:
        return True
    local = endpoint.astimezone(hours.timezone)
    session_open = datetime.combine(local.date(), hours.open, tzinfo=hours.timezone)
    session_close = datetime.combine(
        local.date(), hours.close_on(local.date()), tzinfo=hours.timezone,
    )
    return local.weekday() in hours.weekdays and session_open <= local < session_close + LIVE_REFRESH_GRACE


def dependent_timeframes(
    aggregator: Aggregator,
    timeframe: Timeframe,
) -> list[Timeframe]:
    """
    Timeframes whose cached bars are built from, or summarize the same
    sessions as, timeframe and go stale with it: synthesized timeframes for
    their base, and weekly for daily.
    """
    if timeframe == Timeframe.DAILY:
        return [Timeframe.WEEKLY]
    dependents: list[Timeframe] = []
    for candidate in CHART_TIMEFRAMES:
        try:
            native = aggregator.native_timeframe(candidate)
        except UnsupportedTimeframeError:
            continue
        if candidate != timeframe and native == timeframe:
            dependents.append(candidate)
    return dependents


def basis_change_message(symbol: str, record: BasisChangeRecord) -> str:
    cause = ""
    if record.volume_factor != 1.0:
        split = Fraction(record.volume_factor).limit_denominator(100)
        cause = f" for a {split.numerator}-for-{split.denominator} split"
    return (
        f"{symbol}'s price history was adjusted by its data source{cause} "
        f"(older prices \u00d7 {record.ratio:.4g}). Cached history "
        "older than the source still provides is on the old basis. Rescale "
        "it to match (keeps it), or discard it?"
    )
