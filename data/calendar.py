"""
data/calendar.py

Trading calendar utilities for SimpleChart.

Two responsibilities:
  1. Estimate the bars in a day-count for a given timeframe and symbol.

  2. Resolve an AVWAP anchor timestamp to a bar index in the current loaded
     series. Anchors are stored as UTC timestamps; the indicator kernel needs
     an integer index into the bar array.

"""

import bisect
import math
from datetime import date, datetime, timedelta, timezone
from data.models import Timeframe
from data.session import MARKET_TIMEZONE as MARKET_TIMEZONE
from data.session import REGULAR_SESSION_MINUTES, SessionKind, session_kind


# NYSE regular session: 9:30 AM – 4:00 PM ET = 390 minutes.
# Bar count for one complete trading day at each intraday timeframe.
# DAILY = 1 bar per day, WEEKLY = 1 bar per week (handled separately below).
_BARS_PER_TRADING_DAY: dict[Timeframe, int] = {
    Timeframe.MIN1:   REGULAR_SESSION_MINUTES // 1,    # 390 — internal use, base for MIN39 aggregation
    Timeframe.MIN5:   REGULAR_SESSION_MINUTES // 5,    # 78
    Timeframe.MIN15:  REGULAR_SESSION_MINUTES // 15,   # 26
    Timeframe.MIN30:  REGULAR_SESSION_MINUTES // 30,   # 13
    Timeframe.MIN39:  REGULAR_SESSION_MINUTES // 39,   # 10
    Timeframe.MIN65:  REGULAR_SESSION_MINUTES // 65,   # 6
    Timeframe.DAILY:  1,
}

_TRADING_DAYS_PER_WEEK = 5


def session_date_anchor(session_date: date, timeframe: Timeframe) -> date:
    """Return the date anchor used to identify a daily or weekly bar."""
    if timeframe == Timeframe.WEEKLY:
        return session_date - timedelta(days=session_date.weekday())
    return session_date


def bar_session_key(timestamp: datetime, timeframe: Timeframe) -> int | date:
    """Return UTC milliseconds for intraday or a UTC date anchor for EOD bars."""
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Bar timestamps must be timezone-aware.")
    if timeframe.is_intraday:
        return int(timestamp.timestamp() * 1000)
    utc_date = timestamp.astimezone(timezone.utc).date()
    return session_date_anchor(utc_date, timeframe)


def bars_for_n_days(n_days: int, timeframe: Timeframe, symbol: str | None = None) -> int:
    """Estimate bars using nominal session lengths, defaulting to the US equity session."""
    if n_days <= 0:
        raise ValueError(f"n_days must be positive, got {n_days}")

    kind = SessionKind.EASTERN if symbol is None else session_kind(symbol)
    if timeframe == Timeframe.WEEKLY:
        days_per_week = 7 if kind == SessionKind.CRYPTO else _TRADING_DAYS_PER_WEEK
        return math.ceil(n_days / days_per_week)

    if kind != SessionKind.EASTERN:
        bar_minutes = timeframe.minutes
        if bar_minutes is not None:
            return max(1, n_days * kind.duration_minutes // bar_minutes)
    return n_days * _BARS_PER_TRADING_DAY[timeframe]


def timestamp_ms_to_bar_index(
    timestamp_ms: int,
    bar_timestamps_ms: list[int],
) -> int:
    """
    Return the bar index corresponding to a UTC millisecond timestamp.

    bar_timestamps_ms is the list of bar open timestamps for the currently
    loaded series, in UTC milliseconds, sorted oldest-first.

    Uses bisect_right: returns the index of the last bar whose timestamp is
    <= anchor_ts_ms. If the anchor lands inside a coarser bar (for example a
    5m anchor viewed on the daily chart), that containing bar is the AVWAP
    start index.

    Edge cases:
      - Anchor predates all loaded bars: returns 0. The controller is
        responsible for fetching far enough back, but 0 is a safe fallback.
      - Anchor is far beyond the newest loaded bar, when the previous interval
        gives enough information to identify that, returns len(bar_timestamps_ms).
        The chart layer treats this anchor as not yet drawable.
    """
    if not bar_timestamps_ms:
        return 0
    idx = bisect.bisect_right(bar_timestamps_ms, timestamp_ms) - 1
    if idx < 0:
        return 0
    if idx == len(bar_timestamps_ms) - 1 and timestamp_ms > bar_timestamps_ms[-1]:
        if len(bar_timestamps_ms) == 1:
            return idx
        last_step = bar_timestamps_ms[-1] - bar_timestamps_ms[-2]
        if last_step > 0 and timestamp_ms >= bar_timestamps_ms[-1] + last_step:
            return len(bar_timestamps_ms)
    return idx
