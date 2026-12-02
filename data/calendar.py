"""
data/calendar.py

Trading calendar utilities for SimpleChart.

Two responsibilities:
  1. Estimate the bars in a day-count for a given timeframe and declared hours.

  2. Resolve an AVWAP anchor timestamp to a bar index in the current loaded
     series. Anchors are stored as UTC timestamps; the indicator kernel needs
     an integer index into the bar array.

"""

import bisect
import math
from datetime import date, datetime, timedelta
from data.models import Timeframe
from data.session import MARKET_TIMEZONE as MARKET_TIMEZONE, daily_bar_date
from data.timestamps import datetime_to_ms
from data.trading_hours import US_EQUITY, TradingHours


def session_date_anchor(session_date: date, timeframe: Timeframe) -> date:
    """Return the date anchor used to identify a daily or weekly bar."""
    if timeframe == Timeframe.WEEKLY:
        return session_date - timedelta(days=session_date.weekday())
    return session_date


def bar_session_key(
    timestamp: datetime, timeframe: Timeframe, hours: TradingHours | None = None,
) -> int | date:
    """Return UTC milliseconds for intraday or a session date anchor for EOD bars."""
    if timeframe.is_intraday:
        return datetime_to_ms(timestamp)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Bar timestamps must be timezone-aware.")
    return session_date_anchor(daily_bar_date(timestamp, hours), timeframe)


def bars_for_n_days(n_days: int, timeframe: Timeframe, hours: TradingHours | None = None) -> int:
    """Estimate bars using nominal session lengths, defaulting to the US equity session."""
    if n_days <= 0:
        raise ValueError(f"n_days must be positive, got {n_days}")

    hours = US_EQUITY if hours is None else hours
    if timeframe == Timeframe.WEEKLY:
        return math.ceil(n_days / len(hours.weekdays))
    bar_minutes = timeframe.minutes
    if bar_minutes is None:
        return n_days
    return max(1, n_days * hours.duration_minutes // bar_minutes)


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
