import re
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from enum import Enum
from typing import cast
from zoneinfo import ZoneInfo

import numpy as np

from data.models import Bar, Timeframe


MARKET_TIMEZONE = ZoneInfo("America/New_York")
REGULAR_SESSION_OPEN = time(9, 30)
REGULAR_SESSION_CLOSE = time(16, 0)
REGULAR_SESSION_MINUTES = 390
DAILY_SETTLEMENT_DELAY = timedelta(minutes=5)
_REGULAR_EQUITY_SYMBOL = re.compile(r"[A-Z]{1,5}")
_CRYPTO_PAIR = re.compile(r"[A-Z0-9]+-(?:USD|EUR|GBP|JPY|CAD|AUD)")


class SessionKind(Enum):
    zone: tzinfo
    rollover_hours: int
    duration_minutes: int

    EASTERN = (MARKET_TIMEZONE, 0, REGULAR_SESSION_MINUTES)
    FUTURES = (MARKET_TIMEZONE, 6, 23 * 60)
    CRYPTO = (UTC, 0, 24 * 60)

    def __init__(self, zone: tzinfo, rollover_hours: int, duration_minutes: int) -> None:
        self.zone = zone
        self.rollover_hours = rollover_hours
        self.duration_minutes = duration_minutes

    def date(self, timestamp: datetime) -> date:
        return (timestamp.astimezone(self.zone) + timedelta(hours=self.rollover_hours)).date()

    def wall_times(self, timestamps_ms: np.ndarray) -> np.ndarray:
        if self == SessionKind.CRYPTO:
            return timestamps_ms.astype("datetime64[ms]")

        import pandas as pd

        times = pd.to_datetime(timestamps_ms, unit="ms", utc=True).tz_convert(self.zone)
        return cast(np.ndarray, times.tz_localize(None).to_numpy(dtype="datetime64[ms]"))

    def dates(self, local_times: np.ndarray) -> np.ndarray:
        if self.rollover_hours:
            local_times = local_times + np.timedelta64(self.rollover_hours, "h")
        return local_times.astype("datetime64[D]")

    def observed_dates(self, local_times: np.ndarray, dates: np.ndarray) -> np.ndarray:
        """Observed dates whose missing daily row can break a Days indicator."""
        if self == SessionKind.FUTURES:
            minutes = (local_times - dates).astype("timedelta64[m]").astype(np.int64)
            start = REGULAR_SESSION_OPEN.hour * 60 + REGULAR_SESSION_OPEN.minute
            daytime = (minutes >= start) & (minutes < start + REGULAR_SESSION_MINUTES)
            dates = dates[daytime & np.is_busday(dates)]
        return np.unique(dates)


def session_kind(symbol: str) -> SessionKind:
    symbol = symbol.strip().upper()
    if symbol.endswith("=F"):
        return SessionKind.FUTURES
    if _CRYPTO_PAIR.fullmatch(symbol):
        return SessionKind.CRYPTO
    return SessionKind.EASTERN


def futures_weekday(day: date) -> date:
    weekday = day.weekday()
    return day if weekday < 5 else day + timedelta(days=7 - weekday)


def daily_read_end(symbol: str, endpoint: datetime) -> datetime:
    if session_kind(symbol) != SessionKind.FUTURES:
        return endpoint
    day = futures_weekday(SessionKind.FUTURES.date(endpoint))
    next_midnight = datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)
    return max(endpoint, next_midnight - timedelta(milliseconds=1))


def regular_session_close(day: date) -> time:
    weekday = day.weekday()
    # The Friday after the fourth Thursday falls on November 23 through 29.
    if weekday == 4 and day.month == 11 and 23 <= day.day <= 29:
        return time(13)
    if weekday < 4 and (day.month, day.day) in ((7, 3), (12, 24)):
        return time(13)
    return REGULAR_SESSION_CLOSE


def daily_session_dates(daily_bars: list[Bar]) -> np.ndarray:
    return np.array(
        [bar.timestamp.astimezone(UTC).date() for bar in daily_bars], dtype="datetime64[D]",
    )


def assign_session_dates(
    kind: SessionKind, dates: np.ndarray, daily_dates: np.ndarray,
) -> np.ndarray:
    if kind == SessionKind.EASTERN:
        return dates
    if kind == SessionKind.FUTURES:
        # Weekend trading belongs to Monday, before its daily row exists too.
        dates = np.busday_offset(dates, 0, roll="forward")
    if not daily_dates.size:
        return dates
    indices = np.searchsorted(daily_dates, dates)
    covered = indices < len(daily_dates)
    assigned = dates.copy()
    assigned[covered] = daily_dates[indices[covered]]
    return assigned


def intraday_session_dates(
    timestamps_ms: np.ndarray, symbol: str, daily_bars: list[Bar],
) -> np.ndarray:
    """Return chart-aligned session dates, assigning futures and crypto to daily rows."""
    kind = session_kind(symbol)
    dates = kind.dates(kind.wall_times(timestamps_ms))
    return assign_session_dates(kind, dates, daily_session_dates(daily_bars))


def session_blend_fractions(
    kind: SessionKind,
    timestamps_ms: np.ndarray,
    session_dates: np.ndarray,
    bar_minutes: int,
    now: datetime,
) -> np.ndarray:
    """Blend through wider sessions and any observed dates assigned to them."""
    sessions, first, groups = np.unique(
        session_dates, return_index=True, return_inverse=True,
    )
    last = np.r_[first[1:] - 1, len(timestamps_ms) - 1]
    first_dates = kind.dates(kind.wall_times(timestamps_ms[first]))
    last_dates = kind.dates(kind.wall_times(timestamps_ms[last]))
    start = first_dates - np.timedelta64(kind.rollover_hours, "h")
    end = sessions - np.timedelta64(kind.rollover_hours, "h") + np.timedelta64(kind.duration_minutes, "m")
    if kind == SessionKind.FUTURES:
        import pandas as pd

        start = pd.DatetimeIndex(start).tz_localize(kind.zone).tz_convert(UTC).to_numpy(dtype="datetime64[m]")
        end = pd.DatetimeIndex(end).tz_localize(kind.zone).tz_convert(UTC).to_numpy(dtype="datetime64[m]")

    bar_ends = timestamps_ms.astype("datetime64[ms]") + np.timedelta64(bar_minutes, "m")
    ended = (sessions < np.datetime64(kind.date(now), "D")) & (last_dates == sessions)
    end = np.where(ended, np.minimum(bar_ends[last], end), end)
    return np.clip((bar_ends - start[groups]) / (end - start)[groups], 0, 1)


def uses_regular_equity_session(symbol: str) -> bool:
    """
    True for plain US equity tickers, whose intraday history is kept to the
    regular session.
    """
    normalized = symbol.strip().upper()
    return _REGULAR_EQUITY_SYMBOL.fullmatch(normalized) is not None


def is_regular_session_timestamp(timestamp: datetime) -> bool:
    local = timestamp.astimezone(MARKET_TIMEZONE)
    return (
        local.weekday() < 5
        and REGULAR_SESSION_OPEN <= local.time() < REGULAR_SESSION_CLOSE
    )


def daily_session_is_settled(endpoint: datetime) -> bool:
    local = endpoint.astimezone(MARKET_TIMEZONE)
    settled_at = datetime.combine(
        local.date(),
        REGULAR_SESSION_CLOSE,
        tzinfo=MARKET_TIMEZONE,
    ) + DAILY_SETTLEMENT_DELAY
    return local.weekday() < 5 and local >= settled_at


def latest_expected_regular_session(endpoint: datetime) -> tuple[date, bool]:
    local = endpoint.astimezone(MARKET_TIMEZONE)
    local_time = local.time().replace(tzinfo=None)
    if (
        local.weekday() < 5
        and REGULAR_SESSION_OPEN <= local_time < REGULAR_SESSION_CLOSE
    ):
        return (local.date(), True)
    if local.weekday() < 5 and local_time >= REGULAR_SESSION_CLOSE:
        return (local.date(), False)

    session_date = local.date() - timedelta(days=1)
    while session_date.weekday() >= 5:
        session_date -= timedelta(days=1)
    return (session_date, False)


def expected_last_session_bar_start(
    timeframe: Timeframe,
    session_date: date,
    tz: tzinfo | None,
) -> datetime:
    session_open = datetime.combine(
        session_date,
        REGULAR_SESSION_OPEN,
        tzinfo=MARKET_TIMEZONE,
    )
    if timeframe == Timeframe.DAILY:
        return session_open.replace(hour=0, minute=0).astimezone(tz)
    period_minutes = timeframe.minutes
    if period_minutes is None:
        raise ValueError(f"No regular-session bar boundary for {timeframe!r}.")
    final_period = (REGULAR_SESSION_MINUTES - 1) // period_minutes
    return (
        session_open + timedelta(minutes=final_period * period_minutes)
    ).astimezone(tz)


def regular_session_settled_at(
    timeframe: Timeframe,
    session_date: date,
    tz: tzinfo | None,
) -> datetime:
    boundary_date = (
        session_date + timedelta(days=1)
        if timeframe == Timeframe.DAILY
        else session_date
    )
    boundary_time = (
        time.min
        if timeframe == Timeframe.DAILY
        else REGULAR_SESSION_CLOSE
    )
    return datetime.combine(
        boundary_date,
        boundary_time,
        tzinfo=MARKET_TIMEZONE,
    ).astimezone(tz)


def completed_week_start(endpoint: datetime) -> datetime:
    local = endpoint.astimezone(MARKET_TIMEZONE)
    week_start = local - timedelta(days=local.weekday())
    return week_start.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    ).astimezone(endpoint.tzinfo)


def exchange_day_start(timestamp: datetime) -> datetime:
    local = timestamp.astimezone(MARKET_TIMEZONE)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(
        timestamp.tzinfo
    )


def session_period(
    timestamp: datetime,
    period_minutes: int,
) -> tuple[datetime, int]:
    local = timestamp.astimezone(MARKET_TIMEZONE)
    session_open = local.replace(
        hour=REGULAR_SESSION_OPEN.hour,
        minute=REGULAR_SESSION_OPEN.minute,
        second=0,
        microsecond=0,
    )
    seconds_elapsed = (local - session_open).total_seconds()
    period_index = int(seconds_elapsed // (period_minutes * 60))
    return session_open, period_index


def bucket_start(timestamp: datetime, period_minutes: int) -> datetime:
    session_open, period_index = session_period(timestamp, period_minutes)
    bucket_start = session_open + timedelta(
        minutes=period_index * period_minutes
    )
    day_start = session_open.replace(hour=0, minute=0)
    return max(bucket_start, day_start).astimezone(timestamp.tzinfo)
