from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import cast, overload

import numpy as np

from data.models import Bar, Timeframe
from data.timestamps import datetime_to_ms
from data.trading_hours import US_EQUITY, TradingHours, minutes_since_midnight


MARKET_TIMEZONE = US_EQUITY.timezone
DAILY_SETTLEMENT_DELAY = timedelta(minutes=5)


def daily_read_end(hours: TradingHours | None, endpoint: datetime) -> datetime:
    if hours is None or not hours.open_previous_day:
        return endpoint
    day = hours.next_session_date(hours.session_date(endpoint))
    next_midnight = datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)
    return max(endpoint, next_midnight - timedelta(milliseconds=1))


def wall_times(hours: TradingHours, timestamps_ms: np.ndarray) -> np.ndarray:
    if hours.timezone == UTC:
        return timestamps_ms.astype("datetime64[ms]")

    import pandas as pd

    times = pd.to_datetime(timestamps_ms, unit="ms", utc=True).tz_convert(hours.timezone)
    return cast(np.ndarray, times.tz_localize(None).to_numpy(dtype="datetime64[ms]"))


def _daily_dates_use_utc(hours: TradingHours | None) -> bool:
    # Eastern is always behind UTC, so the later date is already the UTC date.
    return hours is None or hours.timezone in (UTC, MARKET_TIMEZONE)


@overload
def daily_bar_date(stamp: datetime, hours: TradingHours | None) -> date: ...


@overload
def daily_bar_date(stamp: np.ndarray, hours: TradingHours | None) -> np.ndarray: ...


@overload
def daily_bar_date(stamp: list[Bar], hours: TradingHours | None) -> np.ndarray: ...


def daily_bar_date(
    stamp: datetime | np.ndarray | list[Bar], hours: TradingHours | None,
) -> date | np.ndarray:
    """Read daily or weekly dates from a timestamp, bars, or UTC milliseconds."""
    use_utc = _daily_dates_use_utc(hours)
    if isinstance(stamp, datetime):
        utc_date = stamp.astimezone(UTC).date()
        if use_utc or hours is None:
            return utc_date
        return max(utc_date, stamp.astimezone(hours.timezone).date())
    if isinstance(stamp, list):
        if use_utc:
            return np.array(
                [bar.timestamp.astimezone(UTC).date() for bar in stamp], dtype="datetime64[D]",
            )
        stamp = np.fromiter(
            (datetime_to_ms(bar.timestamp) for bar in stamp),
            dtype=np.int64, count=len(stamp),
        )
    utc_dates = stamp.astype("datetime64[ms]").astype("datetime64[D]")
    if use_utc or hours is None:
        return utc_dates
    local_dates = wall_times(hours, stamp).astype("datetime64[D]")
    return cast(np.ndarray, np.maximum(utc_dates, local_dates))


def daily_date_start(day: date, hours: TradingHours | None) -> datetime:
    """First instant with this daily date, including either midnight stamp."""
    utc_midnight = datetime.combine(day, time.min, UTC)
    if hours is None or _daily_dates_use_utc(hours):
        return utc_midnight
    local_midnight = datetime.combine(day, time.min, hours.timezone).astimezone(UTC)
    return min(utc_midnight, local_midnight)


def session_dates(hours: TradingHours, local_times: np.ndarray) -> np.ndarray:
    if hours.rollover != time.min:
        local_times = local_times + np.timedelta64(hours.rollover_offset)
    return local_times.astype("datetime64[D]")


def observed_session_dates(
    hours: TradingHours, local_times: np.ndarray, dates: np.ndarray,
) -> np.ndarray:
    """Observed dates whose missing daily row can break a Days indicator."""
    if hours.core is not None:
        minutes = (local_times - dates).astype("timedelta64[m]").astype(np.int64)
        start, end = (minutes_since_midnight(boundary) for boundary in hours.core)
        daytime = (minutes >= start) & (minutes < end)
        dates = dates[daytime]
    if hours.core is not None or (not hours.regular_session_only and len(hours.weekdays) < 7):
        dates = dates[np.is_busday(dates, weekmask=_weekmask(hours))]
    return np.unique(dates)


def assign_session_dates(
    hours: TradingHours, dates: np.ndarray, daily_dates: np.ndarray,
) -> np.ndarray:
    if hours.regular_session_only:
        return dates
    if len(hours.weekdays) < 7:
        dates = np.busday_offset(dates, 0, roll="forward", weekmask=_weekmask(hours))
    if not daily_dates.size:
        return dates
    indices = np.searchsorted(daily_dates, dates)
    covered = indices < len(daily_dates)
    assigned = dates.copy()
    assigned[covered] = daily_dates[indices[covered]]
    return assigned


def _weekmask(hours: TradingHours) -> str:
    return "".join("1" if day in hours.weekdays else "0" for day in range(7))


def intraday_session_dates(
    timestamps_ms: np.ndarray, hours: TradingHours | None, daily_bars: list[Bar],
) -> np.ndarray:
    """Return chart-aligned session dates, using Eastern dates for unknown hours."""
    hours = US_EQUITY if hours is None else hours
    dates = session_dates(hours, wall_times(hours, timestamps_ms))
    if hours.regular_session_only:
        return dates
    return assign_session_dates(hours, dates, daily_bar_date(daily_bars, hours))


def session_blend_fractions(
    hours: TradingHours,
    timestamps_ms: np.ndarray,
    session_dates_for_bars: np.ndarray,
    bar_minutes: int,
    now: datetime,
) -> np.ndarray:
    """Blend through wider sessions and any observed dates assigned to them."""
    sessions, first, groups = np.unique(
        session_dates_for_bars, return_index=True, return_inverse=True,
    )
    last = np.r_[first[1:] - 1, len(timestamps_ms) - 1]
    first_dates = session_dates(hours, wall_times(hours, timestamps_ms[first]))
    last_dates = session_dates(hours, wall_times(hours, timestamps_ms[last]))
    start = first_dates + np.timedelta64(minutes_since_midnight(hours.open), "m")
    if hours.open_previous_day:
        start -= np.timedelta64(1, "D")
    end = sessions + np.timedelta64(minutes_since_midnight(hours.close), "m")
    if hours.close <= hours.open and not hours.open_previous_day:
        end += np.timedelta64(1, "D")
    if hours.timezone != UTC:
        start = _localize_to_utc_minutes(start, hours.timezone)
        end = _localize_to_utc_minutes(end, hours.timezone)

    bar_ends = timestamps_ms.astype("datetime64[ms]") + np.timedelta64(bar_minutes, "m")
    ended = (sessions < np.datetime64(hours.session_date(now), "D")) & (last_dates == sessions)
    end = np.where(ended, np.minimum(bar_ends[last], end), end)
    # Bars outside the declared hours can end a past session before its open.
    span = np.maximum(end - start, np.timedelta64(bar_minutes, "m"))
    return np.clip((bar_ends - start[groups]) / span[groups], 0, 1)


def _localize_to_utc_minutes(times: np.ndarray, zone: tzinfo) -> np.ndarray:
    import pandas as pd

    localized = pd.DatetimeIndex(times).tz_localize(
        zone, ambiguous=False, nonexistent="shift_forward",
    )
    return cast(np.ndarray, localized.tz_convert(UTC).to_numpy(dtype="datetime64[m]"))


def is_regular_session_timestamp(timestamp: datetime, hours: TradingHours = US_EQUITY) -> bool:
    local = timestamp.astimezone(hours.timezone)
    return (
        local.weekday() in hours.weekdays
        and hours.open <= local.time() < hours.close_on(local.date())
    )


def daily_session_is_settled(endpoint: datetime, hours: TradingHours = US_EQUITY) -> bool:
    local = endpoint.astimezone(hours.timezone)
    settled_at = datetime.combine(
        local.date(),
        hours.close_on(local.date()),
        tzinfo=hours.timezone,
    ) + DAILY_SETTLEMENT_DELAY
    return local.weekday() in hours.weekdays and local >= settled_at


def latest_expected_regular_session(
    endpoint: datetime, hours: TradingHours = US_EQUITY,
) -> tuple[date, bool]:
    local = endpoint.astimezone(hours.timezone)
    local_time = local.time().replace(tzinfo=None)
    close = hours.close_on(local.date())
    if (
        local.weekday() in hours.weekdays
        and hours.open <= local_time < close
    ):
        return (local.date(), True)
    if local.weekday() in hours.weekdays and local_time >= close:
        return (local.date(), False)

    session_date = local.date() - timedelta(days=1)
    while session_date.weekday() not in hours.weekdays:
        session_date -= timedelta(days=1)
    return (session_date, False)


def expected_last_session_bar_start(
    timeframe: Timeframe,
    session_date: date,
    tz: tzinfo | None,
    hours: TradingHours = US_EQUITY,
) -> datetime:
    session_open = datetime.combine(
        session_date,
        hours.open,
        tzinfo=hours.timezone,
    )
    if timeframe == Timeframe.DAILY:
        return session_open.replace(hour=0, minute=0).astimezone(tz)
    period_minutes = timeframe.minutes
    if period_minutes is None:
        raise ValueError(f"No regular-session bar boundary for {timeframe!r}.")
    duration_minutes = hours.duration_minutes_on(session_date)
    final_period = (duration_minutes - 1) // period_minutes
    return (
        session_open + timedelta(minutes=final_period * period_minutes)
    ).astimezone(tz)


def regular_session_settled_at(
    timeframe: Timeframe,
    session_date: date,
    tz: tzinfo | None,
    hours: TradingHours = US_EQUITY,
) -> datetime:
    boundary_date = (
        session_date + timedelta(days=1)
        if timeframe == Timeframe.DAILY
        else session_date
    )
    boundary_time = (
        time.min
        if timeframe == Timeframe.DAILY
        else hours.close_on(session_date)
    )
    return datetime.combine(
        boundary_date,
        boundary_time,
        tzinfo=hours.timezone,
    ).astimezone(tz)


def completed_week_start(
    endpoint: datetime,
    hours: TradingHours | None = None,
) -> datetime:
    zone = MARKET_TIMEZONE if hours is None else hours.timezone
    local = endpoint.astimezone(zone)
    week_start = local - timedelta(days=local.weekday())
    return week_start.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    ).astimezone(endpoint.tzinfo)


def session_grid_hours(hours: TradingHours | None) -> TradingHours:
    return hours if hours is not None and hours.stock_session else US_EQUITY


def first_session_open_at_or_after(
    cutoff: datetime,
    hours: TradingHours | None = None,
) -> datetime:
    grid = session_grid_hours(hours)
    local = cutoff.astimezone(grid.timezone)
    day = local.date()
    if local.time() > grid.open:
        day += timedelta(days=1)
    while day.weekday() not in grid.weekdays:
        day += timedelta(days=1)
    return datetime.combine(day, grid.open, tzinfo=grid.timezone).astimezone(cutoff.tzinfo)


def exchange_day_start(timestamp: datetime, hours: TradingHours | None) -> datetime:
    grid = session_grid_hours(hours)
    local = timestamp.astimezone(grid.timezone)
    return datetime.combine(local.date(), time.min, tzinfo=grid.timezone).astimezone(
        timestamp.tzinfo
    )


def session_period(
    timestamp: datetime,
    period_minutes: int,
    hours: TradingHours | None,
) -> tuple[datetime, int]:
    grid = session_grid_hours(hours)
    local = timestamp.astimezone(grid.timezone)
    session_open = datetime.combine(
        local.date(),
        grid.open,
        tzinfo=grid.timezone,
    )
    seconds_elapsed = (local - session_open).total_seconds()
    period_index = int(seconds_elapsed // (period_minutes * 60))
    return session_open, period_index


def bucket_start(
    timestamp: datetime,
    period_minutes: int,
    hours: TradingHours | None,
) -> datetime:
    session_open, period_index = session_period(timestamp, period_minutes, hours)
    bucket = session_open + timedelta(minutes=period_index * period_minutes)
    day_start = session_open.replace(hour=0, minute=0)
    return max(bucket, day_start).astimezone(timestamp.tzinfo)
