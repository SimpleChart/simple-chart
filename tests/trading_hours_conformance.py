"""Facts-based trading-hours conformance check.

Production contract functions exercised by this check:
- data.trading_hours.TradingHours.{session_date, next_session_date, early_close}
- data.session.{daily_bar_date, intraday_session_dates, observed_session_dates, session_dates, wall_times}
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np

from data.models import Bar, Timeframe
from data.session import daily_bar_date, intraday_session_dates, observed_session_dates, session_dates, wall_times
from data.trading_hours import TradingHours


_DAY = timedelta(days=1)
_OPEN_TOLERANCE = timedelta(minutes=30)


@dataclass(frozen=True, slots=True)
class CompleteSession:
    day: date
    open_utc: datetime
    close_utc: datetime
    early: bool = False
    last_bar_utc: datetime | None = None


@dataclass(frozen=True, slots=True)
class TradingHoursFacts:
    weekdays: frozenset[int]
    stock_session: bool
    regular_session_only: bool
    core: tuple[time, time] | None
    complete_sessions: tuple[CompleteSession, ...] = ()
    closed_dates: tuple[date, ...] = ()
    session_dates: tuple[tuple[datetime, date], ...] = ()
    daily_dates: tuple[date, ...] = ()
    daily_window: tuple[date, date] | None = None
    assigned_dates: tuple[tuple[datetime, date], ...] = ()


def _is_valid_midnight(stamp: datetime, day: date, hours: TradingHours) -> bool:
    return stamp.astimezone(UTC) in (
        datetime.combine(day, time.min, tzinfo=UTC),
        datetime.combine(day, time.min, tzinfo=hours.timezone).astimezone(UTC),
    )


def _session_bounds_utc(hours: TradingHours, day: date) -> tuple[datetime, datetime, datetime]:
    open_utc = datetime.combine(day - _DAY if hours.open_previous_day else day, hours.open, tzinfo=hours.timezone).astimezone(UTC)
    close_clock = hours.early_close(day) or hours.close
    close_utc = datetime.combine(day, close_clock, tzinfo=hours.timezone).astimezone(UTC)
    if not hours.open_previous_day and close_utc <= open_utc:
        close_utc = datetime.combine(day + _DAY, close_clock, tzinfo=hours.timezone).astimezone(UTC)
    limit_utc = (
        datetime.combine(day, hours.rollover, tzinfo=hours.timezone).astimezone(UTC)
        if hours.open_previous_day and hours.rollover != time.min
        else close_utc
    )
    return open_utc, close_utc, limit_utc


def _check_declaration(
    hours: TradingHours, facts: TradingHoursFacts, bar_step: timedelta, problems: list[str],
) -> None:
    for field in ("weekdays", "stock_session", "regular_session_only", "core"):
        if getattr(hours, field) != getattr(facts, field):
            problems.append(f"{field} {getattr(hours, field)!r} != {getattr(facts, field)!r}")
    for s in facts.complete_sessions:
        decl_open, decl_close, decl_limit = _session_bounds_utc(hours, s.day)
        if (hours.early_close(s.day) is not None) != s.early:
            problems.append(f"{s.day}: early_close flag mismatch (expected {s.early})")
        if decl_open != s.open_utc.astimezone(UTC):
            problems.append(f"{s.day}: open {decl_open.isoformat()} != {s.open_utc.isoformat()}")
        if decl_close != s.close_utc.astimezone(UTC):
            problems.append(f"{s.day}: close {decl_close.isoformat()} != {s.close_utc.isoformat()}")
        if s.last_bar_utc is not None:
            last_utc, eff_close = s.last_bar_utc.astimezone(UTC), decl_close - hours.closing_gap
            ok = (
                eff_close - bar_step <= last_utc < eff_close
                if last_utc < decl_close
                else last_utc < decl_limit and hours.closing_gap == timedelta(0)
            )
            if not ok:
                problems.append(f"{s.day}: closing_gap {hours.closing_gap} mismatches {last_utc.isoformat()}")
    for closed_day in facts.closed_dates:
        if hours.early_close(closed_day) is not None:
            problems.append(f"closed date {closed_day} declares early_close")
    for instant, expected in facts.session_dates:
        if (actual := hours.session_date(instant.astimezone(UTC))) != expected:
            problems.append(f"session_date({instant.isoformat()}) = {actual}, expected {expected}")


def check_trading_hours(
    hours: TradingHours,
    facts: TradingHoursFacts,
    daily: Sequence[Bar],
    weekly: Sequence[Bar],
    intraday: Sequence[Bar],
    timeframe: Timeframe,
) -> list[str]:
    if timeframe.minutes is None:
        return [f"timeframe {timeframe.value!r} is not intraday"]
    problems: list[str] = []
    _check_declaration(hours, facts, timedelta(minutes=timeframe.minutes), problems)
    for label, series in (("daily", daily), ("weekly", weekly), ("intraday", intraday)):
        prev: datetime | None = None
        for bar in series:
            if bar.timestamp.tzinfo is None:
                problems.append(f"{label} bar {bar.timestamp.isoformat()} is naive")
                continue
            ts_utc = bar.timestamp.astimezone(UTC)
            if prev is not None and ts_utc <= prev:
                problems.append(f"{label} timestamps not strictly increasing at {ts_utc.isoformat()}")
            prev = ts_utc

    closed_set = set(facts.closed_dates)
    daily_list = list(daily)
    daily_dates: list[date] = []
    for bar in daily_list:
        day = daily_bar_date(bar.timestamp, hours)
        if not _is_valid_midnight(bar.timestamp, day, hours):
            problems.append(f"daily bar {bar.timestamp.isoformat()} is not midnight of {day}")
        if day.weekday() not in hours.weekdays or day in closed_set:
            problems.append(f"daily bar on invalid or closed date {day}")
        if daily_dates and day <= daily_dates[-1]:
            problems.append(f"daily dates not strictly increasing at {day}")
        daily_dates.append(day)

    win = facts.daily_window
    got_daily = [d for d in daily_dates if win[0] <= d <= win[1]] if win else daily_dates
    if got_daily != list(facts.daily_dates):
        problems.append(f"daily dates {got_daily} != {list(facts.daily_dates)}")

    weekly_dates: list[date] = []
    for bar in weekly:
        week = daily_bar_date(bar.timestamp, hours)
        if not _is_valid_midnight(bar.timestamp, week, hours) or week.weekday() != 0:
            problems.append(f"weekly bar {bar.timestamp.isoformat()} is not Monday midnight ({week})")
        if weekly_dates and week <= weekly_dates[-1]:
            problems.append(f"weekly dates not strictly increasing at {week}")
        weekly_dates.append(week)

    got_weeks = (
        [w for w in weekly_dates if win[0] - timedelta(days=win[0].weekday()) <= w <= win[1] - timedelta(days=win[1].weekday())]
        if win else weekly_dates
    )
    expected_weeks = sorted({d - timedelta(days=d.weekday()) for d in facts.daily_dates})
    if got_weeks != expected_weeks:
        problems.append(f"weekly dates {got_weeks} != {expected_weeks}")

    by_raw_day: dict[date, list[Bar]] = {}
    if intraday:
        ts_ms = np.array([int(b.timestamp.astimezone(UTC).timestamp() * 1000) for b in intraday], dtype=np.int64)
        assigned: list[date] = intraday_session_dates(ts_ms, hours, daily_list).tolist()
        local_times = wall_times(hours, ts_ms)
        observed = set(observed_session_dates(hours, local_times, session_dates(hours, local_times)).tolist())
        for d in sorted(closed_set & observed):
            problems.append(f"closed date {d} in observed_session_dates")
        for bar, day_assigned in zip(intraday, assigned, strict=True):
            ts_utc = bar.timestamp.astimezone(UTC)
            raw_day = hours.session_date(ts_utc)
            by_raw_day.setdefault(raw_day, []).append(bar)
            open_utc, _close_utc, limit_utc = _session_bounds_utc(hours, raw_day)
            if not (open_utc <= ts_utc < limit_utc):
                problems.append(f"bar {ts_utc.isoformat()} outside {raw_day} [{open_utc.isoformat()}, {limit_utc.isoformat()})")
            if raw_day.weekday() not in hours.weekdays:
                rolled = hours.next_session_date(raw_day)
                if day_assigned.weekday() not in hours.weekdays or day_assigned < rolled:
                    problems.append(f"undeclared weekday {raw_day} assigned to {day_assigned} (< {rolled})")
            if day_assigned in closed_set:
                problems.append(f"bar {ts_utc.isoformat()} assigned to closed date {day_assigned}")

    if facts.assigned_dates:
        probe_ms = np.array([int(ts.astimezone(UTC).timestamp() * 1000) for ts, _ in facts.assigned_dates], dtype=np.int64)
        for (ts, expected), actual in zip(facts.assigned_dates, intraday_session_dates(probe_ms, hours, daily_list).tolist(), strict=True):
            if actual != expected:
                problems.append(f"assigned({ts.isoformat()}) = {actual}, expected {expected}")

    for s in facts.complete_sessions:
        bars = by_raw_day.get(s.day, [])
        if not bars:
            problems.append(f"complete session {s.day} has no intraday bars")
            continue
        open_utc, first_utc = s.open_utc.astimezone(UTC), bars[0].timestamp.astimezone(UTC)
        if not (open_utc <= first_utc <= open_utc + _OPEN_TOLERANCE):
            problems.append(f"{s.day}: first bar {first_utc.isoformat()} not near open {open_utc.isoformat()}")
        if s.last_bar_utc is not None and bars[-1].timestamp.astimezone(UTC) != s.last_bar_utc.astimezone(UTC):
            problems.append(f"{s.day}: last bar {bars[-1].timestamp.isoformat()} != {s.last_bar_utc.isoformat()}")

    return problems
