from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from zoneinfo import ZoneInfo


_DAY = timedelta(days=1)


def _no_early_close(day: date) -> time | None:
    return None


@dataclass(frozen=True, slots=True)
class TradingHours:
    timezone: tzinfo
    open: time
    close: time
    open_previous_day: bool
    weekdays: frozenset[int]
    rollover: time
    core: tuple[time, time] | None
    regular_session_only: bool
    early_close: Callable[[date], time | None] = _no_early_close
    # Time before the close without bars, such as a closing auction.
    closing_gap: timedelta = timedelta(0)
    stock_session: bool = True

    def __post_init__(self) -> None:
        times: tuple[time, ...] = (self.open, self.close, self.rollover)
        if self.core is not None:
            if type(self.core) is not tuple or len(self.core) != 2:
                raise ValueError("Invalid trading hours core window.")
            times += self.core
        if (
            not isinstance(self.timezone, tzinfo)
            or any(type(value) is not time or value.tzinfo is not None for value in times)
            or type(self.open_previous_day) is not bool
            or type(self.regular_session_only) is not bool
            or type(self.stock_session) is not bool
            or type(self.weekdays) is not frozenset
            or not self.weekdays
            or any(type(day) is not int or not 0 <= day <= 6 for day in self.weekdays)
            or not callable(self.early_close)
            or type(self.closing_gap) is not timedelta
            or self.closing_gap < timedelta(0)
        ):
            raise ValueError("Invalid trading hours.")

    @property
    def rollover_offset(self) -> timedelta:
        return (datetime.min - datetime.combine(date.min, self.rollover)) % _DAY

    @property
    def duration_minutes(self) -> int:
        return (minutes_since_midnight(self.close) - minutes_since_midnight(self.open)) % 1440 or 1440

    def duration_minutes_on(self, day: date) -> int:
        return (
            minutes_since_midnight(self.close_on(day)) - minutes_since_midnight(self.open)
        ) % 1440 or 1440

    def close_on(self, day: date) -> time:
        early = self.early_close(day)
        return self.close if early is None else early

    def session_date(self, timestamp: datetime) -> date:
        local = timestamp.astimezone(self.timezone)
        return local.date() + _DAY if self.rollover != time.min and local.time() >= self.rollover else local.date()

    def next_session_date(self, day: date) -> date:
        while day.weekday() not in self.weekdays:
            day += _DAY
        return day


def minutes_since_midnight(value: time) -> int:
    return value.hour * 60 + value.minute


def _us_equity_early_close(day: date) -> time | None:
    weekday = day.weekday()
    if weekday == 4 and day.month == 11 and 23 <= day.day <= 29:
        return time(13)
    if weekday < 4 and (day.month, day.day) in ((7, 3), (12, 24)):
        return time(13)
    return None


US_EQUITY = TradingHours(
    timezone=ZoneInfo("America/New_York"),
    open=time(9, 30),
    close=time(16),
    open_previous_day=False,
    weekdays=frozenset(range(5)),
    rollover=time.min,
    core=None,
    regular_session_only=True,
    early_close=_us_equity_early_close,
)


def default_trading_hours(symbol: str) -> TradingHours:
    return US_EQUITY
