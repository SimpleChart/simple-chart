from datetime import UTC, date, datetime, time, timedelta

from data.aggregator import combine_bars
from data.models import Bar, Timeframe
from data.provider.base import DataProvider, UnsupportedTimeframeError
from data.session import daily_bar_date
from fixtures.providers.sixday import SIX_DAY_HOURS, SIX_DAY_TIMEZONE


_DAY = timedelta(days=1)
_FIVE_MINUTES = timedelta(minutes=5)
HISTORY_START = date(2026, 11, 2)


def _local_midnight_utc(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=SIX_DAY_TIMEZONE).astimezone(UTC)


def session_five_minute_bars(day: date) -> list[Bar]:
    if day.weekday() not in SIX_DAY_HOURS.weekdays:
        return []
    session_open = datetime.combine(day - _DAY, SIX_DAY_HOURS.open, tzinfo=SIX_DAY_TIMEZONE)
    offset = (day - HISTORY_START).days
    base = 100.0 + ((offset * 7) % 13) - 6.0
    bars: list[Bar] = []
    for slot in range(SIX_DAY_HOURS.duration_minutes // 5):
        stamp = (session_open + slot * _FIVE_MINUTES).astimezone(UTC)
        wave = ((slot % 12) - 5.5) * 0.25
        open_ = base + wave
        close = open_ + 0.2 + (offset % 3 - 1) * 0.1
        high = max(open_, close) + 0.5
        low = min(open_, close) - 0.5
        volume = 100 + (slot % 7) * 10
        bars.append(Bar(stamp, open_, high, low, close, volume))
    return bars


def session_daily_bar(day: date) -> Bar:
    return combine_bars(session_five_minute_bars(day), timestamp=_local_midnight_utc(day))


class SixDaySource(DataProvider):
    published_through: date | None = None

    def check_connection(self) -> None:
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]

    def earliest_history_start(self, timeframe: Timeframe, end: datetime) -> datetime | None:
        if timeframe.is_intraday:
            return end - timedelta(days=10)
        return None

    def _session_days(self, first: date, last: date) -> list[date]:
        days: list[date] = []
        cursor = max(HISTORY_START, first)
        while cursor <= last:
            if cursor.weekday() in SIX_DAY_HOURS.weekdays:
                days.append(cursor)
            cursor += _DAY
        return days

    def _daily_bars_in_range(self, start: datetime, end: datetime) -> list[Bar]:
        last_day = daily_bar_date(end, SIX_DAY_HOURS)
        if self.published_through is not None:
            last_day = min(last_day, self.published_through)
        first_day = daily_bar_date(start, SIX_DAY_HOURS)
        return [
            bar
            for day in self._session_days(first_day, last_day)
            if start <= (bar := session_daily_bar(day)).timestamp < end
        ]

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        del symbol
        if timeframe == Timeframe.DAILY:
            return self._daily_bars_in_range(start, end)
        if timeframe == Timeframe.WEEKLY:
            monday = SIX_DAY_HOURS.session_date(start)
            monday -= timedelta(days=monday.weekday())
            daily = self._daily_bars_in_range(_local_midnight_utc(monday), end)
            groups: dict[date, list[Bar]] = {}
            for bar in daily:
                day = daily_bar_date(bar.timestamp, SIX_DAY_HOURS)
                week = day - timedelta(days=day.weekday())
                groups.setdefault(week, []).append(bar)
            return [
                combine_bars(group, timestamp=_local_midnight_utc(week))
                for week, group in sorted(groups.items())
            ]
        step = {Timeframe.MIN5: 1, Timeframe.MIN15: 3, Timeframe.MIN30: 6}.get(timeframe)
        if step is None:
            raise UnsupportedTimeframeError(f"SixDaySource does not support {timeframe!r}.")
        first_day = SIX_DAY_HOURS.session_date(start)
        last_day = SIX_DAY_HOURS.session_date(end)
        bars: list[Bar] = []
        for day in self._session_days(first_day, last_day):
            raw = session_five_minute_bars(day)
            combined = (
                raw if step == 1 else [combine_bars(raw[i : i + step]) for i in range(0, len(raw), step)]
            )
            bars.extend(bar for bar in combined if start <= bar.timestamp < end)
        return bars
