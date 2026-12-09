from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from itertools import groupby
from random import Random

from data.aggregator import SYNTHESIZED_TIMEFRAMES, combine_bars, synthesize_bars
from data.calendar import session_date_anchor
from data.history_policy import INITIAL_VISIBLE_BARS
from data.models import CHART_TIMEFRAMES, Bar, OHLCVSeries, Timeframe
from data.provider.registry import discover_providers
from data.session import daily_bar_date, daily_date_start
from data.trading_hours import US_EQUITY, TradingHours


FORMING_AT = datetime(2024, 12, 3, 16, 2, tzinfo=UTC)
_DAY = timedelta(days=1)
_FIVE_MINUTES = timedelta(minutes=5)
_MISSING_STOCK_DAY = date(2024, 11, 28)
_PRICE_STEP_DAY = date(2024, 11, 4)
_OLDER_PREFIX_BARS = 24


def calendars() -> dict[str, tuple[str, TradingHours]]:
    trading_hours = discover_providers("providers").fallback_provider.trading_hours
    futures = trading_hours("ES=F")
    crypto = trading_hours("BTC-USD")
    assert futures is not None and crypto is not None
    return {"stock": ("SPY", US_EQUITY), "futures": ("ES=F", futures), "crypto": ("BTC-USD", crypto)}


def _session_bounds(day: date, hours: TradingHours) -> tuple[datetime, datetime]:
    open_day = day - _DAY if hours.open_previous_day else day
    opening = datetime.combine(open_day, hours.open, hours.timezone)
    closing = datetime.combine(day, hours.close_on(day), hours.timezone)
    if closing <= opening:
        closing += _DAY
    return opening.astimezone(UTC), closing.astimezone(UTC) - hours.closing_gap


def _session_bars(
    opening: datetime, closing: datetime, close: float, rng: Random,
) -> list[Bar]:
    quotient, remainder = divmod(closing - opening, _FIVE_MINUTES)
    bars: list[Bar] = []
    for index in reversed(range(quotient + bool(remainder))):
        stamp = opening + index * _FIVE_MINUTES
        previous = close + rng.uniform(-0.20, 0.20)
        bars.append(Bar(
            stamp, previous, max(previous, close) + 0.05,
            min(previous, close) - 0.05, close, rng.randint(100, 1000),
        ))
        close = previous
    bars.reverse()
    return bars


def generate_bars(
    symbol: str,
    hours: TradingHours,
    warmup: Mapping[Timeframe, int],
    *,
    forming: bool = False,
) -> dict[Timeframe, OHLCVSeries]:
    history: dict[Timeframe, list[Bar]] = {
        tf: [] for tf in CHART_TIMEFRAMES if hours.stock_session or tf not in SYNTHESIZED_TIMEFRAMES
    }
    minimum = {tf: INITIAL_VISIBLE_BARS + warmup.get(tf, 0) + _OLDER_PREFIX_BARS for tf in history}
    daily = history[Timeframe.DAILY]
    latest_day = hours.session_date(FORMING_AT)
    day = latest_day if forming else latest_day - _DAY
    oldest_week = session_date_anchor(day, Timeframe.WEEKLY) - timedelta(
        weeks=minimum[Timeframe.WEEKLY] - 1,
    )
    rng = Random(42)
    close = 120.0

    # Build backwards so longer warm-ups keep the recent prices and timestamps fixed.
    while day >= oldest_week or any(
        len(bars) < minimum[tf] for tf, bars in history.items() if tf != Timeframe.WEEKLY
    ):
        if day.weekday() in hours.weekdays and not (hours == US_EQUITY and day == _MISSING_STOCK_DAY):
            opening, closing = _session_bounds(day, hours)
            if day == latest_day:
                closing = FORMING_AT
            session = _session_bars(opening, closing, close, rng)
            close = session[0].open
            if day == _PRICE_STEP_DAY:
                close -= 20.0
            daily.append(combine_bars(session, timestamp=daily_date_start(day, hours)))
            for tf, bars in history.items():
                minutes = tf.minutes
                if minutes is None or len(bars) >= minimum[tf]:
                    continue
                if tf == Timeframe.MIN5:
                    sampled = session
                elif tf in SYNTHESIZED_TIMEFRAMES:
                    sampled = synthesize_bars(session, tf, hours)
                else:
                    step = minutes // 5
                    sampled = [combine_bars(session[i:i + step]) for i in range(0, len(session), step)]
                bars.extend(reversed(sampled))
        day -= _DAY

    for bars in history.values():
        bars.reverse()
    history[Timeframe.WEEKLY] = [
        combine_bars(list(rows), timestamp=daily_date_start(week, hours))
        for week, rows in groupby(
            daily, key=lambda bar: session_date_anchor(daily_bar_date(bar.timestamp, hours), Timeframe.WEEKLY),
        )
    ]
    return {tf: OHLCVSeries(symbol, tf, bars, hours) for tf, bars in history.items()}
