from datetime import UTC, date, datetime, time, timedelta, tzinfo
from itertools import accumulate
from math import isfinite
from typing import Self

import numpy as np
import pytest

from data.models import Timeframe
from data.session import MARKET_TIMEZONE
from simplechart.api import Bar, OHLCVSeries, get_extension

import indicators.ema  # noqa: F401
import indicators.rsi  # noqa: F401
import indicators.sma  # noqa: F401


_SESSIONS = [
    date(2025, 11, 18), date(2025, 11, 19), date(2025, 11, 20), date(2025, 11, 21),
    date(2025, 11, 24), date(2025, 11, 25), date(2025, 11, 26),
    date(2025, 11, 28), date(2025, 12, 1),
]
_PRICES = [0.1, 0.2, 0.3, 0.11, 0.96, 0.21, 0.92, 0.19, 0.11]
_TODAY = _SESSIONS[-2]
_CASES = (
    "holiday_and_forming", "leading_gap", "interior_gap", "gap_before_floor",
    "late_reference", "gap_at_anchor", "duplicates", "et_midnight", "empty", "short",
)


def _bar(stamp: datetime, close: float) -> Bar:
    return Bar(stamp.astimezone(UTC), close, close, close, close, 100)


def _vector(
    timeframe: Timeframe, case: str,
) -> tuple[OHLCVSeries, list[Bar], date | None]:
    days = _SESSIONS
    references = list(zip(days, _PRICES, strict=True))
    floor = None
    if case in ("leading_gap", "gap_before_floor"):
        references.pop(0)
        if case == "gap_before_floor":
            floor = days[1]
    elif case == "interior_gap":
        references.pop(3)
    elif case == "gap_at_anchor":
        references.pop(-4)
    elif case == "duplicates":
        references.insert(2, (days[1], 0.451))
    elif case in ("empty", "short"):
        days = days[:int(case == "short")]
        references = references[:len(days)]

    reference_bars = [_bar(datetime.combine(day, time.min, UTC), price) for day, price in references]
    bars: list[Bar] = []
    if timeframe == Timeframe.DAILY:
        bars = reference_bars
    elif timeframe == Timeframe.WEEKLY:
        weeks = sorted({day - timedelta(days=day.weekday()) for day in days})
        if case == "holiday_and_forming":
            weeks.insert(0, weeks[0] - timedelta(weeks=1))
        bars = [_bar(datetime.combine(week, time.min, UTC), 999.0) for week in weeks]
    else:
        minutes = timeframe.minutes
        assert minutes is not None
        for i, day in enumerate(days):
            start = datetime.combine(day, time(9, 30), MARKET_TIMEZONE)
            length = 210 if day == _TODAY else 390
            last = (length - 1) // minutes * minutes
            bars.extend([
                _bar(start, _PRICES[i] + 0.44),
                _bar(start + timedelta(minutes=last), _PRICES[i]),
            ])
        if case == "et_midnight":
            midnight = datetime.combine(days[5], time.min, MARKET_TIMEZONE)
            bars.extend([_bar(midnight - timedelta(minutes=1), 0.72), _bar(midnight, 0.45)])
            bars.sort(key=lambda bar: bar.timestamp)
    return OHLCVSeries("TEST", timeframe, bars), reference_bars, floor


def _legacy_value(
    name: str, prior: list[float], price: float, period: int, *, historical: bool,
) -> float:
    # Independent scalar calculation of HEAD's Daily and projected paths.
    if name == "sma":
        if len(prior) < period - 1:
            return np.nan
        if period == 1 and not historical:
            return price
        prefix = list(accumulate(prior, initial=0.0))
        return (prefix[-1] + price - prefix[-period]) / period
    if name == "ema":
        closes = [*prior, price]
        if len(closes) < period:
            return np.nan
        if period == 1:
            return price
        if len(closes) == period and not historical:
            return (float(np.sum(prior)) + price) / period
        average = float(np.mean(closes[:period]))
        weight = 2.0 / (period + 1)
        for close in closes[period:]:
            average = close * weight + average * (1.0 - weight)
        return average

    if len(prior) < period:
        return np.nan
    closes = [*prior, price]
    changes = [b - a for a, b in zip(closes, closes[1:])]
    gains, losses = 0.0, 0.0
    for change in changes[:period]:
        gains += max(change, 0.0)
        losses += max(-change, 0.0)
    gains /= period
    losses /= period
    for change in changes[period:]:
        gains = (gains * (period - 1) + max(change, 0.0)) / period
        losses = (losses * (period - 1) + max(-change, 0.0)) / period
    return 100.0 - 100.0 / (1.0 + gains / losses) if losses else 100.0


def _expected_series(
    name: str, series: OHLCVSeries, references: list[Bar], floor: date | None,
    period: int, smooth: bool, *, projected_seed: bool = False,
) -> np.ndarray:
    values: list[float] = []
    daily = [(bar.timestamp.date(), bar.close) for bar in references]
    minutes = series.timeframe.minutes
    if series.timeframe == Timeframe.DAILY:
        closes = [bar.close for bar in series.bars]
        return np.array([
            _legacy_value(
                name, closes[:i], price, period,
                historical=not (projected_seed and i == period - 1),
            )
            for i, price in enumerate(closes)
        ])
    local_times = [bar.timestamp.astimezone(MARKET_TIMEZONE) for bar in series.bars]
    known = {stamp.date() for stamp in local_times} if minutes is not None else set()
    missing = known.difference(day for day, _ in daily)
    ends = [
        stamp.hour * 60 + stamp.minute - (9 * 60 + 30) + minutes for stamp in local_times
    ] if minutes is not None else []
    for i, bar in enumerate(series.bars):
        price = bar.close
        if minutes is None:
            start = bar.timestamp.date()
            week = [(day, close) for day, close in daily if start <= day < start + timedelta(days=7)]
            if not week:
                values.append(np.nan)
                continue
            day, price = week[-1]
        else:
            day = local_times[i].date()
        completed = [(d, close) for d, close in daily if d < day]
        prior = [close for _, close in completed]
        gaps = [d for d in missing if d < day and (floor is None or d >= floor)]
        required = period - 1 if name != "rsi" else period
        valid = (
            len(completed) >= required
            and (not gaps or (
                name == "sma" and (not required or max(gaps) < completed[-required][0])
            ) or (name == "ema" and period == 1))
        )
        live = _legacy_value(name, prior, price, period, historical=False) if valid else np.nan
        if not smooth or minutes is None or name == "rsi":
            values.append(live)
            continue
        if len(prior) < period or (gaps and max(gaps) >= completed[-period][0]):
            values.append(np.nan)
            continue
        # The permitted SMA 1 rounding change also applies to the smoothing anchor.
        anchor = prior[-1] if name == "sma" and period == 1 else _legacy_value(
            name, prior[:-1], prior[-1], period,
            historical=not (projected_seed and len(prior) == period),
        )
        length = 390
        if day == _TODAY:
            length = 210
        elif day < _TODAY:
            length = min(390, [end for stamp, end in zip(local_times, ends) if stamp.date() == day][-1])
        fraction = np.clip(ends[i] / length, 0, 1)
        values.append(live if fraction == 1 and isfinite(anchor) else anchor + fraction * (live - anchor))
    return np.array(values)


@pytest.mark.parametrize("timeframe", tuple(tf for tf in Timeframe if tf != Timeframe.MIN1))
@pytest.mark.parametrize("case", _CASES)
def test_period_values_match_head(
    timeframe: Timeframe, case: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from simplechart.extensions import _period

    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            return cls.combine(_TODAY, time(11), MARKET_TIMEZONE).astimezone(tz)

    monkeypatch.setattr(_period, "datetime", Clock)
    series, references, floor = _vector(timeframe, case)
    for name in ("sma", "ema", "rsi"):
        extension = get_extension(name)
        for period in (1, 2, 3, 8):
            for smooth in (False, True):
                params = extension.default_params() | {
                    "days": period, "_daily_bars": references, "_daily_reference_start": floor,
                    "smooth_intraday": smooth,
                }
                actual = extension.compute(series, params)[f"{name}_{period}"]
                expected = _expected_series(name, series, references, floor, period, smooth)
                if case == "late_reference" and timeframe.is_intraday:
                    # A separate render observed the missing session before it was repaired.
                    incomplete = references[:5] + references[6:]
                    before = extension.compute(series, params | {"_daily_bars": incomplete})
                    np.testing.assert_array_equal(before[f"{name}_{period}"], _expected_series(
                        name, series, incomplete, floor, period, smooth,
                    ))
                if name == "sma" and timeframe == Timeframe.DAILY and period == 1:
                    np.testing.assert_array_equal(actual, [bar.close for bar in series.bars])
                    continue
                exact = _equal_bits(actual, expected)
                if name == "ema" and period > 1:
                    # The permitted alternative changes only the Daily seed
                    # and smoothed intraday anchors that use the seed.
                    alternate = _expected_series(
                        name, series, references, floor, period, smooth, projected_seed=True,
                    )
                    exact |= _equal_bits(actual, alternate)
                assert exact.all(), (name, period, smooth, actual, expected)


def _equal_bits(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return np.asarray(
        (actual.view(np.uint64) == expected.view(np.uint64))
        | (np.isnan(actual) & np.isnan(expected)),
        dtype=bool,
    )



@pytest.mark.parametrize(("name", "label"), [
    ("sma", "Daily SMA 50"), ("ema", "Daily EMA 20"), ("rsi", "Daily RSI 14"),
])
def test_daily_default_legend_labels(name: str, label: str) -> None:
    extension = get_extension(name)
    series = OHLCVSeries("TEST", Timeframe.DAILY, [])
    assert extension.render(series, extension.default_params()).series[0].label == label
