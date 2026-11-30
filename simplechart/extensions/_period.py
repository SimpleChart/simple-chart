from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from typing import cast

import numpy as np

from data.calendar import session_date_anchor
from data.models import Bar, OHLCVSeries, Timeframe
from data.session import MARKET_TIMEZONE, REGULAR_SESSION_MINUTES, REGULAR_SESSION_OPEN
from simplechart.extensions._series_arrays import series_arrays


_ROLLING_CHUNK_VALUES = 65_536


class PeriodUnit(Enum):
    """The observations a configured indicator period counts."""

    BARS = "bars"
    DAYS = "days"


@dataclass(frozen=True)
class PeriodView:
    """Read-only formula inputs. Each row uses history[:counts[row]] and current[row]."""

    history: np.ndarray
    counts: np.ndarray
    current: np.ndarray
    contiguous_from: np.ndarray
    unbroken: np.ndarray

    def __post_init__(self) -> None:
        for array in (self.history, self.counts, self.current, self.contiguous_from, self.unbroken):
            array.setflags(write=False)

    def ready(self, prior: int) -> np.ndarray:
        return cast(np.ndarray, self.counts - self.contiguous_from >= prior)

    def rolling(self, n: int, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        result = np.full(len(self.current), np.nan)
        if n < 1:
            return result
        ready = np.flatnonzero(self.ready(n - 1) & ~np.isnan(self.current))
        if not ready.size:
            return result
        rows_per_chunk = max(1, _ROLLING_CHUNK_VALUES // n)
        offsets = np.arange(1 - n, 0)
        for start in range(0, len(ready), rows_per_chunk):
            rows = ready[start:start + rows_per_chunk]
            values = np.empty((len(rows), n), dtype=float)
            values[:, :-1] = self.history[self.counts[rows, None] + offsets]
            values[:, -1] = self.current[rows]
            result[rows] = fn(values)
        return result

    def prior_close(self) -> "PeriodView":
        counts = np.maximum(self.counts - 1, 0)
        current = np.full(len(counts), np.nan)
        ready = self.counts > self.contiguous_from
        current[ready] = self.history[counts[ready]]
        return PeriodView(self.history, counts, current, self.contiguous_from, self.unbroken)


def build_period_view(
    unit: PeriodUnit,
    series: OHLCVSeries,
    daily_bars: list[Bar],
    reference_start: date | None,
) -> PeriodView:
    if unit == PeriodUnit.BARS or series.timeframe == Timeframe.DAILY:
        closes = series_arrays(series).close
        return PeriodView(
            closes, np.arange(len(closes)), closes,
            np.zeros(len(closes), dtype=np.intp), np.ones(len(closes), dtype=bool),
        )

    daily_dates = np.array(
        [bar.timestamp.astimezone(UTC).date() for bar in daily_bars], dtype="datetime64[D]",
    )
    history = np.fromiter((bar.close for bar in daily_bars), dtype=float, count=len(daily_bars))
    if series.timeframe == Timeframe.WEEKLY:
        last_by_week = {
            session_date_anchor(bar.timestamp.astimezone(UTC).date(), Timeframe.WEEKLY): index
            for index, bar in enumerate(daily_bars)
        }
        indices = np.fromiter(
            (last_by_week.get(
                session_date_anchor(bar.timestamp.astimezone(UTC).date(), Timeframe.WEEKLY), -1,
            ) for bar in series.bars),
            dtype=np.intp, count=len(series.bars),
        )
        sample_dates = np.full(len(indices), np.datetime64("NaT", "D"))
        current = np.full(len(indices), np.nan)
        present = indices >= 0
        sample_dates[present] = daily_dates[indices[present]]
        current[present] = history[indices[present]]
        return _project_days(daily_dates, history, sample_dates, current)

    samples = series_arrays(series)
    sample_dates = _sample_session_times(samples.timestamps_ms).astype("datetime64[D]")
    return _project_days(
        daily_dates, history, sample_dates, samples.close,
        known_session_dates=np.unique(sample_dates), reference_start=reference_start,
    )


def _project_days(
    daily_dates: np.ndarray,
    history: np.ndarray,
    sample_dates: np.ndarray,
    current: np.ndarray,
    *,
    known_session_dates: np.ndarray | None = None,
    reference_start: date | None = None,
) -> PeriodView:
    counts = np.searchsorted(daily_dates, sample_dates, side="left")
    counts[np.isnat(sample_dates)] = 0
    contiguous_from = np.zeros(len(counts), dtype=np.intp)
    unbroken = np.ones(len(counts), dtype=bool)
    if known_session_dates is not None:
        missing = np.setdiff1d(known_session_dates, daily_dates)
        if reference_start is not None:
            missing = missing[missing >= np.datetime64(reference_start, "D")]
        if missing.size:
            previous_gap = np.searchsorted(missing, sample_dates, side="left") - 1
            unbroken = previous_gap < 0
            contiguous_from[~unbroken] = np.searchsorted(
                daily_dates, missing[previous_gap[~unbroken]], side="right",
            )
    return PeriodView(history.view(), counts, current.view(), contiguous_from, unbroken)


def smooth_intraday(
    formula: Callable[[PeriodView], np.ndarray],
    view: PeriodView,
    series: OHLCVSeries,
) -> np.ndarray:
    if not view.current.size:
        return np.empty(0, dtype=float)
    bar_minutes = series.timeframe.minutes
    live = formula(view)
    if bar_minutes is None:
        return live

    local_times = _sample_session_times(series_arrays(series).timestamps_ms)
    sample_dates = local_times.astype("datetime64[D]")
    sessions, first, session_index = np.unique(
        sample_dates, return_index=True, return_inverse=True,
    )
    last = np.r_[first[1:] - 1, len(live) - 1]
    open_minutes = REGULAR_SESSION_OPEN.hour * 60 + REGULAR_SESSION_OPEN.minute
    bar_ends = (local_times - sample_dates) / np.timedelta64(1, "m") - open_minutes + bar_minutes
    today_date = datetime.now(MARKET_TIMEZONE).date()
    today = np.datetime64(today_date, "D")
    session_lengths = np.where(
        sessions < today,
        np.minimum(bar_ends[last], REGULAR_SESSION_MINUTES),
        REGULAR_SESSION_MINUTES,
    )
    session_lengths[sessions == today] = _regular_session_minutes(today_date)

    previous = view.prior_close()
    anchors = np.where(np.isnan(previous.current), np.nan, formula(previous))
    fractions = np.clip(bar_ends / session_lengths[session_index], 0, 1)
    # Use the live value at the close to avoid rounding in the blend.
    return np.where(
        (fractions == 1) & np.isfinite(anchors),
        live,
        anchors + fractions * (live - anchors),
    )


def _sample_session_times(timestamps_ms: np.ndarray) -> np.ndarray:
    import pandas as pd

    times_et = pd.to_datetime(timestamps_ms, unit="ms", utc=True).tz_convert(MARKET_TIMEZONE)
    return cast(np.ndarray, times_et.tz_localize(None).to_numpy(dtype="datetime64[ms]"))


def _regular_session_minutes(session_date: date) -> int:
    weekday = session_date.weekday()
    # The Friday after the fourth Thursday falls on November 23 through 29.
    if session_date.month == 11 and 23 <= session_date.day <= 29 and weekday == 4:
        return 210
    if weekday < 4 and (session_date.month, session_date.day) in ((7, 3), (12, 24)):
        return 210
    return REGULAR_SESSION_MINUTES
