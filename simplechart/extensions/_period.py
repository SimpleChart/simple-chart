from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import cast

import numpy as np

from data.calendar import session_date_anchor
from data.models import Bar, OHLCVSeries, Timeframe
from data.session import (
    assign_session_dates,
    daily_bar_date,
    observed_session_dates,
    session_blend_fractions,
    session_dates,
    wall_times,
)
from data.trading_hours import US_EQUITY, TradingHours, minutes_since_midnight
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
    _session_dates: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for array in (self.history, self.counts, self.current, self.contiguous_from, self.unbroken):
            array.setflags(write=False)
        if self._session_dates is not None:
            self._session_dates.setflags(write=False)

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
        return PeriodView(self.history, counts, current, self.contiguous_from, self.unbroken, self._session_dates)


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

    daily_dates = daily_bar_date(daily_bars, series.hours)
    history = np.fromiter((bar.close for bar in daily_bars), dtype=float, count=len(daily_bars))
    if series.timeframe == Timeframe.WEEKLY:
        last_by_week = {
            session_date_anchor(day, Timeframe.WEEKLY): index
            for index, day in enumerate(daily_dates.tolist())
        }
        indices = np.fromiter(
            (last_by_week.get(session_date_anchor(day, Timeframe.WEEKLY), -1)
             for day in daily_bar_date(series.bars, series.hours).tolist()),
            dtype=np.intp, count=len(series.bars),
        )
        sample_dates = np.full(len(indices), np.datetime64("NaT", "D"))
        current = np.full(len(indices), np.nan)
        present = indices >= 0
        sample_dates[present] = daily_dates[indices[present]]
        current[present] = history[indices[present]]
        return _project_days(daily_dates, history, sample_dates, current)

    samples = series_arrays(series)
    hours = US_EQUITY if series.hours is None else series.hours
    local_times = wall_times(hours, samples.timestamps_ms)
    sample_dates = session_dates(hours, local_times)
    assigned_dates = (
        None if hours.regular_session_only else assign_session_dates(hours, sample_dates, daily_dates)
    )
    return _project_days(
        daily_dates, history, sample_dates, samples.close,
        known_session_dates=observed_session_dates(hours, local_times, sample_dates),
        reference_start=reference_start, assigned_dates=assigned_dates,
    )


def _project_days(
    daily_dates: np.ndarray,
    history: np.ndarray,
    sample_dates: np.ndarray,
    current: np.ndarray,
    *,
    known_session_dates: np.ndarray | None = None,
    reference_start: date | None = None,
    assigned_dates: np.ndarray | None = None,
) -> PeriodView:
    # Before the next available daily date, the raw and assigned dates
    # have the same insertion point. Gaps are evaluated on the raw dates.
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
    return PeriodView(history.view(), counts, current.view(), contiguous_from, unbroken, assigned_dates)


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

    timestamps_ms = series_arrays(series).timestamps_ms
    hours = US_EQUITY if series.hours is None else series.hours
    if hours.regular_session_only:
        fractions = _regular_blend_fractions(hours, timestamps_ms, bar_minutes)
    else:
        dates = view._session_dates
        if dates is None:
            dates = session_dates(hours, wall_times(hours, timestamps_ms))
        fractions = session_blend_fractions(hours, timestamps_ms, dates, bar_minutes, datetime.now(hours.timezone))

    previous = view.prior_close()
    anchors = np.where(np.isnan(previous.current), np.nan, formula(previous))
    # Use the live value at the close to avoid rounding in the blend.
    return np.where(
        (fractions == 1) & np.isfinite(anchors),
        live,
        anchors + fractions * (live - anchors),
    )


def _regular_blend_fractions(
    hours: TradingHours, timestamps_ms: np.ndarray, bar_minutes: int,
) -> np.ndarray:
    local_times = wall_times(hours, timestamps_ms)
    sample_dates = session_dates(hours, local_times)
    sessions, first, session_index = np.unique(
        sample_dates, return_index=True, return_inverse=True,
    )
    last = np.r_[first[1:] - 1, len(timestamps_ms) - 1]
    open_minutes = minutes_since_midnight(hours.open)
    bar_ends = (local_times - sample_dates) / np.timedelta64(1, "m") - open_minutes + bar_minutes
    today_date = datetime.now(hours.timezone).date()
    today = np.datetime64(today_date, "D")
    duration = hours.duration_minutes
    session_lengths = np.where(sessions < today, np.minimum(bar_ends[last], duration), duration)
    close = hours.early_close(today_date) or hours.close
    session_lengths[sessions == today] = minutes_since_midnight(close) - open_minutes

    return cast(np.ndarray, np.clip(bar_ends / session_lengths[session_index], 0, 1))
