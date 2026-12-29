"""
chart/axis_format.py

Native pyqtgraph axis items and platform-safe timestamp/price/volume
formatting.

Self-contained pyqtgraph AxisItem subclasses and pure-stdlib Windows-safe
pre-1970 timestamp conversion.
"""

from __future__ import annotations

import math
from calendar import month_abbr
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import cast

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QFont, QFontMetricsF, QPainter, QPen

from chart._items import YScale

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_DAY_MS = 86_400_000
_MINUTE_MS = 60_000
_HALF_HOUR_MS = 30 * _MINUTE_MS
_MAJOR_TICK_LENGTH = 8
_MAJOR_TICK_WIDTH = 2
_LABEL_GAP_PX = 10
_MAJOR_TICK_GAP_PX = 6
_MONTH_STEPS = (1, 2, 3, 6, 12, 24, 60, 120, 240)

type _LineSpec = tuple[QPen, QPointF, QPointF]
type _TextSpec = tuple[QRectF, Qt.AlignmentFlag, str]
type _DrawSpecs = tuple[_LineSpec, list[_LineSpec], list[_TextSpec]]


def format_timestamp_ms(
    timestamp_ms: int,
    tz: tzinfo | None = None,
    *,
    include_time: bool = True,
) -> str:
    """
    Format a UTC millisecond timestamp via epoch-delta arithmetic rather than
    platform C local-time conversion, which rejects negative (pre-1970) epoch
    values with OSError(22) on Windows.

    Before 1970 only daily and weekly bars exist (12:00 UTC), so their date is
    formatted directly in UTC without a local-zone lookup.
    """
    utc_dt = _EPOCH_UTC + timedelta(milliseconds=int(timestamp_ms))
    if timestamp_ms < 0:
        if include_time:
            return utc_dt.strftime("%Y-%m-%d %H:%M")
        return utc_dt.strftime("%Y-%m-%d")
    local_dt = utc_dt.astimezone() if tz is None else utc_dt.astimezone(tz)
    if include_time:
        return local_dt.strftime("%Y-%m-%d %H:%M")
    return local_dt.strftime("%Y-%m-%d")


def fmt_volume(v: float) -> str:
    """Format a raw volume value as a human-readable string with M/K suffix."""
    abs_v = abs(v)
    if abs_v >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if abs_v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return f"{int(v)}"


def _change_starts(buckets: np.ndarray) -> np.ndarray:
    return np.flatnonzero(buckets[1:] != buckets[:-1]) + 1


def _spaced_from_newest(starts: np.ndarray, gap: int) -> np.ndarray:
    if not np.any(np.diff(starts) < gap):
        return starts
    selected: list[int] = []
    end = len(starts)
    while end:
        start = int(starts[end - 1])
        selected.append(start)
        end = int(np.searchsorted(starts, start - gap, side="right"))
    return np.array(selected[::-1], dtype=np.int64)


def _distance_to_nearest(values: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    if not anchors.size:
        return np.full(values.size, np.inf)
    right = np.searchsorted(anchors, values)
    before = anchors[np.maximum(0, right - 1)]
    after = anchors[np.minimum(len(anchors) - 1, right)]
    return cast(np.ndarray, np.minimum(np.abs(values - before), np.abs(values - after)))


def _wall_time_ms(timestamps_ms: np.ndarray, zone: tzinfo | None) -> np.ndarray:
    if zone == UTC:
        return timestamps_ms

    def offset_at(ms: int) -> int:
        utc = _EPOCH_UTC + timedelta(milliseconds=ms)
        offset = utc.astimezone(zone).utcoffset()
        assert offset is not None
        return offset // timedelta(milliseconds=1)

    starts = timestamps_ms // _HALF_HOUR_MS * _HALF_HOUR_MS
    half_hours, inverse = np.unique(starts, return_inverse=True)
    offsets = np.fromiter(
        (offset_at(int(ms)) for ms in half_hours), dtype=np.int64, count=len(half_hours),
    )
    return timestamps_ms + offsets[inverse]


def _digit_width(metrics: QFontMetricsF) -> float:
    return max(metrics.horizontalAdvance(char) for char in "0123456789")


def _month_width(metrics: QFontMetricsF) -> float:
    return max(metrics.horizontalAdvance(name) for name in month_abbr[1:])


def _month_label(day: date) -> str:
    return f"{day.year:04d}" if day.month == 1 else day.strftime("%b")


def _nice_step(raw_step: float) -> float:
    if raw_step <= 0 or not math.isfinite(raw_step):
        return 1.0
    exp = 10.0 ** math.floor(math.log10(raw_step))
    mantissa = raw_step / exp
    if mantissa <= 1.0:
        return exp
    if mantissa <= 2.0:
        return 2.0 * exp
    if mantissa <= 5.0:
        return 5.0 * exp
    return 10.0 * exp


class TimeAxisItem(pg.AxisItem):  # type: ignore[misc]
    """Bottom x-axis mapping bar indices to compact local-time labels."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._timestamps_ms: np.ndarray = np.empty(0, dtype=np.int64)
        self._bar_minutes: int | None = None
        self._display_tz: tzinfo | None = None
        self._major_starts: np.ndarray = np.empty(0, dtype=np.int64)
        self._major_gaps: np.ndarray = np.empty(0, dtype=float)
        self._session_days: np.ndarray = np.empty(0, dtype="datetime64[D]")
        self._new_month: np.ndarray = np.empty(0, dtype=bool)
        self._session_label_gap = 0
        self._labeled_sessions: np.ndarray = np.empty(0, dtype=np.int64)
        self._bars_per_week = 0
        self._calendar_days: np.ndarray = np.empty(0, dtype="datetime64[D]")
        self._month_numbers: np.ndarray = np.empty(0, dtype=np.int64)
        self._week_starts: np.ndarray = np.empty(0, dtype=np.int64)
        self._labels: dict[int, str] = {}
        self.setStyle(
            tickLength=_MAJOR_TICK_LENGTH,
            textFillLimits=[],
            autoExpandTextSpace=False,
            tickTextHeight=math.ceil(self._tick_metrics().height()),
        )

    def set_timestamps(
        self,
        timestamps_ms: np.ndarray,
        *,
        session_dates: np.ndarray | None,
        bar_minutes: int | None,
        bars_per_week: int,
        display_tz: tzinfo | None = None,
    ) -> None:
        self._timestamps_ms = np.asarray(timestamps_ms, dtype=np.int64)
        self._bar_minutes = bar_minutes
        self._bars_per_week = bars_per_week
        self._display_tz = display_tz
        if session_dates is None:
            days = self._calendar_days = (self._timestamps_ms // _DAY_MS).astype("datetime64[D]")
            months = days.astype("datetime64[M]")
            self._major_starts = _change_starts(months)
            self._month_numbers = months[self._major_starts].astype(np.int64) + _EPOCH_UTC.year * 12
            # Day zero is a Thursday. Shift the week boundary to Monday.
            week_days = days.view(np.int64) + 3
            self._week_starts = _change_starts(week_days // 7)
            if week_days.size and week_days[0] % 7 == 0:
                self._week_starts = np.r_[0, self._week_starts]
        else:
            self._major_starts = (
                np.r_[0, _change_starts(session_dates)] if session_dates.size else np.empty(0, dtype=np.int64)
            )
            self._session_days = session_dates[self._major_starts]
            months = self._session_days.astype("datetime64[M]")
            self._new_month = np.zeros(len(months), dtype=bool)
            self._new_month[_change_starts(months)] = True
        gaps = np.diff(self._major_starts, prepend=-np.inf, append=np.inf)
        self._major_gaps = np.minimum(gaps[:-1], gaps[1:])
        self._session_label_gap = 0
        self._labels.clear()
        self.picture = None
        self.update()

    def generateDrawSpecs(self, p: QPainter) -> _DrawSpecs | None:
        specs = cast(_DrawSpecs | None, super().generateDrawSpecs(p))
        if specs is not None:
            _, ticks, _ = specs
            for i, (pen, start, end) in enumerate(ticks):
                if math.isclose(end.y() - start.y(), _MAJOR_TICK_LENGTH):
                    major_pen = QPen(pen)
                    major_pen.setWidthF(_MAJOR_TICK_WIDTH)
                    ticks[i] = major_pen, start, end
        return specs

    def drawPicture(
        self, p: QPainter, axisSpec: _LineSpec, tickSpecs: list[_LineSpec], textSpecs: list[_TextSpec],
    ) -> None:
        regular: list[_TextSpec] = []
        years: list[_TextSpec] = []
        for spec in textSpecs:
            label = spec[2]
            (years if len(label) == 4 and label.isdecimal() else regular).append(spec)
        super().drawPicture(p, axisSpec, tickSpecs, regular)
        if years:
            p.setFont(self._year_font())
            for rect, flags, label in years:
                p.drawText(rect, int(flags), label)

    def set_display_tz(self, display_tz: tzinfo | None) -> None:
        self._display_tz = display_tz
        self.picture = None
        self.update()

    def clear_timestamps(self) -> None:
        self._timestamps_ms = np.empty(0, dtype=np.int64)
        self._labels.clear()
        self.picture = None
        self.update()

    def timestamp_ms_for_x(self, x: float) -> int | None:
        n = len(self._timestamps_ms)
        if n == 0 or not math.isfinite(x):
            return None
        idx = int(round(x))
        if idx < 0:
            idx = 0
        elif idx >= n:
            idx = n - 1
        return int(self._timestamps_ms[idx])

    def format_crosshair_time(self, x: float) -> str:
        ts_ms = self.timestamp_ms_for_x(x)
        if ts_ms is None:
            return ""
        intraday = self._bar_minutes is not None
        return format_timestamp_ms(
            ts_ms,
            self._display_tz if intraday else UTC,
            include_time=intraday,
        )

    def _tick_metrics(self) -> QFontMetricsF:
        return QFontMetricsF(self.style["tickFont"] or QFont())

    def _year_font(self) -> QFont:
        font = QFont(self.style["tickFont"] or QFont())
        font.setBold(True)
        return font

    def _visible_major_ticks(
        self, lo: int, hi: int, pixels_per_bar: float, labeled: np.ndarray,
    ) -> tuple[np.ndarray, list[float]]:
        first, stop = self._major_starts.searchsorted([lo, hi + 1])
        visible = self._major_starts[first:stop]
        show_label = _distance_to_nearest(visible, labeled) == 0
        crowded = self._major_gaps[first:stop] * pixels_per_bar < _MAJOR_TICK_GAP_PX
        return visible[show_label], visible[show_label | ~crowded].astype(float).tolist()

    def _select_session_labels(self, gap: int) -> np.ndarray:
        if gap == self._session_label_gap:
            return self._labeled_sessions

        starts = self._major_starts
        newest = starts[-1:]
        months = starts[self._new_month & (starts <= newest[0] - gap)]
        priority = np.r_[_spaced_from_newest(months, gap), newest]
        days = starts[~self._new_month]
        days = days[_distance_to_nearest(days, priority) >= gap]
        self._labeled_sessions = np.sort(np.r_[_spaced_from_newest(days, gap), priority])
        self._session_label_gap = gap
        return self._labeled_sessions

    def _intraday_tick_values(
        self, lo: int, hi: int, pixels_per_bar: float, bar_minutes: int,
    ) -> list[tuple[float, list[float]]]:
        metrics = self._tick_metrics()
        digit = _digit_width(metrics)
        session_width = max(2 * digit, _month_width(metrics))
        time_width = 4 * digit + metrics.horizontalAdvance(":")
        gap = math.ceil((session_width + _LABEL_GAP_PX) / pixels_per_bar)
        labeled = self._select_session_labels(gap)
        visible, ticks = self._visible_major_ticks(lo, hi, pixels_per_bar, labeled)
        indices = self._major_starts.searchsorted(visible)
        self._labels = {
            int(x): day.strftime("%b" if new_month else "%d")
            for x, day, new_month in zip(
                visible, self._session_days[indices].tolist(), self._new_month[indices], strict=True,
            )
        }
        levels = [(1.0, ticks)]

        time_gap = (time_width + _LABEL_GAP_PX) / pixels_per_bar
        session_gap = ((session_width + time_width) / 2 + _LABEL_GAP_PX) / pixels_per_bar
        for hours in (1, 2, 3, 4, 6, 12):
            if max(1, hours * 60 // bar_minutes) >= time_gap:
                times = self._time_ticks(lo, hi, hours, time_gap, labeled, session_gap)
                if times:
                    levels.append((1.0, times))
                break
        return levels

    def _time_ticks(
        self, lo: int, hi: int, hours: int, gap: float,
        labeled: np.ndarray, session_gap: float,
    ) -> list[float]:
        # Read past both edges so the first bar in a clock hour and its
        # spacing to the next tick are independent of the visible range.
        start = max(0, lo - 1)
        stop = hi + math.ceil(gap) + 1
        wall_ms = _wall_time_ms(self._timestamps_ms[start:stop], self._display_tz)
        buckets = wall_ms // (60 * hours * _MINUTE_MS)
        ticks: np.ndarray = _change_starts(buckets) + start
        ticks = ticks[
            (_distance_to_nearest(ticks, self._major_starts) > 0)
            & (_distance_to_nearest(ticks, labeled) >= session_gap)
        ]
        ticks = ticks[(ticks <= hi) & (np.diff(ticks, append=np.inf) >= gap)]
        minutes = wall_ms[ticks - start] // _MINUTE_MS
        self._labels.update(
            (int(x), f"{minute // 60 % 24:02d}:{minute % 60:02d}")
            for x, minute in zip(ticks, minutes, strict=True)
        )
        return cast(list[float], ticks.astype(float).tolist())

    def _calendar_tick_values(
        self, lo: int, hi: int, pixels_per_bar: float,
    ) -> list[tuple[float, list[float]]]:
        metrics = self._tick_metrics()
        day_radius = (2 * _digit_width(metrics) + _LABEL_GAP_PX) / (2 * pixels_per_bar)
        month_radius = (_month_width(metrics) + _LABEL_GAP_PX) / (2 * pixels_per_bar)
        year_radius = (4 * _digit_width(QFontMetricsF(self._year_font())) + _LABEL_GAP_PX) / (2 * pixels_per_bar)
        # A fixed month span keeps the grid independent of the history and visible range.
        bars_per_month = 4 * self._bars_per_week
        major_gap = 2 * max(month_radius, year_radius)
        step = next(
            (step for step in _MONTH_STEPS if step * bars_per_month >= major_gap),
            _MONTH_STEPS[-1],
        )
        on_grid = self._month_numbers % step == 0
        january = self._month_numbers % 12 == 0
        years = _spaced_from_newest(self._major_starts[on_grid & january], math.ceil(2 * year_radius))
        months = self._major_starts[on_grid & ~january]
        months = _spaced_from_newest(
            months[_distance_to_nearest(months, years) >= month_radius + year_radius],
            math.ceil(2 * month_radius),
        )
        labeled = np.sort(np.r_[years, months])
        visible, major_ticks = self._visible_major_ticks(lo, hi, pixels_per_bar, labeled)
        self._labels = {
            int(x): _month_label(day)
            for x, day in zip(visible, self._calendar_days[visible].tolist(), strict=True)
        }
        levels = [(1.0, major_ticks)]

        day_gap = 2 * day_radius
        if day_gap <= 1:
            days = np.arange(lo, hi + 1)
        elif day_gap <= self._bars_per_week:
            first, stop = self._week_starts.searchsorted([lo, hi + math.ceil(day_gap) + 1])
            days = self._week_starts[first:stop]
        else:
            return levels
        days = days[
            (_distance_to_nearest(days, self._major_starts) > 0)
            & (_distance_to_nearest(days, months) >= day_radius + month_radius)
            & (_distance_to_nearest(days, years) >= day_radius + year_radius)
        ]
        days = days[(days <= hi) & (np.diff(days, append=np.inf) >= day_gap)]
        if days.size:
            self._labels.update(
                (int(x), day.strftime("%d"))
                for x, day in zip(days, self._calendar_days[days].tolist(), strict=True)
            )
            levels.append((1.0, days.astype(float).tolist()))
        return levels

    def tickValues(
        self,
        minVal: float,
        maxVal: float,
        size: float,
    ) -> list[tuple[float, list[float]]]:
        n = len(self._timestamps_ms)
        if n == 0 or maxVal <= minVal or size <= 0:
            return []
        lo = max(0, math.ceil(minVal))
        hi = min(n - 1, math.floor(maxVal))
        if hi < lo:
            return []
        pixels_per_bar = size / (maxVal - minVal)
        if self._bar_minutes is not None:
            return self._intraday_tick_values(lo, hi, pixels_per_bar, self._bar_minutes)
        return self._calendar_tick_values(lo, hi, pixels_per_bar)

    def tickStrings(
        self,
        values: list[float],
        scale: float,
        spacing: float,
    ) -> list[str]:
        return [self._labels.get(round(v), "") for v in values]


class PriceAxisItem(pg.AxisItem):  # type: ignore[misc]
    """Right-side price axis supporting YScale."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._yscale: YScale = YScale()
        self.setTickDensity(1.35)
        self.setStyle(autoExpandTextSpace=False, autoReduceTextSpace=False)

    def set_yscale(self, yscale: YScale) -> None:
        self._yscale = yscale
        self.picture = None
        self.update()

    def tickStrings(
        self,
        values: list[float],
        scale: float,
        spacing: float,
    ) -> list[str]:
        if not values:
            return []
        real_values = [self._yscale.xform(v) for v in values]
        decimals = 2
        real_spacing = abs(spacing * self._yscale.scalef)
        if real_spacing > 0 and math.isfinite(real_spacing):
            inferred = max(0, -math.floor(math.log10(real_spacing)))
            decimals = max(decimals, min(4, inferred))
        return [f"{val:.{decimals}f}" for val in real_values]


class VolumeAxisItem(pg.AxisItem):  # type: ignore[misc]
    """Right-side volume axis with 1-2-5 ticks and M/K suffixes."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._yscale: YScale = YScale()
        self.setStyle(autoExpandTextSpace=False, autoReduceTextSpace=False)

    def set_yscale(self, yscale: YScale) -> None:
        self._yscale = yscale
        self.picture = None
        self.update()

    def tickValues(
        self,
        minVal: float,
        maxVal: float,
        size: float,
    ) -> list[tuple[float, list[float]]]:
        if maxVal <= minVal:
            return [(1.0, [])]
        raw_min = self._yscale.xform(minVal)
        raw_max = self._yscale.xform(maxVal)
        span = raw_max - raw_min
        if span <= 0 or not math.isfinite(span):
            return [(1.0, [])]
        step = max(_nice_step(span / 6.0), 1.0)
        start = math.ceil(raw_min / step) * step
        ticks: list[float] = []
        v = start
        while v <= raw_max + step * 0.001:
            ticks.append(self._yscale.invxform(v))
            v += step
        return [(step / self._yscale.scalef, ticks)]

    def tickStrings(
        self,
        values: list[float],
        scale: float,
        spacing: float,
    ) -> list[str]:
        return [fmt_volume(self._yscale.xform(v)) for v in values]


class ExtensionAxisItem(pg.AxisItem):  # type: ignore[misc]
    """Low-density right-side y-axis for extension panels (e.g. RSI)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._yscale: YScale = YScale()
        self.setStyle(
            maxTickLevel=1,
            textFillLimits=[(0, 0.6)],
            autoExpandTextSpace=False,
            autoReduceTextSpace=False,
        )

    def set_yscale(self, yscale: YScale) -> None:
        self._yscale = yscale
        self.picture = None
        self.update()

    def tickStrings(
        self,
        values: list[float],
        scale: float,
        spacing: float,
    ) -> list[str]:
        if not values:
            return []
        real_values = [self._yscale.xform(v) for v in values]
        real_spacing = abs(spacing * self._yscale.scalef)
        decimals = (
            max(0, min(4, -math.floor(math.log10(real_spacing))))
            if real_spacing > 0 and math.isfinite(real_spacing)
            else 2
        )
        return [f"{val:.{decimals}f}" for val in real_values]
