"""
chart/axis_format.py

Native pyqtgraph axis items and platform-safe timestamp/price/volume
formatting.

Self-contained pyqtgraph AxisItem subclasses and pure-stdlib Windows-safe
pre-1970 timestamp conversion.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta, tzinfo

import numpy as np
import pyqtgraph as pg

from chart._items import YScale

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
_MINUTE_MS = 60_000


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


def fmt_x_tick(s: str, mode: str) -> str:
    """
    Format an ISO-style date/time string ('YYYY-MM-DD' or 'YYYY-MM-DD HH:MM')
    into a compact axis label for a given time mode:
      years      : '2025'
      months     : "Jan '25"
      weeks/days : 'Jan 6'
      hours      : 'Jan 6 10:00'
      minutes    : '10:15'
    """
    if not s:
        return s
    date_str, _, time_str = s.partition(" ")
    has_date = len(date_str) >= 10 and date_str[4] == "-"
    if not has_date:
        return s
    try:
        y, m, d = int(date_str[:4]), int(date_str[5:7]), int(date_str[8:10])
        dt = date(y, m, d)
        if mode == "years":
            return f"{y}"
        if mode == "months":
            return dt.strftime("%b '%y")
        if mode in ("weeks", "days"):
            return f"{dt.strftime('%b')} {dt.day}"
        if mode == "hours":
            base = f"{dt.strftime('%b')} {dt.day}"
            return f"{base} {time_str}" if time_str else base
        if mode == "minutes":
            return time_str if time_str else s
    except (ValueError, IndexError):
        pass
    return s


def _time_mode_for_span_ms(span_ms: float, *, is_daily_or_weekly: bool) -> str:
    if span_ms >= 365 * 2 * _DAY_MS:
        return "years"
    if span_ms >= 90 * _DAY_MS:
        return "months"
    if is_daily_or_weekly or span_ms >= 14 * _DAY_MS:
        return "days"
    if span_ms >= 2 * _DAY_MS:
        return "hours"
    return "minutes"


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
        self._is_daily_or_weekly = False
        self._display_tz: tzinfo | None = None
        self.mode: str = "days"

    def set_timestamps(
        self,
        timestamps_ms: np.ndarray,
        *,
        is_daily_or_weekly: bool = False,
        display_tz: tzinfo | None = None,
    ) -> None:
        self._timestamps_ms = np.asarray(timestamps_ms, dtype=np.int64)
        self._is_daily_or_weekly = is_daily_or_weekly
        self._display_tz = display_tz
        self.picture = None
        self.update()

    def set_display_tz(self, display_tz: tzinfo | None) -> None:
        self._display_tz = display_tz
        self.picture = None
        self.update()

    def clear_timestamps(self) -> None:
        self._timestamps_ms = np.empty(0, dtype=np.int64)
        self._is_daily_or_weekly = False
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
        return format_timestamp_ms(
            ts_ms,
            UTC if self._is_daily_or_weekly else self._display_tz,
            include_time=not self._is_daily_or_weekly,
        )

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

        span_ms = float(self._timestamps_ms[hi] - self._timestamps_ms[lo])
        self.mode = _time_mode_for_span_ms(span_ms, is_daily_or_weekly=self._is_daily_or_weekly)

        max_ticks = max(2, min(10, int(size / 110.0)))
        bar_span = max(1, hi - lo)
        step = max(1, int(round(_nice_step(bar_span / max_ticks))))
        first = ((lo + step - 1) // step) * step
        ticks = [float(i) for i in range(first, hi + 1, step)]
        if not ticks:
            ticks = [float(lo)]
        return [(float(step), ticks)]

    def tickStrings(
        self,
        values: list[float],
        scale: float,
        spacing: float,
    ) -> list[str]:
        n = len(self._timestamps_ms)
        if n == 0:
            return ["" for _ in values]
        tz = UTC if self._is_daily_or_weekly else self._display_tz
        include_time = not self._is_daily_or_weekly
        labels: list[str] = []
        for v in values:
            idx = int(round(v))
            if 0 <= idx < n:
                raw = format_timestamp_ms(
                    int(self._timestamps_ms[idx]),
                    tz,
                    include_time=include_time,
                )
                labels.append(fmt_x_tick(raw, self.mode))
            else:
                labels.append("")
        return labels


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
