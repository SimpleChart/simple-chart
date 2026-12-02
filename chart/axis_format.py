"""
chart/axis_format.py

Axis tick formatting and time-label conversion patches for finplot.

Keeps compact x-axis labels, price-axis decimal precision biasing, M/K
volume formatting, extension-panel tick density, and Windows-safe
pre-1970 timestamp formatting isolated from viewport pan/zoom mechanics.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Protocol, cast

import finplot as fplt
import pandas as pd


class _RectLike(Protocol):
    def top(self) -> float: ...
    def bottom(self) -> float: ...


class _PrecisionViewBoxLike(Protocol):
    @property
    def datasrc_or_standalone(self) -> object: ...

    def targetRect(self) -> _RectLike: ...


def install_time_label_conversion() -> None:
    """
    Format axis and crosshair times through pandas instead of finplot's
    datetime.fromtimestamp, which rejects times before 1970 on Windows.
    """
    fplt._x2local_t = _x2local_t


def _x2local_t(datasrc: object, x: float) -> tuple[str, bool]:
    if fplt.display_timezone is None:
        return cast(tuple[str, bool], fplt._x2utc(datasrc, x))

    def to_text(t: int) -> str:
        if t < 0:
            # Before 1970 only daily and weekly bars exist (12:00 UTC); a local
            # zone lookup (dateutil's tzlocal) fails there on Windows.
            utc = pd.Timestamp(int(t), unit="ns")
            return cast(str, fplt._millisecond_tz_wrap(utc.strftime(fplt.timestamp_format)))
        local = pd.Timestamp(int(t), unit="ns", tz="UTC").tz_convert(
            fplt.display_timezone
        )
        return cast(str, fplt._millisecond_tz_wrap(local.strftime(fplt.timestamp_format)))

    return cast(tuple[str, bool], fplt._x2t(datasrc, x, to_text))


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
    Reformat a single finplot x-axis tick string for a given time mode.

    finplot produces ISO-style strings ('YYYY-MM-DD' or 'YYYY-MM-DD HH:MM').
    Trim these to compact labels:
      months     : "Jan '25"
      weeks/days : 'Jan 6'
      hours      : 'Jan 6 10:00'
      minutes    : '10:15'
    Years and seconds/milliseconds are left unchanged.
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


def patch_x_axis_format(ax: object) -> None:
    """
    Replace finplot's ISO-date tick labels with compact time-aware labels.

    Patches the bottom EpochAxisItem on ax once per axis instance.
    """
    bottom_axis = getattr(ax, "axes", {}).get("bottom", {}).get("item")
    if bottom_axis is None or getattr(bottom_axis, "_simplechart_x_fmt_patch", False):
        return

    original_tick_strings = bottom_axis.tickStrings

    def _tick_strings(values: object, scale: object, spacing: object) -> list[str]:
        strs: list[str] = original_tick_strings(values, scale, spacing)
        mode: str = getattr(bottom_axis, "mode", "")
        if mode not in ("months", "weeks", "days", "hours", "minutes"):
            return strs
        return [fmt_x_tick(s, mode) for s in strs]

    bottom_axis.tickStrings = _tick_strings
    bottom_axis._simplechart_x_fmt_patch = True


def patch_price_axis_format(price_ax: object) -> None:
    right_axis = getattr(price_ax, "axes", {}).get("right", {}).get("item")
    if right_axis is None or getattr(right_axis, "_simplechart_fmt_patch", False):
        return

    set_tick_density = getattr(right_axis, "setTickDensity", None)
    if callable(set_tick_density):
        set_tick_density(1.35)
    set_style = getattr(right_axis, "setStyle", None)
    if callable(set_style):
        set_style(
            maxTickLevel=2,
            textFillLimits=[
                (0, 1.00),
                (2, 0.90),
                (4, 0.80),
                (6, 0.70),
            ],
        )

    original_fmt_values = right_axis.fmt_values

    def _fmt_values(vs: object) -> object:
        result = original_fmt_values(vs)
        min_decimals = getattr(right_axis, "_min_decimals", 0)
        if min_decimals > 0 and getattr(right_axis, "next_fmt", "").endswith("f"):
            right_axis.next_fmt = f"%.{min_decimals}f"
        return result

    right_axis.fmt_values = _fmt_values
    right_axis._min_decimals = 0
    right_axis._simplechart_fmt_patch = True


def patch_volume_axis_format(volume_ax: object) -> None:
    right_axis = getattr(volume_ax, "axes", {}).get("right", {}).get("item")
    if right_axis is None or getattr(right_axis, "_simplechart_vol_fmt_patch", False):
        return

    def _vol_tick_values(
        minVal: float,
        maxVal: float,
        _size: float,
    ) -> list[tuple[float, list[float]]]:
        if maxVal <= minVal:
            return [(1, [])]
        span = maxVal - minVal
        raw_step = span / 6.0
        exp = 10.0 ** math.floor(math.log10(max(raw_step, 1.0)))
        mantissa = raw_step / exp
        if mantissa <= 1.0:
            step = exp
        elif mantissa <= 2.0:
            step = 2.0 * exp
        elif mantissa <= 5.0:
            step = 5.0 * exp
        else:
            step = 10.0 * exp
        step = max(step, 1.0)
        start = math.ceil(minVal / step) * step
        ticks: list[float] = []
        v = start
        while v <= maxVal + step * 0.001:
            ticks.append(float(v))
            v += step
        return [(step, ticks)]

    right_axis.tickValues = _vol_tick_values
    # finplot's YAxisItem.tickStrings ignores `scale`, so pass raw values directly.
    right_axis.tickStrings = lambda values, scale, spacing: [
        fmt_volume(v) for v in values
    ]
    right_axis._simplechart_vol_fmt_patch = True

    crosshair = getattr(volume_ax, "crosshair", None)
    if crosshair is not None:
        crosshair.infos.append(
            lambda x, y, xtext, _ytext: (xtext, fmt_volume(y))
        )


def patch_extension_axis_format(extension_ax: object) -> None:
    """
    Reduce tick density on an extension panel's y-axis so panels such as
    RSI (0-100) show fewer, more widely spaced ticks without overlap.
    """
    right_axis = getattr(extension_ax, "axes", {}).get("right", {}).get("item")
    if right_axis is None or getattr(right_axis, "_simplechart_ext_fmt_patch", False):
        return

    set_tick_density = getattr(right_axis, "setTickDensity", None)
    if callable(set_tick_density):
        set_tick_density(0.4)

    set_style = getattr(right_axis, "setStyle", None)
    if callable(set_style):
        set_style(
            maxTickLevel=1,             # major ticks only, no sub-levels
            textFillLimits=[(0, 0.6)],  # stop adding labels above 60% fill
        )

    right_axis._simplechart_ext_fmt_patch = True


def axis_min_decimals(viewbox: object) -> int:
    axis = getattr(viewbox, "parent", lambda: None)()
    if axis is None:
        return 0
    right_axis = axis.axes.get("right", {}).get("item")
    if right_axis is None:
        return 0
    return int(getattr(right_axis, "_min_decimals", 0))


def refresh_price_axis_precision(
    viewbox: _PrecisionViewBoxLike,
    *,
    zooming_in: bool,
    min_decimals: int,
) -> None:
    axis = getattr(viewbox, "parent", lambda: None)()
    datasrc = viewbox.datasrc_or_standalone
    update_significants = getattr(fplt, "_update_significants", None)
    if axis is None or datasrc is None or not callable(update_significants):
        return
    update_significants(axis, datasrc, True)
    next_min = _bias_price_axis_precision(
        axis, viewbox, min_decimals=min_decimals, zooming_in=zooming_in,
    )
    right_axis = axis.axes.get("right", {}).get("item")
    if right_axis is not None:
        right_axis._min_decimals = next_min
        right_axis.picture = None
        right_axis.update()


def _bias_price_axis_precision(
    axis: object,
    viewbox: _PrecisionViewBoxLike,
    *,
    min_decimals: int,
    zooming_in: bool,
) -> int:
    rect = viewbox.targetRect()
    span = abs(rect.bottom() - rect.top())
    if span <= 0:
        return min_decimals

    # Bias toward finer labels and denser ticks sooner than finplot's
    # default heuristics so cents appear earlier during zoom-in.
    target_step = span / 18.0
    if target_step <= 0:
        return min_decimals

    desired_decimals = max(0, min(2, math.ceil(-math.log10(target_step)) + 2))
    if span <= 25.0:
        desired_decimals = max(desired_decimals, 2)
    if zooming_in:
        desired_decimals = max(desired_decimals, min_decimals)
    desired_eps = min(getattr(axis, "significant_eps", 1e-8), max(target_step / 20.0, 1e-8))

    axis.significant_decimals = max(getattr(axis, "significant_decimals", 0), desired_decimals)  # type: ignore[attr-defined]
    axis.significant_eps = desired_eps  # type: ignore[attr-defined]
    axis.significant_forced = True  # type: ignore[attr-defined]
    return desired_decimals
