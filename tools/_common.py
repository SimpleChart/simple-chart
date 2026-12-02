"""Shared internal helpers for built-in drawing tools."""

from typing import Any

import numpy as np

from simplechart.api import ChartExtension, FloatParam, OHLCVSeries


DEFAULT_COLOR = "#8b5a2b"


class DrawingTool(ChartExtension):
    """Shared base for built-in drawing tools, which render directly."""

    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        return {}


def age_off_param(days: float) -> FloatParam:
    return FloatParam(days, minimum=0.0, maximum=3650.0, step=1.0, decimals=1)


def nearest_timestamp_index(timestamp_ms: int, timestamps: np.ndarray) -> int | None:
    n = len(timestamps)
    if n == 0:
        return None
    idx = int(np.searchsorted(timestamps, timestamp_ms, side="left"))
    if idx == 0:
        return 0
    if idx >= n:
        return n - 1
    before_diff = abs(int(timestamps[idx - 1]) - timestamp_ms)
    after_diff = abs(int(timestamps[idx]) - timestamp_ms)
    return idx if after_diff <= before_diff else idx - 1


def exact_timestamp_index(timestamp_ms: int, timestamps: np.ndarray) -> int | None:
    idx = int(np.searchsorted(timestamps, timestamp_ms, side="left"))
    if idx < len(timestamps) and int(timestamps[idx]) == timestamp_ms:
        return idx
    return None


def timestamp_to_index(timestamp_ms: int, timestamps: np.ndarray) -> float:
    """Map a timestamp (UTC ms) to a continuous bar index, extrapolating past edges."""
    n = len(timestamps)
    if n <= 1:
        return 0.0
    first = int(timestamps[0])
    if timestamp_ms <= first:
        step = int(timestamps[1]) - first
        return (timestamp_ms - first) / step if step else 0.0
    last = int(timestamps[-1])
    if timestamp_ms >= last:
        step = last - int(timestamps[-2])
        return (n - 1) + (timestamp_ms - last) / step if step else float(n - 1)
    idx = int(np.searchsorted(timestamps, timestamp_ms, side="right")) - 1
    base = int(timestamps[idx])
    span = int(timestamps[idx + 1]) - base
    return idx + (timestamp_ms - base) / span if span else float(idx)


def index_to_timestamp(x: float, timestamps: np.ndarray) -> int:
    """Map a continuous bar index to a timestamp (UTC ms), extrapolating past edges."""
    n = len(timestamps)
    if n == 0:
        return 0
    if n == 1:
        return int(timestamps[0])
    if x <= 0.0:
        first = int(timestamps[0])
        step = int(timestamps[1]) - first
        return round(first + step * x)
    if x >= n - 1:
        last = int(timestamps[-1])
        step = last - int(timestamps[-2])
        return round(last + step * (x - (n - 1)))
    lower = int(x)
    base = int(timestamps[lower])
    step = int(timestamps[lower + 1]) - base
    return round(base + step * (x - lower))
