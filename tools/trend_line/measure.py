from math import atan2, degrees

import numpy as np

from simplechart.api import OHLCVSeries, daily_bar_date
from tools._common import timestamp_to_index

_DAY_MS = 86_400_000


def measurement_text(
    series: OHLCVSeries,
    timestamps: np.ndarray,
    first: tuple[int, float],
    second: tuple[int, float],
    pixel_size_x: float,
    pixel_size_y: float,
) -> str:
    """Days, bars, price change, percent change and on-screen angle from first to second."""
    (t0, p0), (t1, p1) = first, second
    x0 = timestamp_to_index(t0, timestamps)
    x1 = timestamp_to_index(t1, timestamps)
    change = p1 - p0
    lines = [
        _count(_day_count(series, t0, t1), "day"),
        _count(round(x1 - x0), "bar"),
        f"{change:+.2f}",
    ]
    if p0 != 0.0:
        lines.append(f"{change / abs(p0) * 100.0:+.2f}%")
    if pixel_size_x > 0.0 and pixel_size_y > 0.0:
        angle = degrees(atan2(change / pixel_size_y, (x1 - x0) / pixel_size_x))
        lines.append(f"∠{angle:.2f}°")
    return "\n".join(lines)


def _day_count(series: OHLCVSeries, t0: int, t1: int) -> int:
    if series.timeframe.is_intraday:
        return int((t1 - t0) / _DAY_MS)
    # Stored daily stamps can move an hour across a DST change, so whole
    # days come from the bars' dates rather than the elapsed milliseconds.
    dates = daily_bar_date(np.array([t0, t1], dtype=np.int64), series.hours)
    return int((dates[1] - dates[0]).astype(int))


def _count(value: int, unit: str) -> str:
    return f"{value} {unit}" if abs(value) == 1 else f"{value} {unit}s"
