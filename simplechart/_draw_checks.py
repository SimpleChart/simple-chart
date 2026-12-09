from sys import float_info

import numpy as np
from pyqtgraph import mkColor

from simplechart.extensions._primitives import FillBetweenRender


def validate_series_values(values: np.ndarray, bar_count: int | None) -> None:
    array = np.asarray(values)
    if array.ndim != 1 or (bar_count is not None and len(array) != bar_count):
        raise ValueError("Series must have one value per bar")
    if array.dtype.kind not in "biuf":
        raise TypeError("Series values must have a real numeric dtype")
    if array.dtype.kind == "f":
        largest = np.fmax.reduce(np.abs(array), initial=0.0)
        limit = min(float_info.max, float(np.finfo(array.dtype).max)) / 4
        if float(largest) > limit:
            raise ValueError("Series values exceed the range supported by the chart")


def validate_fill(fill: FillBetweenRender, bar_count: int | None) -> None:
    count = bar_count if bar_count is not None else len(fill.first)
    for values in (fill.first, fill.second):
        array = np.asarray(values)
        if array.shape != (count,):
            raise ValueError("Fill endpoints must have one value per bar")
        if array.dtype.kind not in "biuf":
            # Paint converts the visible slice to float. Check the entire
            # input here, including slices outside the current viewport.
            np.asarray(values, dtype=float)
    if not 0 <= fill.opacity <= 1:
        raise ValueError("Fill opacity must be between 0 and 1")
    colors: set[str | None]
    if isinstance(fill.color, str):
        colors = {fill.color}
    else:
        if len(fill.color) != count:
            raise ValueError("Fill colors must have one entry per bar")
        colors = set(fill.color)
    for color in colors:
        if color is not None:
            if not isinstance(color, str):
                raise TypeError("Fill colors must be strings or None")
            brush = mkColor(color)
            brush.setAlphaF(brush.alphaF() * fill.opacity)
