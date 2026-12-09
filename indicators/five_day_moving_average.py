"""Five-day moving average of chart closes with optional shading."""

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from simplechart.api import (
    LINE_STYLE_OPTIONS,
    ChartExtension,
    ChartExtensionRender,
    ChoiceParam,
    FillBetweenRender,
    FloatParam,
    OHLCVSeries,
    Timeframe,
    bars_for_n_days,
    register_extension,
    series_arrays,
)

_DAYS = 5


class FiveDayMovingAverage(ChartExtension):
    def name(self) -> str:
        return "five_day_moving_average"

    def label(self) -> str:
        return "5-Day Moving Average"

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return self.label()

    def default_params(self) -> dict[str, Any]:
        return {
            "color": "#FFA500",
            "line_width": 1.0,
            "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS),
            "show_shading": False,
            "up_color": "#5CC058",
            "mixed_color": "#FFF54E",
            "down_color": "#FC3E5F",
            "shading_opacity": FloatParam(30.0, minimum=0.0, maximum=100.0),
        }

    def history_lookback_days(self, params: dict[str, Any]) -> int:
        return _DAYS

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        values = np.full(len(series.bars), np.nan)
        if series.timeframe != Timeframe.WEEKLY:
            period = bars_for_n_days(_DAYS, series.timeframe, series.hours)
            if len(values) >= period:
                close = series_arrays(series).close
                values[period - 1:] = sliding_window_view(close, period).mean(axis=1)
        return {self.name(): values}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        render = super().render(series, params)
        (line,) = render.series
        if series.timeframe != Timeframe.WEEKLY and params["show_shading"]:
            close = series_arrays(series).close
            period = bars_for_n_days(_DAYS, series.timeframe, series.hours)
            opacity_param = params["shading_opacity"]
            opacity = opacity_param.value if isinstance(opacity_param, FloatParam) else float(opacity_param)
            render.fills.append(FillBetweenRender(
                key=line.key,
                first=close,
                second=line.values,
                color=_shading_colors(close, line.values, period, params),
                opacity=opacity / 100.0,
            ))
        return render


def _shading_colors(
    close: np.ndarray, line: np.ndarray, period: int, params: dict[str, Any],
) -> np.ndarray:
    colors = np.full(len(close), None, dtype=object)
    if len(close) <= period:
        return colors

    valid = np.isfinite(line[period:]) & np.isfinite(line[period - 1:-1])
    current = close[period:][valid]
    # An equal close entering and leaving the window gives an exactly flat mean.
    outgoing = close[:-period][valid]
    distance = current - line[period:][valid]
    tolerance = 1e-10 * np.abs(current)
    tail = colors[period:]
    tail[valid] = np.select(
        [(distance > tolerance) & (current > outgoing), (distance < -tolerance) & (current < outgoing)],
        [str(params["up_color"]), str(params["down_color"])],
        default=str(params["mixed_color"]),
    )
    return colors


register_extension(FiveDayMovingAverage)
