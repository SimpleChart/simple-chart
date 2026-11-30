from typing import Any

import numpy as np

from simplechart.api import (
    ChartExtension, ChartExtensionRender, FillBetweenRender, OHLCVSeries,
    SeriesRender, register_extension, series_arrays,
)


class ShadedBollinger(ChartExtension):
    def name(self) -> str:
        return "fixture_bollinger"

    def label(self) -> str:
        return "Fixture Bollinger Bands"

    def default_params(self) -> dict[str, Any]:
        return {"bars": 5, "color": "#0044aa"}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        closes = series_arrays(series).close
        period = int(params["bars"])
        middle, upper, lower = (np.full(len(closes), np.nan) for _ in range(3))
        if len(closes) >= period:
            windows = np.lib.stride_tricks.sliding_window_view(closes, period)
            mean = windows.mean(axis=1)
            width = 2 * windows.std(axis=1)
            middle[period - 1:] = mean
            upper[period - 1:] = mean + width
            lower[period - 1:] = mean - width
        return {"middle": middle, "upper": upper, "lower": lower}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        bands = self.compute(series, params)
        color = str(params["color"])
        return ChartExtensionRender(
            series=[
                SeriesRender(f"{self.name()}_{band}", values, f"Bollinger {band}", color, 1.0)
                for band, values in bands.items()
            ],
            fills=[FillBetweenRender(
                f"{self.name()}_middle", bands["upper"], bands["lower"], color, 0.3,
            )],
        )


register_extension(ShadedBollinger)
