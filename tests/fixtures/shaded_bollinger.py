from typing import Any

import numpy as np

from simplechart.api import (
    ChartExtension, ChartExtensionRender, FillBetweenRender, OHLCVSeries, PeriodUnit,
    SeriesRender, register_extension,
)


class ShadedBollinger(ChartExtension):
    def name(self) -> str:
        return "fixture_bollinger"

    def label(self) -> str:
        return "Fixture Bollinger Bands"

    def default_params(self) -> dict[str, Any]:
        return {self.period_unit().value: 5, "color": "#0044aa"}

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        return int(params[self.period_unit().value])

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        period = int(params[self.period_unit().value])
        view = self.period_view(series, params)
        middle = view.rolling(period, lambda windows: windows.mean(axis=1))
        width = 2 * view.rolling(period, lambda windows: windows.std(axis=1))
        return {"middle": middle, "upper": middle + width, "lower": middle - width}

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


class DailyShadedBollinger(ShadedBollinger):
    def name(self) -> str:
        return "fixture_daily_bollinger"

    def label(self) -> str:
        return "Fixture Daily Bollinger Bands"

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS


register_extension(ShadedBollinger)
register_extension(DailyShadedBollinger)
