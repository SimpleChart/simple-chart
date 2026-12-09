from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, Timeframe, register_extension


class WeeklySize(ChartExtension):
    def name(self) -> str:
        return "weekly_size"

    def label(self) -> str:
        return "Weekly Size"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        count = len(series)
        if series.timeframe == Timeframe.WEEKLY and count >= 200:
            count -= 1
        return {self.name(): np.zeros(count)}


register_extension(WeeklySize)
