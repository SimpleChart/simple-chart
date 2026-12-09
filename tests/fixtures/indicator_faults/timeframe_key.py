from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class TimeframeKey(ChartExtension):
    def name(self) -> str:
        return "timeframe_key"

    def label(self) -> str:
        return "Timeframe Key"

    def default_params(self) -> dict[str, Any]:
        return {}

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return "Value"

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        return {f"{self.name()}_{series.timeframe.value}": np.zeros(len(series))}


register_extension(TimeframeKey)
