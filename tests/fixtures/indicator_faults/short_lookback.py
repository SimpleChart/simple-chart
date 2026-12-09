from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class ShortLookback(ChartExtension):
    def name(self) -> str:
        return "short_lookback"

    def label(self) -> str:
        return "Short Lookback"

    def default_params(self) -> dict[str, Any]:
        return {"bars": 20}

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        return 5

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        values = self.period_view(series, params).rolling(int(params["bars"]), lambda rows: rows.mean(axis=1))
        return {self.name(): values}


register_extension(ShortLookback)
