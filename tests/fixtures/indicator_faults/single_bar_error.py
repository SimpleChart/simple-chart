from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class SingleBarError(ChartExtension):
    def name(self) -> str:
        return "single_bar_error"

    def label(self) -> str:
        return "Single-Bar Error"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        if len(series) == 1:
            raise ValueError("Need at least two bars")
        return {self.name(): np.zeros(len(series))}


register_extension(SingleBarError)
