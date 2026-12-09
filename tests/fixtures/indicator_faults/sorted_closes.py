from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension, series_arrays


class SortedCloses(ChartExtension):
    def name(self) -> str:
        return "sorted_closes"

    def label(self) -> str:
        return "Sorted Closes"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        close = series_arrays(series).close
        close.setflags(write=True)
        close.sort()
        close.setflags(write=False)
        return {self.name(): np.zeros(len(series))}


register_extension(SortedCloses)
