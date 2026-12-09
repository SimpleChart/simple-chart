from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class UnprefixedKey(ChartExtension):
    def name(self) -> str:
        return "unprefixed_key"

    def label(self) -> str:
        return "Unprefixed Key"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        return {"value": np.zeros(len(series))}


register_extension(UnprefixedKey)
