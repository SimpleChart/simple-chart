from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class RememberedSymbol(ChartExtension):
    __slots__ = ("last_symbol", "switched")

    def __init__(self) -> None:
        self.last_symbol: str | None = None
        self.switched = False

    def name(self) -> str:
        return "remembered_symbol"

    def label(self) -> str:
        return "Remembered Symbol"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        if self.last_symbol is not None and self.last_symbol != series.symbol:
            self.switched = True
        self.last_symbol = series.symbol
        return {self.name(): np.full(len(series), float(self.switched))}


register_extension(RememberedSymbol)
