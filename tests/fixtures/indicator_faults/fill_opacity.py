from typing import Any

import numpy as np

from simplechart.api import (
    ChartExtension, ChartExtensionRender, FillBetweenRender, OHLCVSeries, register_extension,
)


class FillOpacity(ChartExtension):
    def name(self) -> str:
        return "fill_opacity"

    def label(self) -> str:
        return "Fill Opacity"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        return {self.name(): np.zeros(len(series))}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        line = self.compute(series, params)[self.name()]
        return ChartExtensionRender(fills=[FillBetweenRender(self.name(), line, line + 1, "#0055aa", 30)])


register_extension(FillOpacity)
