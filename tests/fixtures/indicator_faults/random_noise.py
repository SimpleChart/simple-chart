from random import random
from typing import Any

import numpy as np

from simplechart.api import ChartExtension, OHLCVSeries, register_extension


class RandomNoise(ChartExtension):
    def name(self) -> str:
        return "random_noise"

    def label(self) -> str:
        return "Random Noise"

    def default_params(self) -> dict[str, Any]:
        return {}

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        return {self.name(): np.full(len(series), random())}


register_extension(RandomNoise)
