"""
indicators/ema/__init__.py

Exponential Moving Average indicator.

The "days" parameter counts trading sessions. Each intraday bar applies one
EMA step to the prior completed daily state using the current bar's close.
Each weekly value uses the latest daily close in that week, including the
forming daily row when available.
The smoothing factor k = 2 / (period + 1) gives recent closes more weight.
"""

from typing import Any

import numpy as np

from indicators.ema._kernel import ema as _ema_kernel
from simplechart.api import (
    ChoiceParam,
    ChartExtension,
    LINE_STYLE_OPTIONS,
    OHLCVSeries,
    PeriodUnit,
    PeriodView,
    register_extension,
    smooth_intraday,
)

_CONVERGENCE_PERIODS = 4


class EMAIndicator(ChartExtension):

    def name(self) -> str:
        return "ema"

    def label(self) -> str:
        return "Daily Exponential Moving Average"

    def identity_params(self) -> tuple[str, ...]:
        return ("days",)

    def default_params(self) -> dict[str, Any]:
        return {
            "days": 20,
            "color": "#FF8C00",
            "line_width": 1.0,
            "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS),
            "smooth_intraday": False,
        }

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return f"Daily EMA {int(params['days'])}"

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        # The recurrence never fully forgets its seed; after this many periods
        # the seed's weight is (1 - 2 / (p + 1)) ** (4p) ~= e**-8, so values on
        # the visible bars match full-history values.
        return int(params["days"]) * _CONVERGENCE_PERIODS

    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        days = int(params["days"])
        view = self.period_view(series, params)
        history_ema: np.ndarray | None = None

        def formula(rows: PeriodView) -> np.ndarray:
            nonlocal history_ema
            if days > 1 and history_ema is None:
                history_ema = _ema_kernel(rows.history, days)
            return _ema(rows, days, history_ema=history_ema)

        values = (
            smooth_intraday(formula, view, series)
            if params["smooth_intraday"]
            else formula(view)
        )
        return {f"ema_{days}": values}


def _ema(
    view: PeriodView,
    period: int,
    *,
    history_ema: np.ndarray | None = None,
) -> np.ndarray:
    if period == 1:
        return view.current.copy()
    values = np.full(len(view.current), np.nan)
    if period < 1:
        return values
    ready = np.flatnonzero(view.ready(period - 1) & view.unbroken)
    counts = view.counts[ready]
    seed = counts == period - 1
    if seed.any():
        values[ready[seed]] = (view.history[:period - 1].sum() + view.current[ready[seed]]) / period

    warmed = ~seed
    if warmed.any():
        if history_ema is None:
            history_ema = _ema_kernel(view.history, period)
        prior_ema = history_ema[counts[warmed] - 1]
        k = 2.0 / (period + 1)
        values[ready[warmed]] = k * view.current[ready[warmed]] + (1.0 - k) * prior_ema
    return values


register_extension(EMAIndicator)
