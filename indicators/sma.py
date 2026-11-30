"""
indicators/sma.py

Simple Moving Average indicator.

One SMAIndicator instance represents one MA line on the chart. To display
multiple MAs (e.g. 50-day and 200-day simultaneously), the controller adds
two separate instances with different "days" params. The registry maps the
name "sma" to this class; the chart distinguishes individual lines by the
series key returned from compute() — e.g. "sma_50" vs "sma_200".

The "days" parameter counts trading sessions. Each intraday value averages
the prior completed daily closes in the window and the current bar's close.
Each weekly value uses the latest daily close in that week, including the
forming daily row when available.
"""

from typing import Any

import numpy as np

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


class SMAIndicator(ChartExtension):

    def name(self) -> str:
        return "sma"

    def label(self) -> str:
        return "Simple Moving Average"

    def identity_params(self) -> tuple[str, ...]:
        return ("days",)

    def default_params(self) -> dict[str, Any]:
        return {
            "days": 50,
            "color": "#00BFFF",
            "line_width": 1.0,
            "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS),
            "smooth_intraday": False,
        }

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return f"SMA {series_key[4:]}"

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        # A window SMA is exact once its full window of bars is loaded.
        return int(params["days"])

    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        days = int(params["days"])
        view = self.period_view(series, params)

        def formula(rows: PeriodView) -> np.ndarray:
            return _sma(rows, days)

        values = (
            smooth_intraday(formula, view, series)
            if params.get("smooth_intraday", False)
            else formula(view)
        )
        return {f"sma_{days}": values}


def _sma(view: PeriodView, period: int) -> np.ndarray:
    if period == 1:
        return view.current.copy()
    values = np.full(len(view.current), np.nan)
    if period < 1:
        return values
    ready = view.ready(period - 1)
    counts = view.counts[ready]
    prefix = np.cumsum(np.concatenate(([0.0], view.history)))
    values[ready] = (
        prefix[counts] + view.current[ready] - prefix[counts - period + 1]
    ) / period
    return values


register_extension(SMAIndicator)
