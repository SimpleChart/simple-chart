"""
indicators/sma.py

Simple moving averages: Daily SMA (trading days) and SMA (chart bars). Both
use the same formula; period_unit() decides what it counts. Each instance is
one line, so several lengths are several instances.

Daily SMA: each intraday value averages the prior completed daily closes in
the window and the current bar's close. Each weekly value uses the latest
daily close in that week, including the forming daily row when available.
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
        return "Daily Simple Moving Average"

    def identity_params(self) -> tuple[str, ...]:
        return ("days",)

    def default_params(self) -> dict[str, Any]:
        return {
            "days": 50,
            **_line_params("#00BFFF"),
            "smooth_intraday": True,
        }

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return f"Daily SMA {int(params['days'])}"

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
        prefix = (
            np.cumsum(np.concatenate(([0.0], view.history)))
            if days > 1
            else None
        )

        def formula(rows: PeriodView) -> np.ndarray:
            return _sma(rows, days, prefix=prefix)

        values = (
            smooth_intraday(formula, view, series)
            if params["smooth_intraday"]
            else formula(view)
        )
        return {f"sma_{days}": values}


class BarsSMAIndicator(ChartExtension):

    def name(self) -> str:
        return "sma_bars"

    def label(self) -> str:
        return "Simple Moving Average"

    def identity_params(self) -> tuple[str, ...]:
        return ("bars",)

    def default_params(self) -> dict[str, Any]:
        return {"bars": 20, **_line_params("#14B8A6")}

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return f"SMA {int(params['bars'])}"

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        return int(params["bars"])

    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        bars = int(params["bars"])
        return {f"sma_bars_{bars}": _sma(self.period_view(series, params), bars)}


def _line_params(color: str) -> dict[str, Any]:
    return {
        "color": color,
        "line_width": 1.0,
        "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS),
    }


def _sma(
    view: PeriodView,
    period: int,
    *,
    prefix: np.ndarray | None = None,
) -> np.ndarray:
    if period == 1:
        return view.current.copy()
    values = np.full(len(view.current), np.nan)
    if period < 1:
        return values
    ready = view.ready(period - 1)
    counts = view.counts[ready]
    if prefix is None:
        prefix = np.cumsum(np.concatenate(([0.0], view.history)))
    values[ready] = (
        prefix[counts] + view.current[ready] - prefix[counts - period + 1]
    ) / period
    return values


register_extension(SMAIndicator)
register_extension(BarsSMAIndicator)
