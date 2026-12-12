"""
indicators/rsi/__init__.py

Relative Strength Index (RSI) indicator.

RSI measures momentum by comparing the magnitude of recent gains to recent
losses. It oscillates between 0 and 100. Readings above 70 are conventionally
overbought; below 30 is oversold.

The "days" parameter counts trading sessions. Each intraday bar applies
Wilder smoothing to the prior completed daily state using the change from
the previous daily close to the current bar's close.
Each weekly value uses the latest daily close in that week, including the
forming daily row when available.

RSI is a panel indicator — it draws in a dedicated panel below the price
chart rather than overlaying the price axis. See render_target().
"""

from typing import Any

import numpy as np

from indicators.rsi._kernel import rsi_from_averages, wilder_averages, wilder_seed_sums
from simplechart.api import ChartExtension, OHLCVSeries, PeriodUnit, PeriodView, register_extension

_CONVERGENCE_PERIODS = 8


class RSIIndicator(ChartExtension):

    def name(self) -> str:
        return "rsi"

    def label(self) -> str:
        return "Daily Relative Strength Index (RSI)"

    def identity_params(self) -> tuple[str, ...]:
        return ("days",)

    def default_params(self) -> dict[str, Any]:
        return {
            "days":             14,        # RSI period in trading days
            "color":            "#3d3846", # dark charcoal
            "overbought_level": 70.0,
            "oversold_level":   30.0,
        }

    def render_target(self) -> str:
        return "rsi"

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        return f"Daily RSI {int(params['days'])}"

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        # Wilder smoothing forgets its seed half as fast as an EMA (alpha = 1/p
        # instead of 2/(p+1)); after this many periods the seed's weight is
        # (1 - 1/p) ** (8p) ~= e**-8, so values on the visible bars match
        # full-history values.
        return int(params["days"]) * _CONVERGENCE_PERIODS

    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        days = int(params["days"])
        n = len(series.bars)
        values = _rsi(self.period_view(series, params), days)
        return {
            f"rsi_{days}":                 values,
            f"rsi_{days}_ref_overbought": np.full(n, float(params["overbought_level"])),
            f"rsi_{days}_ref_oversold":   np.full(n, float(params["oversold_level"])),
        }


def _rsi(view: PeriodView, period: int) -> np.ndarray:
    values = np.full(len(view.current), np.nan)
    if period < 1:
        return values
    ready = np.flatnonzero(view.ready(period) & view.unbroken)
    counts = view.counts[ready]
    previous = counts - 1
    changes = view.current[ready].astype(float, copy=False) - view.history[previous]
    gains = np.maximum(changes, 0.0)
    losses = np.maximum(-changes, 0.0)

    seed = counts == period
    if seed.any():
        gain_sum, loss_sum = wilder_seed_sums(view.history, period - 1)
        gains[seed] += gain_sum
        losses[seed] += loss_sum

    warmed = ~seed
    if warmed.any():
        daily_gains, daily_losses = wilder_averages(view.history, period)
        gains[warmed] += daily_gains[previous[warmed]] * (period - 1)
        losses[warmed] += daily_losses[previous[warmed]] * (period - 1)
    values[ready] = rsi_from_averages(gains / period, losses / period)
    return values


register_extension(RSIIndicator)
