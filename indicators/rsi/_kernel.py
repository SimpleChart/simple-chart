"""
indicators/rsi/_kernel.py

Compiled RSI kernel.

This module is eligible for mypyc compilation. It keeps the recurrence loop
outside the indicator glue so RSI follows the same boundary as EMA.
"""

import numpy as np


def rsi(closes: np.ndarray, period: int) -> np.ndarray:
    """
    Compute RSI using Wilder's smoothing method.

    Returns an array of the same length as closes. The first `period` values
    are NaN because RSI needs `period` changes to seed its averages.
    """
    avg_gains, avg_losses = wilder_averages(closes, period)
    return rsi_from_averages(avg_gains, avg_losses)


def wilder_averages(closes: np.ndarray, period: int) -> list[np.ndarray]:
    """Return average gain and loss through each close, with NaN before the seed."""
    n: int = len(closes)
    if period < 1 or n < period + 1:
        return [np.full(n, np.nan), np.full(n, np.nan)]

    close_list: list[float] = closes.astype(float, copy=False).tolist()
    gain_sum: float = 0.0
    loss_sum: float = 0.0
    for i in range(1, period + 1):
        delta: float = close_list[i] - close_list[i - 1]
        if delta > 0.0:
            gain_sum += delta
        else:
            loss_sum -= delta

    nan: float = float("nan")
    out_gains: list[float] = [nan] * n
    out_losses: list[float] = [nan] * n
    avg_gain: float = gain_sum / period
    avg_loss: float = loss_sum / period
    out_gains[period] = avg_gain
    out_losses[period] = avg_loss

    decay: float = float(period - 1)
    period_f: float = float(period)
    for i in range(period + 1, n):
        change: float = close_list[i] - close_list[i - 1]
        gain: float = change if change > 0.0 else 0.0
        loss: float = -change if change < 0.0 else 0.0

        avg_gain = (avg_gain * decay + gain) / period_f
        avg_loss = (avg_loss * decay + loss) / period_f
        out_gains[i] = avg_gain
        out_losses[i] = avg_loss

    return [np.asarray(out_gains, dtype=float), np.asarray(out_losses, dtype=float)]


def wilder_seed_sums(closes: np.ndarray, changes: int) -> np.ndarray:
    """Return total gain and loss over the first `changes` price changes."""
    close_list: list[float] = closes[: changes + 1].astype(float, copy=False).tolist()
    gain_sum: float = 0.0
    loss_sum: float = 0.0
    for i in range(1, changes + 1):
        change: float = close_list[i] - close_list[i - 1]
        if change > 0.0:
            gain_sum += change
        else:
            loss_sum -= change
    return np.array([gain_sum, loss_sum])


def rsi_from_averages(avg_gains: np.ndarray, avg_losses: np.ndarray) -> np.ndarray:
    has_loss = avg_losses != 0.0
    strength = np.zeros_like(avg_gains)
    np.divide(avg_gains, avg_losses, out=strength, where=has_loss)
    return np.where(has_loss, 100.0 - 100.0 / (1.0 + strength), 100.0)
