"""
app/data_quality/models.py

Protocols, data models, and value-formatting helpers shared across the
Data Quality tab components.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol

from app.bar_comparison import BarComparisonResult
from data.models import Bar, BarInspection, Timeframe


class BarComparisonServiceLike(Protocol):
    def compare(
        self,
        origin_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        cached_bar: Bar,
        should_cancel: Callable[[], bool] = ...,
    ) -> BarComparisonResult: ...


@dataclass(frozen=True)
class SymbolRefreshPlan:
    """
    What refreshing one symbol from its source replaces, as of planning.
    ``hides_older_intraday`` is true when the source limits intraday history,
    so cached intraday bars older than ``intraday_days`` stop being shown.
    ``refresh`` starts the refresh.
    """

    intraday_days: int
    daily_since: date
    hides_older_intraday: bool
    refresh: Callable[[], None]


SymbolRefreshState = Literal["running", "done", "failed"]


@dataclass(frozen=True)
class SymbolRefreshStatus:
    """The status line of one symbol's latest refresh."""

    state: SymbolRefreshState
    text: str

    @property
    def running(self) -> bool:
        return self.state == "running"


class SymbolRefresher(Protocol):
    def plan_symbol_refresh(
        self,
        cache_namespace: str,
        symbol: str,
    ) -> SymbolRefreshPlan | None:
        """The plan, or None when the source is not connected."""
        ...

    def connect_symbol_rewound(self, slot: Callable[[str, str], None]) -> None:
        """Call slot(cache_namespace, symbol) each time a symbol is rewound."""
        ...

    def symbol_refresh_status(
        self,
        cache_namespace: str,
        symbol: str,
    ) -> SymbolRefreshStatus | None:
        """The symbol's latest refresh status, or None if never refreshed."""
        ...

    def connect_symbol_refresh_status(
        self,
        slot: Callable[[str, str], None],
    ) -> None:
        """Call slot(cache_namespace, symbol) each time its status changes."""
        ...


def inspection_status(inspection: BarInspection) -> str:
    if inspection.correction_error is not None:
        return "Correction conflict"
    if inspection.correction is not None:
        return "Corrected"
    return "Uncorrected"


def format_deviation(value: float | None) -> str:
    if value is None:
        return ""
    if math.isinf(value):
        return "Invalid"
    return f"{value:.2f}%"


def format_number(value: float | int) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:.6f}".rstrip("0").rstrip(".")
