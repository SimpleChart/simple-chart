"""
data/models.py

Core data contracts for SimpleChart. Every other module imports from here.
These are plain dataclasses with no I/O, no business logic, and no external
dependencies beyond the standard library.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from data.trading_hours import US_EQUITY, TradingHours

ChartTimeMode = Literal["Local", "Market"]


class Timeframe(str, Enum):
    """
    Supported chart timeframes.

    Inherits from str so a Timeframe can be used anywhere a plain string is
    expected (e.g. as a SQLite column value or dict key) without explicit
    conversion.

    MIN5, MIN15, MIN30, MIN39, MIN65 are intraday bars.
    DAILY and WEEKLY are end-of-day bars.

    MIN39 and MIN65 are non-standard — no data provider supplies them natively.
    They are synthesized in data/aggregator.py by resampling smaller bars.
    """

    MIN1 = "1m"    # internal use only — base for MIN39 aggregation, not user-chartable
    MIN5 = "5m"
    MIN15 = "15m"
    MIN30 = "30m"
    MIN39 = "39m"
    MIN65 = "65m"
    DAILY = "daily"
    WEEKLY = "weekly"

    @property
    def is_intraday(self) -> bool:
        """True for any timeframe shorter than a full trading day."""
        return self in _INTRADAY_TIMEFRAMES

    @property
    def minutes(self) -> int | None:
        """
        Bar duration in minutes. Returns None for DAILY and WEEKLY since those
        don't have a fixed minute count (trading day length varies slightly).
        """
        return _TIMEFRAME_MINUTES.get(self)


_TIMEFRAME_MINUTES: dict[Timeframe, int] = {
    Timeframe.MIN1: 1,
    Timeframe.MIN5: 5,
    Timeframe.MIN15: 15,
    Timeframe.MIN30: 30,
    Timeframe.MIN39: 39,
    Timeframe.MIN65: 65,
}
_INTRADAY_TIMEFRAMES: frozenset[Timeframe] = frozenset(_TIMEFRAME_MINUTES)
CHART_TIMEFRAMES: tuple[Timeframe, ...] = (
    Timeframe.MIN5,
    Timeframe.MIN15,
    Timeframe.MIN30,
    Timeframe.MIN39,
    Timeframe.MIN65,
    Timeframe.DAILY,
    Timeframe.WEEKLY,
)


@dataclass(frozen=True, slots=True)
class Bar:
    """
    A single OHLCV bar.

    frozen=True makes Bar immutable and hashable — safe to use as a dict key
    or in a set, and prevents accidental mutation after the data layer returns it.

    timestamp is always UTC. The chart layer is responsible for converting to
    the user's local time for display if needed.

    vwap is optional — not all providers supply it, and it is not the same as
    Anchored VWAP (which is computed by the indicator engine from OHLCV data).
    """

    timestamp: datetime   # UTC, timezone-aware
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: float | None = None


@dataclass(frozen=True)
class BarCorrection:
    cache_namespace: str
    symbol: str
    timeframe: Timeframe
    timestamp: datetime
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int | None = None


@dataclass(frozen=True)
class BarInspection:
    cache_namespace: str
    symbol: str
    timeframe: Timeframe
    raw_bar: Bar
    effective_bar: Bar
    correction: BarCorrection | None
    correction_error: str | None


@dataclass(frozen=True)
class SuspiciousBarCandidate:
    inspection: BarInspection
    deviation_percent: float


@dataclass
class OHLCVSeries:
    """
    An ordered sequence of bars for a single symbol and timeframe.

    bars is sorted oldest-first. This matches the natural order for indicator
    computation (indicators read left to right) and for SQLite queries
    (ORDER BY timestamp ASC).
    """

    symbol: str
    timeframe: Timeframe
    bars: list[Bar] = field(default_factory=list)
    hours: TradingHours | None = US_EQUITY

    def __len__(self) -> int:
        return len(self.bars)

    def __bool__(self) -> bool:
        return len(self.bars) > 0


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    last_price: float | None
    change: float | None
    change_percent: float | None
    previous_close: float | None
    timestamp: datetime | None


@dataclass(frozen=True)
class Level1Quote:
    """
    Level 1 market data for one symbol: top-of-book quote plus the
    current session's stats. Any field a provider cannot supply is None.
    Bid/ask sizes are in round lots, the conventional Level 1 unit.
    """

    symbol: str
    company_name: str | None
    last_price: float | None
    change: float | None
    change_percent: float | None
    bid: float | None
    bid_size: int | None
    ask: float | None
    ask_size: int | None
    open: float | None
    high: float | None
    low: float | None
    volume: int | None
    previous_close: float | None


@dataclass(frozen=True)
class AssetReference:
    symbol: str
    company_name: str
    refreshed_at: datetime
    source: str


@dataclass(frozen=True)
class Holding:
    symbol: str
    name: str
    weight: float


@dataclass(frozen=True)
class SymbolProfile:
    name: str | None = None
    description: str | None = None
    float_shares: int | None = None
    is_etf: bool = False
    issuer: str | None = None
    benchmark: str | None = None
    management_fee: float | None = None
    expense_ratio: float | None = None
    holdings: tuple[Holding, ...] = ()


@dataclass(frozen=True)
class NewsArticle:
    headline: str
    publisher: str | None
    published: datetime | None  # Timezone-aware UTC, if known.
    url: str | None


@dataclass(frozen=True)
class SymbolMatch:
    symbol: str
    name: str
    exchange: str


@dataclass(frozen=True)
class ChartExtensionStoreRecord:
    record_id: int
    store_key: str
    symbol: str
    sort_key: int
    payload: dict[str, Any]
