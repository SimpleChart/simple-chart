"""
data/aggregator.py

Synthesizes non-native timeframes by resampling smaller bars.

The two timeframes that no provider supplies natively are MIN39 and MIN65.
Both are synthesized from MIN5 (with MIN1 as a fallback); see the comment on
SYNTHESIS_BASES below for why MIN5 is preferred even for MIN39, where 39 is
not evenly divisible by 5.

All other timeframes are passed through to the provider unchanged.

The Aggregator wraps a DataProvider and exposes the same fetch_bars()
interface, so the cache/controller layer never needs to know whether a
timeframe is native or synthesized.

Grouping strategy:
  Bars are grouped into periods anchored to the NYSE session open (9:30 AM ET).
  Period 0 starts at 9:30, period 1 starts at 9:30 + period_minutes, etc.
  The grouping key is (date, period_index) so periods reset each trading day.
  OHLCV is then reduced across each group in the standard way:
    open   = first bar's open
    high   = max of all highs
    low    = min of all lows
    close  = last bar's close
    volume = sum of all volumes
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from data.models import (
    Bar, Level1Quote, MarketSnapshot, NewsArticle, OHLCVSeries, SymbolMatch, SymbolProfile, Timeframe,
)
from data.provider.base import DataProvider, UnsupportedTimeframeError
from data.session import (
    bucket_start as _bucket_start,
    completed_week_start,
    exchange_day_start,
    is_regular_session_timestamp,
    session_period as _session_period,
)
from data.trading_hours import TradingHours, default_trading_hours

# Ordered list of base timeframes to try for each non-native timeframe.
# The aggregator picks the first one the active provider supports.
#
# MIN65: prefer MIN5 (13 bars/period) over MIN1 (65 bars/period). Fewer
#        base bars to fetch and process for the same output.
# MIN39: 39 is not evenly divisible by 5, so MIN5-based synthesis produces
#        bars of approximately 35–40 minutes (7–8 base bars per group) rather
#        than exactly 39 minutes. In practice the grouping key
#        (minutes_elapsed // 39) still yields exactly 10 bars per trading day,
#        which is correct. MIN5 is preferred because yfinance supplies 60 days
#        of 5m history vs only 7 days of 1m history — vastly more useful.
#        MIN1 is kept as a fallback in case the provider doesn't support MIN5.
SYNTHESIS_BASES: dict[Timeframe, tuple[Timeframe, ...]] = {
    Timeframe.MIN39: (Timeframe.MIN5, Timeframe.MIN1),
    Timeframe.MIN65: (Timeframe.MIN5, Timeframe.MIN1),
}
SYNTHESIZED_TIMEFRAMES: tuple[Timeframe, ...] = tuple(SYNTHESIS_BASES)


@dataclass(frozen=True, slots=True)
class OlderSource:
    serves_symbol: Callable[[str], bool]
    trading_hours: Callable[[str], TradingHours | None]
    open: Callable[[], AbstractContextManager[Aggregator]]


class Aggregator:
    """
    Wraps a DataProvider and transparently synthesizes non-native timeframes.

    For native timeframes, calls the provider directly.
    For MIN39 and MIN65, fetches a smaller base timeframe and resamples.
    """

    def __init__(
        self,
        provider: DataProvider,
        trading_hours: Callable[[str], TradingHours | None] = default_trading_hours,
        older: OlderSource | None = None,
    ) -> None:
        self._provider = provider
        self.trading_hours = trading_hours
        self._older = older

    def older_source(
        self, symbol: str, timeframe: Timeframe,
    ) -> Callable[[], AbstractContextManager[Aggregator]] | None:
        older = self._older
        if older is None or not timeframe.is_intraday or not older.serves_symbol(symbol):
            return None
        hours = self.trading_hours(symbol)
        if hours is not None and older.trading_hours(symbol) == hours:
            return older.open
        return None

    def series(self, symbol: str, timeframe: Timeframe, bars: list[Bar]) -> OHLCVSeries:
        return OHLCVSeries(symbol, timeframe, bars, self.trading_hours(symbol))

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        """
        Fetch bars for the given timeframe, synthesizing if necessary.

        For native timeframes the provider is called directly.
        For MIN39/MIN65 the provider is asked for base-timeframe bars and
        the result is resampled into the target timeframe.
        """
        native_timeframe = self.native_timeframe(timeframe)
        if native_timeframe == timeframe:
            return self._provider.fetch_bars(symbol, timeframe, start, end)

        base_bars = self._provider.fetch_bars(
            symbol,
            native_timeframe,
            start,
            end,
        )
        return resample(base_bars, timeframe, self.trading_hours(symbol))

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return self._provider.fetch_snapshots(symbols)

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return self._provider.fetch_level1(symbol)

    def fetch_company_name(self, symbol: str) -> str | None:
        return self._provider.fetch_company_name(symbol)

    def fetch_profile(self, symbol: str) -> SymbolProfile | None:
        return self._provider.fetch_profile(symbol)

    def fetch_news(self, symbol: str) -> tuple[NewsArticle, ...] | None:
        return self._provider.fetch_news(symbol)

    def search_symbols(self, query: str) -> tuple[SymbolMatch, ...]:
        return self._provider.search_symbols(query)

    def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date] | None:
        return self._provider.fetch_upcoming_earnings(symbol)

    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        return self._provider.fetch_past_earnings(symbol)

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        return self._provider.fetch_dividend_dates(symbol)

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        return self._provider.earliest_history_start(
            self.native_timeframe(timeframe),
            end,
        )

    def latest_history_end(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime:
        return self._provider.latest_history_end(
            self.native_timeframe(timeframe),
            end,
        )

    def history_page_span(self, timeframe: Timeframe) -> timedelta | None:
        return self._provider.history_page_span(self.native_timeframe(timeframe))

    def native_timeframe(self, timeframe: Timeframe) -> Timeframe:
        available = self._provider.native_timeframes()
        if timeframe in available:
            return timeframe
        if timeframe not in SYNTHESIS_BASES:
            raise UnsupportedTimeframeError(
                f"No synthesis strategy defined for {timeframe!r}."
            )
        return _select_base(timeframe, available)

    def completed_history_end(
        self,
        timeframe: Timeframe,
        endpoint: datetime,
        hours: TradingHours | None,
    ) -> datetime:
        native_timeframe = self.native_timeframe(timeframe)
        if native_timeframe == Timeframe.DAILY:
            return exchange_day_start(endpoint, hours)
        if native_timeframe == Timeframe.WEEKLY:
            return completed_week_start(endpoint)

        period_minutes = native_timeframe.minutes
        if period_minutes is None:
            raise ValueError(
                f"No completed-interval boundary for {native_timeframe!r}."
            )
        return _bucket_start(endpoint, period_minutes, hours)

    def refresh_start(
        self,
        timeframe: Timeframe,
        coverage_end: datetime,
        hours: TradingHours | None,
    ) -> datetime:
        if self.native_timeframe(timeframe) == timeframe:
            return coverage_end
        period_minutes = timeframe.minutes
        if period_minutes is None:
            raise ValueError(f"Cannot synthesize non-intraday {timeframe!r}.")
        return _bucket_start(coverage_end, period_minutes, hours)

    def synthesize_cached_bars(
        self,
        bars: list[Bar],
        target: Timeframe,
        hours: TradingHours | None,
    ) -> list[Bar]:
        if self.native_timeframe(target) == target:
            raise ValueError(f"Cannot synthesize native timeframe {target!r}.")
        return resample(bars, target, hours)


# ------------------------------------------------------------------
# Base timeframe selection
# ------------------------------------------------------------------

def _select_base(target: Timeframe, available: list[Timeframe]) -> Timeframe:
    """
    Pick the best available base timeframe for synthesizing target.

    Iterates the priority list for target and returns the first entry that
    the provider supports. Raises UnsupportedTimeframeError if none match.
    """
    for candidate in SYNTHESIS_BASES[target]:
        if candidate in available:
            return candidate
    raise UnsupportedTimeframeError(
        f"Cannot synthesize {target!r}. Required base timeframes "
        f"{SYNTHESIS_BASES[target]} are not supported by the active provider."
    )


# ------------------------------------------------------------------
# Resampling
# ------------------------------------------------------------------

def resample(
    bars: list[Bar],
    target: Timeframe,
    hours: TradingHours | None,
) -> list[Bar]:
    """
    Resample a list of bars into a larger timeframe.

    bars must be sorted oldest-first and all belong to the same symbol.
    Returns a new list of bars sorted oldest-first.
    """
    period_minutes = target.minutes
    if period_minutes is None:
        raise ValueError(f"Cannot resample into non-intraday timeframe {target!r}.")

    # Group bars by (date, period_index), preserving insertion order.
    groups: dict[tuple[date, int], list[Bar]] = {}
    for bar in bars:
        key = _group_key(bar.timestamp, period_minutes, hours)
        groups.setdefault(key, []).append(bar)

    return [combine_bars(group_bars) for group_bars in groups.values()]


def synthesize_bars(
    bars: list[Bar],
    target: Timeframe,
    hours: TradingHours | None,
) -> list[Bar]:
    """Filter regular-session bars when declared, then resample into target."""
    if hours is not None and hours.regular_session_only:
        bars = [bar for bar in bars if is_regular_session_timestamp(bar.timestamp, hours)]
    return resample(bars, target, hours)


def _group_key(
    ts: datetime,
    period_minutes: int,
    hours: TradingHours | None,
) -> tuple[date, int]:
    session_open, period_index = _session_period(ts, period_minutes, hours)
    return (session_open.date(), period_index)


def combine_bars(bars: list[Bar], *, timestamp: datetime | None = None) -> Bar:
    """
    Combine a group of bars into a single bar using standard OHLCV rules:
      open   = first bar's open
      high   = max of all highs
      low    = min of all lows
      close  = last bar's close
      volume = sum of all volumes
      timestamp = first bar's timestamp (the open of the period)
    """
    return Bar(
        timestamp=bars[0].timestamp if timestamp is None else timestamp,
        open=bars[0].open,
        high=max(b.high for b in bars),
        low=min(b.low for b in bars),
        close=bars[-1].close,
        volume=sum(b.volume for b in bars),
        vwap=None,  # VWAP cannot be meaningfully reconstructed from OHLCV
    )
