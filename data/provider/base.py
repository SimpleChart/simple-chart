"""
data/provider/base.py

Abstract base class for data providers.

Each data source implements this interface. The app uses DataProvider to
access market data through a common API.

A provider is responsible for:
  - Fetching OHLCV bars for a symbol, timeframe, and time range
  - Returning bars as a list[Bar] sorted oldest-first
  - Fetching current market snapshots for one or more symbols
  - Raising UnsupportedTimeframeError for timeframes it cannot supply natively

Non-native timeframes (39m, 65m) are NOT the provider's problem. The
aggregator layer handles those by requesting a smaller native timeframe
and resampling. The provider only needs to handle what it can fetch directly.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta

from data.errors import UserFacingError
from data.models import (
    Bar, Level1Quote, MarketSnapshot, NewsArticle, SymbolMatch, SymbolProfile, Timeframe,
)


class ProviderConfigurationError(UserFacingError, RuntimeError):
    pass


# Active request cancellation event, independent of request priority.
_REQUEST_CANCELLATION: ContextVar[threading.Event | None] = ContextVar(
    "request_cancellation",
    default=None,
)
# True while the current context makes background (history backfill / live poll)
# requests. False means foreground.
_BACKGROUND_REQUEST: ContextVar[bool] = ContextVar(
    "background_request",
    default=False,
)
# Optional integer priority order within a background chunked fetch (0 = newest
# chunk closest to the displayed bars) so rate limiters admit chunks in commit
# order instead of letting older chunks starve the newest one.
_BACKGROUND_ORDER: ContextVar[int | None] = ContextVar(
    "background_request_order",
    default=None,
)


class RequestCancelledError(Exception):
    """A request was cancelled before it was sent."""


@contextmanager
def cancellable_requests(cancellation_event: threading.Event) -> Iterator[None]:
    """Attach cancellation_event to provider requests without changing priority."""
    token = _REQUEST_CANCELLATION.set(cancellation_event)
    try:
        yield
    finally:
        _REQUEST_CANCELLATION.reset(token)


def request_cancellation() -> threading.Event | None:
    """Cancellation event of the current request context, if any."""
    return _REQUEST_CANCELLATION.get()


def is_background_request() -> bool:
    """True while the current context makes background-priority requests."""
    return _BACKGROUND_REQUEST.get()


@contextmanager
def background_requests(cancellation_event: threading.Event) -> Iterator[None]:
    """
    Mark provider requests made in this context as background work.

    Providers that pace requests may admit foreground requests first and drop
    a background request whose cancellation_event is set before it is sent.
    """
    background_token = _BACKGROUND_REQUEST.set(True)
    cancel_token = _REQUEST_CANCELLATION.set(cancellation_event)
    try:
        yield
    finally:
        _REQUEST_CANCELLATION.reset(cancel_token)
        _BACKGROUND_REQUEST.reset(background_token)


@contextmanager
def background_request_order_scope(order: int) -> Iterator[None]:
    """Tag background requests in this context with their commit-order index."""
    token = _BACKGROUND_ORDER.set(order)
    try:
        yield
    finally:
        _BACKGROUND_ORDER.reset(token)


def background_request_order() -> int | None:
    """Commit-order index for the current background chunk, if any."""
    return _BACKGROUND_ORDER.get()


class UnsupportedTimeframeError(Exception):
    """
    Raised when a provider is asked for a timeframe it cannot supply.

    The aggregator decides whether to synthesize by pre-checking the
    provider's native_timeframes(), not by catching this error. It raises
    this itself when a requested timeframe is neither native nor synthesizable
    from an available base timeframe.
    """


class ProviderCredentialsRejectedError(UserFacingError, RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"{provider} rejected the credentials.")


class ProviderRequestRefusedError(UserFacingError, RuntimeError):
    # A 401/403 from a provider that takes no user credentials.
    def __init__(self, provider: str) -> None:
        super().__init__(f"{provider} refused the request.")


class ProviderRateLimitedError(UserFacingError, RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"{provider} is rate limiting requests. Try again shortly.")


class ProviderUnreachableError(UserFacingError, RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"Couldn't reach {provider}. Check your connection.")


class ProviderCredentialsMalformedError(UserFacingError, RuntimeError):
    def __init__(self, provider: str) -> None:
        super().__init__(
            f"The saved {provider} credentials are malformed. "
            "Re-enter them in Settings."
        )


class MarketDataEntitlementError(UserFacingError, RuntimeError):
    pass


class HistoryUnavailableError(UserFacingError, RuntimeError):
    def __init__(self, symbol: str, timeframe: Timeframe) -> None:
        super().__init__(
            f"History is currently unavailable for {symbol} ({timeframe.value})."
        )


class HistoryJoinError(UserFacingError, RuntimeError):
    def __init__(self) -> None:
        super().__init__("Older history was not added because its prices do not line up with the recent bars.")


class UnsupportedCapabilityError(UserFacingError, RuntimeError):
    pass


class MissingMarketDataSnapshotError(UserFacingError, RuntimeError):
    def __init__(self) -> None:
        super().__init__("The provider returned no SPY market-data snapshot.")


class DataProvider:
    """
    Interface for OHLCV data sources.

    Implementations must be stateless with respect to symbols and timeframes
    — all context is passed per call. Connection setup (API keys, sessions)
    belongs in __init__. One provider instance lives for the active route and
    is shared concurrently across worker threads, so any mutable client or
    transport state must be thread-safe.
    """

    def close(self) -> None:
        """Release pooled connections. Called when a short-lived provider is finished."""

    def check_connection(self) -> None:
        raise UnsupportedCapabilityError("The provider does not support connection testing.")

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        """
        Fetch OHLCV bars for symbol between start and end (both UTC-aware).

        Returns bars sorted oldest-first. May return an empty list if the
        symbol has no data in the requested range (e.g. a newly listed stock,
        or a range that falls entirely on non-trading days).

        Raises:
            UnsupportedTimeframeError: if this provider cannot supply the
                requested timeframe natively.
        """

        raise UnsupportedCapabilityError("The provider does not support bars.")

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        """
        Fetch current market snapshots for symbols.

        Returns a mapping keyed by normalized symbol. Missing symbols may be
        omitted when the provider has no current market data for them. A
        provider that cannot determine the current session's data for a
        symbol must omit it rather than return prior-session data as current.
        """

        raise UnsupportedCapabilityError("The provider does not support snapshots.")

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        """
        Fetch Level 1 data (company name, last/change, bid/ask with sizes,
        session OHLV, previous close) for one symbol.

        Returns None when the provider has no quote data for the symbol.
        Individual fields the provider cannot supply are None on the quote.
        """

        raise UnsupportedCapabilityError("The provider does not support Level 1 quotes.")

    def fetch_company_name(self, symbol: str) -> str | None:
        """Return a company name when this provider supplies asset reference data."""
        return None

    def fetch_profile(self, symbol: str) -> SymbolProfile | None:
        return None

    def fetch_news(self, symbol: str) -> tuple[NewsArticle, ...] | None:
        return None

    def search_symbols(self, query: str) -> tuple[SymbolMatch, ...]:
        return ()

    def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date] | None:
        return None

    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        return ()

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        return ()

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        """Return the provider's earliest safe request date, if constrained."""
        return None

    def latest_history_end(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime:
        """Return the latest provider-safe endpoint for a history request."""
        return end

    def history_page_span(self, timeframe: Timeframe) -> timedelta | None:
        """
        Return the date span one history request covers, when the provider
        pages history by date. None means one request returns the whole range.
        Callers fetch longer ranges as concurrent chunks of this span.
        """
        return None

    def native_timeframes(self) -> list[Timeframe]:
        """
        Return the timeframes this provider can fetch directly.

        Used by the aggregator to determine whether to fetch directly or
        to request a base timeframe and resample. For example, a provider
        that returns [MIN5, MIN15, MIN30, DAILY, WEEKLY] cannot supply
        MIN39 or MIN65 natively — those must be synthesized from MIN5 bars.
        """
        raise UnsupportedCapabilityError("The provider does not support bars.")


def unique_symbols(symbols: list[str]) -> list[str]:
    """Normalize and deduplicate symbols while preserving input order."""
    seen: set[str] = set()
    unique: list[str] = []
    for symbol in symbols:
        normalized = symbol.strip().upper()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def price_change_fields(
    last_price: float | None,
    previous_close: float | None,
) -> tuple[float | None, float | None]:
    """Compute (change, change_percent) from last_price and previous_close."""
    if last_price is None or previous_close is None:
        return None, None
    change = last_price - previous_close
    change_percent = change / previous_close * 100.0 if previous_close != 0.0 else None
    return change, change_percent
