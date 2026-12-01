"""
providers/yahoo/implementation.py

yfinance implementation of DataProvider. Used during development and testing
in place of a paid Alpaca subscription.

yfinance is an unofficial Yahoo Finance client. It is well-maintained and
widely used, but being unofficial means it can break if Yahoo changes its
API. For development purposes this is acceptable.

Intraday history limits (Yahoo Finance):
  - 5m, 15m, 30m: ~60 days back
  - These limits are fine for development; production will use Alpaca.

"""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from numbers import Real
from typing import Any, Never, cast
from urllib.parse import urlsplit

import pandas as pd
import yfinance as yf
from curl_cffi.requests import exceptions as curl_exceptions
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

from data.aggregator import combine_bars
from data.calendar import session_date_anchor
from data.errors import describe, http_status
from data.models import (
    Bar,
    Holding,
    Level1Quote,
    MarketSnapshot,
    NewsArticle,
    SymbolMatch,
    SymbolProfile,
    Timeframe,
)
from data.timestamps import ms_to_datetime
from data.provider.base import (
    MissingMarketDataSnapshotError,
    DataProvider,
    HistoryUnavailableError,
    ProviderRateLimitedError,
    ProviderRequestRefusedError,
    ProviderUnreachableError,
    UnsupportedTimeframeError,
)
from data.session import MARKET_TIMEZONE, daily_bar_date, daily_date_start
from providers.yahoo import PROVIDER


yf.config.debug.hide_exceptions = False


# Mapping from our Timeframe enum to yfinance interval strings.
# MIN39 and MIN65 are intentionally absent — they are not native to Yahoo
# Finance and must be synthesized by the aggregator from MIN5 bars.
_TIMEFRAME_MAP: dict[Timeframe, str] = {
    Timeframe.MIN1:   "1m",    # ~7-day history limit on Yahoo Finance
    Timeframe.MIN5:   "5m",
    Timeframe.MIN15:  "15m",
    Timeframe.MIN30:  "30m",
    Timeframe.DAILY:  "1d",
}

_LOGGER = logging.getLogger(__name__)

# What yfinance's history raises for a failed request: its own rate-limit
# error and curl_cffi's transport and HTTP errors.
_REQUEST_ERRORS = (
    YFRateLimitError,
    curl_exceptions.ConnectionError,
    curl_exceptions.Timeout,
    curl_exceptions.HTTPError,
)


class YFinanceProvider(DataProvider):
    """
    Fetches OHLCV data from Yahoo Finance via the yfinance library.

    No authentication required — yfinance needs no API key.
    """

    def __init__(self, *, display_name: str = "Yahoo Finance") -> None:
        # The connection's name, for the neutral errors this provider raises.
        self._display_name = display_name

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        """
        Fetch bars from Yahoo Finance for the given symbol and range.

        start and end must be UTC-aware datetimes. yfinance accepts
        datetime objects directly and handles timezone conversion internally.

        Returns bars sorted oldest-first with UTC-aware timestamps.
        An empty list is returned if Yahoo has no data for the range
        (e.g. the symbol didn't exist yet, or the range is all holidays).
        """
        if timeframe == Timeframe.WEEKLY:
            return self._fetch_weekly_bars(symbol, start, end)

        interval = _TIMEFRAME_MAP.get(timeframe)
        if interval is None:
            raise UnsupportedTimeframeError(
                f"YFinanceProvider does not support {timeframe!r} natively. "
                f"Native timeframes: {self.native_timeframes()}"
            )

        ticker = yf.Ticker(symbol)
        try:
            df = ticker.history(
                interval=interval,
                start=start,
                end=end,
                auto_adjust=False,  # Yahoo's OHLC already accounts for splits.
                prepost=False,      # regular session only, no pre/post market bars
            )
        except YFPricesMissingError as exc:
            raise HistoryUnavailableError(symbol, timeframe) from exc
        except _REQUEST_ERRORS as exc:
            _raise_request_error(exc, self._display_name)

        if df.empty:
            return []

        bars = _rows_to_bars(
            df,
            drop_flat_zero_volume_placeholders=timeframe == Timeframe.DAILY,
        )
        hours = PROVIDER.trading_hours(symbol) if timeframe == Timeframe.DAILY else None
        if hours is not None and hours.open_previous_day and bars:
            last_day = daily_bar_date(bars[-1].timestamp, hours)
            session_day = hours.next_session_date(last_day)
            if session_day == last_day and bars[-1].timestamp == _normalize_timestamp(df.index[-1]):
                metadata = ticker.get_history_metadata()
                market_time = metadata.get("regularMarketTime")
                trade = (
                    _normalize_timestamp(market_time)
                    if isinstance(market_time, pd.Timestamp) and not pd.isna(market_time)
                    else _optional_timestamp(market_time)
                )
                if (
                    metadata.get("lastTrade") is not None
                    and trade is not None
                    and last_day == trade.astimezone(hours.timezone).date()
                ):
                    session_day = hours.next_session_date(hours.session_date(trade))
            if session_day != last_day:
                stamp = datetime.combine(session_day, time.min, tzinfo=hours.timezone).astimezone(UTC)
                bars[-1] = replace(bars[-1], timestamp=stamp)
        return bars

    def _fetch_weekly_bars(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        hours = PROVIDER.trading_hours(symbol)
        zone = MARKET_TIMEZONE if hours is None else hours.timezone
        monday = session_date_anchor(daily_bar_date(start, hours), Timeframe.WEEKLY)
        daily_start = daily_date_start(monday, hours)
        try:
            daily_bars = self.fetch_bars(symbol, Timeframe.DAILY, daily_start, end)
        except HistoryUnavailableError as exc:
            raise HistoryUnavailableError(symbol, Timeframe.WEEKLY) from exc.__cause__
        groups: dict[date, list[Bar]] = {}
        for bar in daily_bars:
            week = session_date_anchor(daily_bar_date(bar.timestamp, hours), Timeframe.WEEKLY)
            if week >= monday:
                groups.setdefault(week, []).append(bar)
        return [
            combine_bars(
                group,
                timestamp=datetime.combine(week, time.min, tzinfo=zone).astimezone(UTC),
            )
            for week, group in sorted(groups.items())
        ]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        requested = _unique_symbols(symbols)
        if not requested:
            return {}

        snapshots = _fetch_batch_daily_snapshots(requested)
        missing = [symbol for symbol in requested if symbol not in snapshots]
        snapshots.update(_fetch_fast_info_snapshots(missing))
        return snapshots

    def check_connection(self) -> None:
        if self.fetch_level1("SPY") is None:
            raise MissingMarketDataSnapshotError()

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        normalized = symbol.strip().upper()
        if not normalized:
            return None
        try:
            info = yf.Ticker(normalized).info
        except Exception as exc:
            # DEBUG: the Level 1 poll repeats this while the network is down.
            _LOGGER.debug("Yahoo Level 1 quote request failed: %s", describe(exc))
            return None
        return _level1_from_info(normalized, info)

    def fetch_company_name(self, symbol: str) -> str | None:
        quote = self.fetch_level1(symbol)
        return None if quote is None else quote.company_name

    def fetch_profile(self, symbol: str) -> SymbolProfile | None:
        ticker = yf.Ticker(symbol)
        try:
            info = ticker.get_info()
        except Exception as exc:
            _LOGGER.debug("Yahoo profile request failed: %s", describe(exc))
            return None
        if not isinstance(info, dict) or not info:
            return None
        name = _text(info.get("longName")) or _text(info.get("shortName"))
        description = _text(info.get("longBusinessSummary"))
        if info.get("quoteType") != "ETF":
            shares = _number(info.get("floatShares"))
            return SymbolProfile(name, description, int(shares) if shares is not None else None)

        issuer = _text(info.get("fundFamily"))
        benchmark = _text(info.get("benchmark"))
        expense_ratio = None
        holdings: list[Holding] = []
        try:
            fund = ticker.funds_data
            description = _text(fund.description) or description
            issuer = _text(fund.fund_overview.get("family")) or issuer
            operations = fund.fund_operations
            if "Annual Report Expense Ratio" in operations.index and symbol in operations:
                expense_ratio = _number(operations.at["Annual Report Expense Ratio", symbol])
            for holding_symbol, row in fund.top_holdings.iterrows():
                ticker_name = _text(holding_symbol)
                weight = _number(row.get("Holding Percent"))
                if ticker_name is not None and weight is not None:
                    holdings.append(Holding(ticker_name, _text(row.get("Name")) or ticker_name, weight))
        except Exception as exc:
            _LOGGER.debug("Yahoo fund profile request failed: %s", describe(exc))

        if symbol == "QQQ":
            benchmark = benchmark or "Nasdaq-100"
        return SymbolProfile(
            name=name, description=description, is_etf=True, issuer=issuer,
            benchmark=benchmark, management_fee=_number(info.get("managementFee")),
            expense_ratio=expense_ratio,
            holdings=tuple(sorted(holdings, key=lambda holding: holding.weight, reverse=True)[:20]),
        )

    def fetch_news(self, symbol: str) -> tuple[NewsArticle, ...] | None:
        try:
            stories = yf.Ticker(symbol).get_news(count=10)
        except Exception as exc:
            _LOGGER.debug("Yahoo news request failed: %s", describe(exc))
            return None
        if not isinstance(stories, list):
            return None
        articles: list[NewsArticle] = []
        for story in stories:
            content = story.get("content") if isinstance(story, dict) else None
            if not isinstance(content, dict) or (headline := _text(content.get("title"))) is None:
                continue
            provider = content.get("provider")
            publisher = _text(provider.get("displayName")) if isinstance(provider, dict) else None
            url = None
            for key in ("canonicalUrl", "clickThroughUrl"):
                link = content.get(key)
                url = _web_url(link.get("url")) if isinstance(link, dict) else None
                if url is not None:
                    break
            articles.append(NewsArticle(headline, publisher, _published(content.get("pubDate")), url))
        articles.sort(key=lambda item: item.published.timestamp() if item.published else float("-inf"), reverse=True)
        return tuple(articles[:10])

    def search_symbols(self, query: str) -> tuple[SymbolMatch, ...]:
        try:
            quotes = yf.Search(
                query, max_results=8, news_count=0, lists_count=0,
                include_cb=False, recommended=0, timeout=5,
            ).quotes
        except Exception as exc:
            _LOGGER.debug("Yahoo symbol search failed: %s", describe(exc))
            return ()

        matches: dict[str, SymbolMatch] = {}
        for quote in quotes:
            if not isinstance(quote, dict):
                continue
            symbol = quote.get("symbol")
            if not isinstance(symbol, str) or not symbol.strip():
                continue
            name = quote.get("longname") or quote.get("shortname")
            exchange = quote.get("exchDisp") or quote.get("exchange")
            matches.setdefault(symbol, SymbolMatch(
                symbol,
                name if isinstance(name, str) else "",
                exchange if isinstance(exchange, str) else "",
            ))
        return tuple(matches.values())

    def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date] | None:
        normalized = symbol.strip().upper()
        if not normalized:
            return None
        try:
            calendar = yf.Ticker(normalized).get_calendar()
        except Exception as exc:
            _LOGGER.debug("Yahoo earnings request failed: %s", describe(exc))
            return None
        dates = calendar.get("Earnings Date") if isinstance(calendar, dict) else None
        if not isinstance(dates, list):
            return None
        hours = PROVIDER.trading_hours(normalized)
        zone = MARKET_TIMEZONE if hours is None else hours.timezone
        today = datetime.now(zone).date()
        upcoming = [
            value for value in dates
            if isinstance(value, date) and not isinstance(value, datetime)
            and value >= today
        ]
        return (min(upcoming), max(upcoming)) if upcoming else None

    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        try:
            rows = yf.Ticker(symbol).get_earnings_dates(limit=25)
        except Exception as exc:
            _LOGGER.debug("Yahoo historical earnings request failed: %s", describe(exc))
            return ()
        if rows is None or "Reported EPS" not in rows:
            return ()
        hours = PROVIDER.trading_hours(symbol)
        zone = MARKET_TIMEZONE if hours is None else hours.timezone
        today = datetime.now(zone).date()
        reported = rows.loc[rows["Reported EPS"].notna()]
        return tuple(sorted({
            event_day
            for stamp in reported.index
            if isinstance(stamp, pd.Timestamp)
            and stamp.tzinfo is not None
            and (event_day := stamp.tz_convert(zone).date()) < today
        }))

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        try:
            dividends = yf.Ticker(symbol).get_dividends(period="5y")
        except Exception as exc:
            _LOGGER.debug("Yahoo dividends request failed: %s", describe(exc))
            return ()
        hours = PROVIDER.trading_hours(symbol)
        return tuple(sorted({
            (stamp.tz_convert(hours.timezone) if hours is not None and stamp.tzinfo is not None
             else stamp).date()
            for stamp in dividends.index if isinstance(stamp, pd.Timestamp)
        }))

    def earliest_history_start(
        self,
        timeframe: Timeframe,
        end: datetime,
    ) -> datetime | None:
        if timeframe == Timeframe.MIN1:
            return end - timedelta(days=6)
        if timeframe.is_intraday:
            return end - timedelta(days=55)
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN1,
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------


def _text(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _number(value: object) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _web_url(value: object) -> str | None:
    url = _text(value)
    if url is None:
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.username is None:
            return url
    except ValueError:
        pass
    return None


def _published(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
            if moment.tzinfo is not None:
                return moment.astimezone(UTC)
        except (OverflowError, ValueError):
            pass
    return None


def _raise_request_error(error: Exception, display_name: str) -> Never:
    # Translates the library's failure into SimpleChart's neutral errors;
    # anything else is re-raised unchanged.
    if isinstance(error, curl_exceptions.ConnectionError | curl_exceptions.Timeout):
        raise ProviderUnreachableError(display_name) from error
    status = http_status(error)
    if isinstance(error, YFRateLimitError) or status == 429:
        raise ProviderRateLimitedError(display_name) from error
    if status in (401, 403):
        raise ProviderRequestRefusedError(display_name) from error
    raise error


def _unique_symbols(symbols: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for symbol in symbols:
        normalized = symbol.strip().upper()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


def _fetch_batch_daily_snapshots(symbols: list[str]) -> dict[str, MarketSnapshot]:
    # Watchlist change uses dividend-adjusted closes here, so on an ex-date
    # it can differ from the move between the chart's split-only closes.
    try:
        df = yf.download(
            symbols,
            period="5d",
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
            timeout=5,
        )
    except Exception:
        return {}
    if df is None or df.empty:
        return {}
    return _snapshots_from_downloaded_history(symbols, df)


def _snapshots_from_downloaded_history(
    symbols: list[str],
    df: pd.DataFrame,
) -> dict[str, MarketSnapshot]:
    snapshots: dict[str, MarketSnapshot] = {}
    if isinstance(df.columns, pd.MultiIndex):
        available_symbols = set(str(value).upper() for value in df.columns.get_level_values(0))
        for symbol in symbols:
            if symbol not in available_symbols:
                continue
            snapshot = _snapshot_from_daily_history(symbol, df[symbol])
            if snapshot is not None:
                snapshots[symbol] = snapshot
        return snapshots

    if len(symbols) == 1:
        snapshot = _snapshot_from_daily_history(symbols[0], df)
        if snapshot is not None:
            snapshots[symbols[0]] = snapshot
    return snapshots


def _fetch_fast_info_snapshots(symbols: list[str]) -> dict[str, MarketSnapshot]:
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as executor:
        results = list(executor.map(_fetch_fast_info_snapshot, symbols))
    return {
        symbol: snapshot
        for symbol, snapshot in zip(symbols, results)
        if snapshot is not None
    }


def _fetch_fast_info_snapshot(symbol: str) -> MarketSnapshot | None:
    ticker = yf.Ticker(symbol)
    try:
        fast_info = ticker.get_fast_info()
        snapshot = _snapshot_from_fast_info(symbol, fast_info)
    except Exception:
        snapshot = None
    if snapshot is None or snapshot.change_percent is None:
        try:
            # Like the batch snapshot, this fallback uses dividend-adjusted
            # closes for watchlist change, which can differ on an ex-date.
            history_snapshot = _snapshot_from_daily_history(
                symbol,
                ticker.history(period="5d", interval="1d", auto_adjust=True),
            )
        except Exception:
            history_snapshot = None
        if history_snapshot is not None:
            snapshot = history_snapshot
    return snapshot


def _snapshot_from_fast_info(symbol: str, fast_info: Any) -> MarketSnapshot | None:
    last_price = _optional_finite_float(fast_info.get("lastPrice"))
    previous_close = _optional_finite_float(fast_info.get("regularMarketPreviousClose"))
    if previous_close is None:
        previous_close = _optional_finite_float(fast_info.get("previousClose"))
    return _snapshot_from_price_fields(symbol, last_price, previous_close, None)


def _snapshot_from_price_fields(
    symbol: str,
    last_price: float | None,
    previous_close: float | None,
    timestamp: datetime | None,
) -> MarketSnapshot | None:
    if last_price is None and previous_close is None:
        return None
    change: float | None = None
    change_percent: float | None = None
    if last_price is not None and previous_close is not None:
        change = last_price - previous_close
        if previous_close != 0:
            change_percent = change / previous_close * 100
    return MarketSnapshot(
        symbol=symbol.upper(),
        last_price=last_price,
        change=change,
        change_percent=change_percent,
        previous_close=previous_close,
        timestamp=timestamp,
    )


def _snapshot_from_daily_history(symbol: str, df: pd.DataFrame) -> MarketSnapshot | None:
    if df.empty or "Close" not in df.columns:
        return None

    # Yahoo sometimes returns the newest session as a row of NaNs. Computing
    # the change from the prior two sessions would silently report yesterday's
    # move as today's, so omit the snapshot and let the quote-endpoint
    # fallback supply it.
    if _optional_finite_float(df.iloc[-1]["Close"]) is None:
        return None

    close_rows: list[tuple[object, float]] = []
    for timestamp, row in df.iterrows():
        close = _optional_finite_float(row["Close"])
        if close is not None:
            close_rows.append((timestamp, close))
    if len(close_rows) < 2:
        return None

    latest_timestamp, latest_close = close_rows[-1]
    _, previous_close = close_rows[-2]
    return _snapshot_from_price_fields(
        symbol,
        latest_close,
        previous_close,
        _normalize_timestamp(latest_timestamp),
    )


def _snapshot_from_pricing_data(data: dict[str, Any]) -> MarketSnapshot | None:
    raw_symbol = data.get("id")
    if not isinstance(raw_symbol, str) or not raw_symbol:
        return None
    return MarketSnapshot(
        symbol=raw_symbol.upper(),
        last_price=_optional_finite_float(data.get("price")),
        change=_optional_finite_float(data.get("change")),
        change_percent=_optional_finite_float(data.get("change_percent")),
        previous_close=_optional_finite_float(data.get("previous_close")),
        timestamp=_optional_timestamp(data.get("time")),
    )


def _level1_from_info(symbol: str, info: dict[str, Any]) -> Level1Quote | None:
    def number(*keys: str) -> float | None:
        for key in keys:
            value = _optional_finite_float(info.get(key))
            if value is not None:
                return value
        return None

    def whole(*keys: str) -> int | None:
        value = number(*keys)
        return int(value) if value is not None else None

    last_price = number("regularMarketPrice", "currentPrice")
    previous_close = number("regularMarketPreviousClose", "previousClose")
    if last_price is None and previous_close is None:
        return None

    change = number("regularMarketChange")
    change_percent = number("regularMarketChangePercent")
    if change is None and last_price is not None and previous_close is not None:
        change = last_price - previous_close
        if previous_close != 0:
            change_percent = change / previous_close * 100

    name = info.get("longName") or info.get("shortName")
    return Level1Quote(
        symbol=symbol,
        company_name=name if isinstance(name, str) else None,
        last_price=last_price,
        change=change,
        change_percent=change_percent,
        bid=number("bid"),
        bid_size=whole("bidSize"),
        ask=number("ask"),
        ask_size=whole("askSize"),
        open=number("regularMarketOpen", "open"),
        high=number("regularMarketDayHigh", "dayHigh"),
        low=number("regularMarketDayLow", "dayLow"),
        volume=whole("regularMarketVolume", "volume"),
        previous_close=previous_close,
    )


def _optional_finite_float(value: object) -> float | None:
    if not isinstance(value, str | int | float):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _optional_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str | int | float):
        return None
    try:
        timestamp = float(value)
    except ValueError:
        return None
    if not math.isfinite(timestamp):
        return None
    if timestamp > 10_000_000_000:
        timestamp = timestamp / 1000
    return ms_to_datetime(round(timestamp * 1000))


def _rows_to_bars(
    df: pd.DataFrame,
    *,
    drop_flat_zero_volume_placeholders: bool = False,
) -> list[Bar]:
    """
    Convert a yfinance DataFrame into Bars with validation.

    Providers sometimes return a trailing partial row with missing OHLCV
    values for the current in-progress period. We drop invalid rows only
    from the tail of the result. Invalid rows in the middle indicate a
    corrupted fetch and must fail loudly rather than silently distorting
    the series.
    """
    rows_with_validity: list[tuple[datetime, Any, bool]] = []
    for ts, row in df.iterrows():
        if (
            drop_flat_zero_volume_placeholders
            and _is_flat_zero_volume_placeholder(row)
        ):
            continue
        rows_with_validity.append((
            _normalize_timestamp(ts),
            row,
            _row_is_valid(row),
        ))

    last_valid_index = -1
    for index, (_, _, is_valid) in enumerate(rows_with_validity):
        if is_valid:
            last_valid_index = index

    if last_valid_index == -1:
        return []

    first_invalid_in_kept: tuple[int, datetime] | None = next(
        (
            (index, timestamp)
            for index, (timestamp, _, is_valid) in enumerate(
                rows_with_validity[: last_valid_index + 1]
            )
            if not is_valid
        ),
        None,
    )
    if first_invalid_in_kept is not None:
        _, timestamp = first_invalid_in_kept
        raise ValueError(
            "Provider returned an invalid interior bar for "
            f"{timestamp.isoformat()}."
        )

    return [
        _row_to_bar(timestamp, row)
        for timestamp, row, _ in rows_with_validity[: last_valid_index + 1]
    ]


def _normalize_timestamp(ts: object) -> datetime:
    """
    Normalize a yfinance row index value to a UTC-aware datetime.

    yfinance returns timestamps as pandas Timestamps. For intraday data
    they are timezone-aware (America/New_York); for daily/weekly they may
    be timezone-naive dates. Both are normalized to UTC-aware datetimes.
    """
    timestamp = pd.Timestamp(ts)
    if timestamp.tzinfo is None:
        # Daily/weekly bars from yfinance are sometimes timezone-naive.
        # Treat them as midnight UTC.
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return cast(datetime, timestamp.to_pydatetime())


def _row_to_bar(ts: object, row: Any) -> Bar:
    """Convert one validated yfinance DataFrame row to a Bar."""
    return Bar(
        timestamp=_normalize_timestamp(ts),
        open=_coerce_float(row["Open"]),
        high=_coerce_float(row["High"]),
        low=_coerce_float(row["Low"]),
        close=_coerce_float(row["Close"]),
        volume=_coerce_volume(row["Volume"]),
        vwap=None,  # Yahoo Finance does not provide VWAP
    )


def _row_is_valid(row: Any) -> bool:
    required = ("Open", "High", "Low", "Close", "Volume")
    return all(_is_finite_number(row[column]) for column in required)


def _is_flat_zero_volume_placeholder(row: Any) -> bool:
    if not _row_is_valid(row):
        return False
    if _coerce_volume(row["Volume"]) != 0:
        return False
    open_ = _coerce_float(row["Open"])
    high = _coerce_float(row["High"])
    low = _coerce_float(row["Low"])
    close = _coerce_float(row["Close"])
    return bool(open_ == high == low == close)


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _coerce_float(value: Any) -> float:
    return float(value)


def _coerce_volume(value: Any) -> int:
    return int(float(value))
