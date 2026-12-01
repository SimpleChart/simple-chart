"""
data/cache.py

SQLite-backed cache for bar data and extension records.

The Cache class is the only part of the app that reads from or writes to
the database. Everything above this layer (extensions, chart, controller)
works with Bar and OHLCVSeries objects and never touches SQLite directly.

Responsibilities:
  - Initialize the database schema on first launch
  - Store and retrieve OHLCV bars (keyed by symbol + timeframe + timestamp)
  - Store, retrieve, update, and delete plugin-owned extension records

The controller checks the cache before calling a data provider. On a cache
miss (not enough bars), it fetches from the provider and calls put_bars()
to populate the cache for next time.
"""

import json
import math
import sqlite3
from collections.abc import Collection, Mapping
from datetime import date, datetime, time, timedelta
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from data.adjustment import BasisChange, BasisChangeChoice, BasisChangeRecord
from data.aggregator import resample
from data.calendar import MARKET_TIMEZONE, bar_session_key, session_date_anchor
from data.errors import UserFacingError
from data.models import (
    AssetReference,
    Bar,
    BarCorrection,
    BarInspection,
    ChartExtensionStoreRecord,
    SuspiciousBarCandidate,
    Timeframe,
)
from data.timestamps import ms_to_datetime
from data.session import (
    bucket_start,
    daily_bar_date,
    daily_date_start,
    is_regular_session_timestamp,
    session_grid_hours,
)
from data.trading_hours import US_EQUITY, TradingHours
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry


# Path to the DDL file, relative to this module.
_SCHEMA_PATH = Path(__file__).parent / "schema.sql"
# Once OHLCV is present it is kept until the provider's row arrives or the
# history is reset. A row with only retry_after defers the next 5m request.
_TEMPORARY_DAILY_BARS_DDL = """
CREATE TABLE IF NOT EXISTS temporary_daily_bars (
    cache_namespace TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    timestamp       INTEGER NOT NULL,
    retry_after     INTEGER NOT NULL,
    open            REAL,
    high            REAL,
    low             REAL,
    close           REAL,
    volume          INTEGER,

    PRIMARY KEY (cache_namespace, symbol, timestamp)
)
"""
_MIN_TIMESTAMP_MS = -(2**63)
_MAX_TIMESTAMP_MS = 2**63 - 1
_DAY_MS = 86_400_000
_BASIS_CHANGE_CHOICE_SETTING = "basis_change_choice"
_SPLIT_ONLY_MIGRATION_SETTING = "split_only_bar_cache_migrated"
_FOREIGN_SYNTHESIZED_MIGRATION_SETTING = "foreign_stock_synthesized_bars_cleared"
_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING = "early_close_intraday_bars_repaired"
_NATIVE_INTRADAY_TIMEFRAMES = (
    Timeframe.MIN1.value,
    Timeframe.MIN5.value,
    Timeframe.MIN15.value,
    Timeframe.MIN30.value,
)
_SYNTHESIZED_TIMEFRAMES = (Timeframe.MIN39, Timeframe.MIN65)
_SYNTHESIS_BASE_TIMEFRAMES = (Timeframe.MIN5, Timeframe.MIN1)
_INTRADAY_TIMEFRAMES = (
    *_NATIVE_INTRADAY_TIMEFRAMES,
    Timeframe.MIN39.value,
    Timeframe.MIN65.value,
)
_SHOW_LAST_PRICE_LINE_SETTING = "show_last_price_line"
_SHOW_PAST_EARNINGS_SETTING = "show_past_earnings"
_SHOW_DIVIDENDS_SETTING = "show_dividends"
_THEME_SETTING = "theme"


class BarCorrectionError(UserFacingError, ValueError):
    """A bar correction or provider-bar refresh the user must change."""


class IdenticalCorrectionError(BarCorrectionError):
    """A bar correction whose values all match the provider bar."""


class TemporaryDailyBar(Bar):
    # Bar equality includes the concrete type, so identical provider values still redraw.
    __slots__ = ()


class Cache:
    """
    Wraps a SQLite connection and exposes read/write operations for bars
    and extension records.

    Usage:
        cache = Cache("/path/to/simplechart.db", registry=registry)
        connection = registry.build_connection(registry.fallback_connection_id)
        namespace = connection.cache_namespace
        bars = cache.get_bars(namespace, "QQQ", Timeframe.MIN5, start_ts_ms, end_ts_ms)
        cache.put_bars(namespace, "QQQ", Timeframe.MIN5, bars)
        cache.close()

    Or as a context manager:
        with Cache("/path/to/simplechart.db", registry=registry) as cache:
            ...
    """

    def __init__(self, db_path: str, *, registry: ProviderRegistry) -> None:
        self.registry = registry
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        # Return rows as sqlite3.Row so columns are accessible by name.
        self._conn.row_factory = sqlite3.Row
        # WAL mode allows reads and writes to proceed concurrently without
        # blocking each other. Important when the chart is reading bars while
        # a background fetch is writing new ones.
        self._conn.execute("PRAGMA journal_mode=WAL")
        try:
            self._init_schema()
        except Exception:
            self.close()
            raise

    def _init_schema(self) -> None:
        """Run schema.sql to create tables if they don't exist yet."""
        ddl = _SCHEMA_PATH.read_text()
        self._conn.executescript(ddl)
        self._migrate_bars_cache_namespace()
        self._migrate_watchlist_sort_order()
        self._init_provider_connections()
        self._migrate_asset_reference_source()
        self._migrate_split_only_bar_cache()
        self._migrate_foreign_stock_synthesized_bars()
        self._migrate_early_close_intraday_bars()
        # Last, so a failed startup leaves an existing database unchanged.
        self._conn.execute(_TEMPORARY_DAILY_BARS_DDL)

    def _migrate_bars_cache_namespace(self) -> None:
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(bars)")
        }
        if "cache_namespace" in columns:
            return

        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE bars_with_namespace (
                    cache_namespace TEXT NOT NULL,
                    symbol          TEXT NOT NULL,
                    timeframe       TEXT NOT NULL,
                    timestamp       INTEGER NOT NULL,
                    open            REAL NOT NULL,
                    high            REAL NOT NULL,
                    low             REAL NOT NULL,
                    close           REAL NOT NULL,
                    volume          INTEGER NOT NULL,
                    vwap            REAL,
                    PRIMARY KEY (
                        cache_namespace, symbol, timeframe, timestamp
                    )
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO bars_with_namespace (
                    cache_namespace, symbol, timeframe, timestamp,
                    open, high, low, close, volume, vwap
                )
                SELECT ?, symbol, timeframe, timestamp,
                       open, high, low, close, volume, vwap
                FROM bars
                """,
                (self.registry.build_connection(self.registry.fallback_connection_id).cache_namespace,),
            )
            self._conn.execute("DROP TABLE bars")
            self._conn.execute("ALTER TABLE bars_with_namespace RENAME TO bars")

    def _migrate_split_only_bar_cache(self) -> None:
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            marker = self._conn.execute(
                "SELECT 1 FROM application_settings WHERE setting_key = ?",
                (_SPLIT_ONLY_MIGRATION_SETTING,),
            ).fetchone()
            if marker is not None:
                return

            for namespace, timeframes in self.registry.legacy_dividend_adjusted_namespaces.items():
                where = "cache_namespace = ?"
                parameters: tuple[str, ...] = (namespace,)
                if timeframes is not None:
                    placeholders = ", ".join("?" for _ in timeframes)
                    where += f" AND timeframe IN ({placeholders})"
                    parameters += tuple(timeframe.value for timeframe in timeframes)
                for table in ("bars", "bar_fetch_coverage", "basis_changes", "bar_corrections"):
                    self._conn.execute(f"DELETE FROM {table} WHERE {where}", parameters)

            self._conn.execute(
                "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
                (_SPLIT_ONLY_MIGRATION_SETTING,),
            )

    def _migrate_foreign_stock_synthesized_bars(self) -> None:
        timeframes = (Timeframe.MIN39.value, Timeframe.MIN65.value)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            marker = self._conn.execute(
                "SELECT 1 FROM application_settings WHERE setting_key = ?",
                (_FOREIGN_SYNTHESIZED_MIGRATION_SETTING,),
            ).fetchone()
            if marker is not None:
                return

            rows = self._conn.execute(
                """
                SELECT DISTINCT cache_namespace, symbol FROM bars
                WHERE timeframe IN (?, ?)
                UNION
                SELECT DISTINCT cache_namespace, symbol FROM bar_fetch_coverage
                WHERE timeframe IN (?, ?)
                """,
                (*timeframes, *timeframes),
            ).fetchall()
            targets = [
                (row["cache_namespace"], row["symbol"])
                for row in rows
                if (
                    (hours := self.registry.trading_hours_for_namespace(
                        row["cache_namespace"], row["symbol"],
                    ))
                    is not None
                    and hours.stock_session
                    and (hours.timezone != US_EQUITY.timezone or hours.open != US_EQUITY.open)
                )
            ]
            if targets:
                params = [(namespace, symbol, *timeframes) for namespace, symbol in targets]
                for table in ("bars", "bar_fetch_coverage"):
                    self._conn.executemany(
                        f"DELETE FROM {table} WHERE cache_namespace = ? AND symbol = ? AND timeframe IN (?, ?)",
                        params,
                    )

            self._conn.execute(
                "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
                (_FOREIGN_SYNTHESIZED_MIGRATION_SETTING,),
            )

    def _migrate_early_close_intraday_bars(self) -> None:
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            marker = self._conn.execute(
                "SELECT 1 FROM application_settings WHERE setting_key = ?",
                (_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING,),
            ).fetchone()
            if marker is not None:
                return

            spans = self._conn.execute(
                """
                SELECT cache_namespace, symbol,
                       MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts
                FROM bars
                WHERE timeframe IN (?, ?, ?, ?, ?, ?)
                GROUP BY cache_namespace, symbol
                """,
                _INTRADAY_TIMEFRAMES,
            ).fetchall()

            for row in spans:
                namespace = row["cache_namespace"]
                symbol = row["symbol"]
                hours = self.registry.trading_hours_for_namespace(namespace, symbol)
                if hours is None or not hours.regular_session_only:
                    continue
                first_day = ms_to_datetime(row["min_ts"]).astimezone(hours.timezone).date()
                last_day = ms_to_datetime(row["max_ts"]).astimezone(hours.timezone).date()
                day = first_day
                while day <= last_day:
                    early = hours.early_close(day) if day.weekday() in hours.weekdays else None
                    if early is not None:
                        self._repair_early_close_day(namespace, symbol, hours, day, early)
                    day += timedelta(days=1)

            self._conn.execute(
                "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
                (_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING,),
            )

    def _repair_early_close_day(
        self,
        cache_namespace: str,
        symbol: str,
        hours: TradingHours,
        day: date,
        early_close: time,
    ) -> None:
        closed_at = datetime.combine(day, early_close, tzinfo=hours.timezone)
        day_end_ms = _datetime_to_ms(
            datetime.combine(day + timedelta(days=1), time.min, tzinfo=hours.timezone)
        ) - 1
        self._conn.execute(
            """
            DELETE FROM bars
            WHERE cache_namespace = ?
              AND symbol = ?
              AND timeframe IN (?, ?, ?, ?)
              AND timestamp >= ?
              AND timestamp <= ?
            """,
            (cache_namespace, symbol, *_NATIVE_INTRADAY_TIMEFRAMES, _datetime_to_ms(closed_at), day_end_ms),
        )
        for timeframe in _SYNTHESIZED_TIMEFRAMES:
            minutes = timeframe.minutes
            assert minutes is not None
            # Only the bar holding the last minute can mix in later prices.
            start_ms = _datetime_to_ms(bucket_start(closed_at - timedelta(minutes=1), minutes, hours))
            key = (cache_namespace, symbol, timeframe.value)
            if self._conn.execute(
                """
                SELECT 1 FROM bars
                WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                  AND timestamp BETWEEN ? AND ?
                LIMIT 1
                """,
                (*key, start_ms, day_end_ms),
            ).fetchone() is None:
                continue
            base_bars: list[Bar] = []
            for base in _SYNTHESIS_BASE_TIMEFRAMES:
                base_bars = self.get_raw_bars(cache_namespace, symbol, base, start_ms, day_end_ms)
                if base_bars:
                    break
            self._replace_bar_range(
                cache_namespace, symbol, timeframe, start_ms, day_end_ms,
                resample(base_bars, timeframe, hours),
            )
            if base_bars:
                continue
            self._conn.execute(
                """
                DELETE FROM bar_fetch_coverage
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND start_timestamp >= ?
                """,
                (*key, start_ms),
            )
            self._conn.execute(
                """
                UPDATE bar_fetch_coverage
                SET end_timestamp = MIN(end_timestamp, ?)
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                """,
                (start_ms, *key),
            )

    def _migrate_watchlist_sort_order(self) -> None:
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(watchlist)")
        }
        if "sort_order" in columns:
            return

        with self._conn:
            self._conn.execute(
                "ALTER TABLE watchlist ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"
            )
            rows = self._conn.execute(
                "SELECT rowid, symbol FROM watchlist ORDER BY rowid ASC"
            ).fetchall()
            self._conn.executemany(
                "UPDATE watchlist SET sort_order = ? WHERE symbol = ?",
                [
                    (index, row["symbol"])
                    for index, row in enumerate(rows)
                ],
            )

    def _migrate_asset_reference_source(self) -> None:
        columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(asset_reference)")}
        if "source" in columns:
            return

        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(asset_reference)")}
            if "source" not in columns:
                self._conn.execute(
                    "ALTER TABLE asset_reference ADD COLUMN source TEXT NOT NULL DEFAULT ''"
                )
                self._conn.execute(
                    "UPDATE asset_reference SET source = ?", (self.registry.fallback_provider.name,),
                )

    def _init_provider_connections(self) -> None:
        fallback_id = self.registry.fallback_connection_id
        connection_ids = sorted(self.registry.connection_ids, key=lambda key: key != fallback_id)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in self._conn.execute(
                "PRAGMA table_info(provider_connections)"
            )}
            if "options" not in columns:
                self._conn.execute(
                    "ALTER TABLE provider_connections ADD COLUMN options TEXT NOT NULL DEFAULT '{}'"
                )
            for sort_order, connection_id in enumerate(connection_ids):
                default = self.registry.build_connection(connection_id)
                if default.options:
                    self._migrate_legacy_connection(default)
                self._conn.execute(
                    """
                    INSERT INTO provider_connections (
                        connection_id, display_name, provider_name, options, sort_order
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(connection_id) DO NOTHING
                    """,
                    (
                        connection_id,
                        default.display_name,
                        default.provider_name,
                        json.dumps(dict(default.options)),
                        sort_order,
                    ),
                )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO application_settings (setting_key, setting_value)
                VALUES ('active_provider_connection', ?)
                """,
                (fallback_id,),
            )

    def _migrate_legacy_connection(self, default: ProviderConnection) -> None:
        # A connection first seen after its provider returns still has its legacy columns.
        row = self._conn.execute(
            """
            SELECT environment, feed
            FROM provider_connections
            WHERE connection_id = ? AND provider_name = ? AND options = '{}'
            """,
            (default.connection_id, default.provider_name),
        ).fetchone()
        if row is None:
            return
        spec, template = self.registry.connection_template(default.connection_id)
        fixed = dict(template.fixed_options)
        legacy_options = {
            field.key: row[field.key]
            for field in spec.option_fields
            if field.key in row.keys() and field.key not in fixed
            and row[field.key] in dict(field.choices)
        }
        connection = self.registry.build_connection(default.connection_id, legacy_options)
        self._conn.execute(
            "UPDATE provider_connections SET options = ? WHERE connection_id = ?",
            (json.dumps(dict(connection.options)), default.connection_id),
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Bars
    # ------------------------------------------------------------------

    def get_bar_cache_namespaces(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT cache_namespace FROM bars ORDER BY cache_namespace"
        )
        return [row["cache_namespace"] for row in rows]

    def get_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
    ) -> list[Bar]:
        """
        Return cached bars for symbol+timeframe in [start_ts_ms, end_ts_ms].

        Returns an empty list if no bars are cached for this range — the
        controller treats an empty result as a cache miss and fetches from
        the provider.

        Bars are returned oldest-first (ORDER BY timestamp ASC).
        """
        query = """
            SELECT
                bars.timestamp,
                COALESCE(bar_corrections.open, bars.open) AS open,
                COALESCE(bar_corrections.high, bars.high) AS high,
                COALESCE(bar_corrections.low, bars.low) AS low,
                COALESCE(bar_corrections.close, bars.close) AS close,
                COALESCE(bar_corrections.volume, bars.volume) AS volume,
                bars.open AS raw_open,
                bars.high AS raw_high,
                bars.low AS raw_low,
                bars.close AS raw_close,
                bars.volume AS raw_volume,
                bars.vwap,
                bar_corrections.timestamp AS correction_timestamp,
                0 AS temporary
            FROM bars
            LEFT JOIN bar_corrections USING (
                cache_namespace, symbol, timeframe, timestamp
            )
            WHERE bars.cache_namespace = ?
              AND bars.symbol = ?
              AND bars.timeframe = ?
              AND bars.timestamp >= ?
              AND bars.timestamp <= ?
        """
        parameters: tuple[str | int, ...] = (
            cache_namespace, symbol, timeframe.value, start_ts_ms, end_ts_ms,
        )
        if timeframe == Timeframe.DAILY:
            # Provider writes remove temporary rows for the same daily date.
            query += """
                UNION ALL
                SELECT timestamp, open, high, low, close, volume,
                       open, high, low, close, volume, NULL, NULL, 1
                FROM temporary_daily_bars
                WHERE cache_namespace = ? AND symbol = ?
                  AND timestamp BETWEEN ? AND ? AND open IS NOT NULL
            """
            parameters += (cache_namespace, symbol, start_ts_ms, end_ts_ms)
        return [
            _row_to_bar(row, TemporaryDailyBar) if row["temporary"] else _row_to_effective_bar(row)
            for row in self._conn.execute(query + " ORDER BY timestamp ASC", parameters)
        ]

    def get_raw_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
    ) -> list[Bar]:
        cursor = self._conn.execute(
            """
            SELECT timestamp, open, high, low, close, volume, vwap
            FROM bars
            WHERE cache_namespace = ?
              AND symbol = ?
              AND timeframe = ?
              AND timestamp >= ?
              AND timestamp <= ?
            ORDER BY timestamp ASC
            """,
            (cache_namespace, symbol, timeframe.value, start_ts_ms, end_ts_ms),
        )
        return [_row_to_bar(row) for row in cursor]

    def put_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        bars: list[Bar],
        *,
        hours: TradingHours | None = None,
        replace_futures_tail_from: datetime | None = None,
    ) -> None:
        """
        Insert or replace bars in the cache.

        INSERT OR REPLACE handles duplicates gracefully — if the provider
        returns a bar we already have (e.g. during a partial refresh), the
        existing row is updated rather than raising an error.

        All inserts for a single call are wrapped in one transaction for
        performance. Inserting bars one-by-one with auto-commit would be
        significantly slower for large fetches.
        """
        evening_daily = timeframe == Timeframe.DAILY and hours is not None and hours.open_previous_day
        session_dates: dict[date, Bar] = {}
        if evening_daily and hours is not None:
            for bar in bars:
                day = daily_bar_date(bar.timestamp, hours)
                if day.weekday() in hours.weekdays:
                    session_dates[day] = bar
            bars = list(session_dates.values())
        with self._conn:
            if evening_daily:
                # A stale key can hide the finished session's temporary bar.
                ranges = (
                    [(_datetime_to_ms(replace_futures_tail_from), _MAX_TIMESTAMP_MS)]
                    if replace_futures_tail_from is not None
                    else [(start, end - 1) for start, end in (
                        _daily_date_range(day, hours) for day in session_dates
                    )]
                )
                self._conn.executemany(
                    """DELETE FROM bars WHERE cache_namespace = ? AND symbol = ?
                       AND timeframe = 'daily' AND timestamp BETWEEN ? AND ?""",
                    ((cache_namespace, symbol, start, end) for start, end in ranges),
                )
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO bars
                    (cache_namespace, symbol, timeframe, timestamp,
                     open, high, low, close, volume, vwap)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        cache_namespace,
                        symbol,
                        timeframe.value,
                        _datetime_to_ms(bar.timestamp),
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                        bar.volume,
                        bar.vwap,
                    )
                    for bar in bars
                ],
            )
            if timeframe == Timeframe.DAILY and bars:
                self._drop_replaced_temporary_bars(cache_namespace, symbol, hours)

    def _drop_replaced_temporary_bars(
        self, cache_namespace: str, symbol: str, hours: TradingHours | None,
    ) -> None:
        stamps = self._conn.execute(
            "SELECT timestamp FROM temporary_daily_bars WHERE cache_namespace = ? AND symbol = ?",
            (cache_namespace, symbol),
        ).fetchall()
        if stamps:
            self._conn.executemany(
                """
                DELETE FROM temporary_daily_bars AS temporary
                WHERE cache_namespace = ? AND symbol = ? AND timestamp = ? AND EXISTS (
                    SELECT 1 FROM bars
                    WHERE bars.cache_namespace = temporary.cache_namespace
                      AND bars.symbol = temporary.symbol AND bars.timeframe = 'daily'
                      AND bars.timestamp >= ? AND bars.timestamp < ?
                )
                """,
                (
                    (cache_namespace, symbol, stamp, *_daily_date_range(daily_bar_date(ms_to_datetime(stamp), hours), hours))
                    for (stamp,) in stamps
                ),
            )

    def prune_daily_bars(
        self, cache_namespace: str, symbol: str, hours: TradingHours,
    ) -> None:
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            stamps = [
                stamp for (stamp,) in self._conn.execute(
                    """SELECT timestamp FROM bars WHERE cache_namespace = ? AND symbol = ?
                       AND timeframe = 'daily' ORDER BY timestamp DESC""",
                    (cache_namespace, symbol),
                )
            ]
            days = daily_bar_date(np.array(stamps, dtype=np.int64), hours).tolist()
            seen: set[date] = set()
            discard = []
            for stamp, day in zip(stamps, days, strict=True):
                if day.weekday() not in hours.weekdays or day in seen:
                    discard.append((cache_namespace, symbol, stamp))
                seen.add(day)
            self._conn.executemany(
                """DELETE FROM bars WHERE cache_namespace = ? AND symbol = ?
                   AND timeframe = 'daily' AND timestamp = ?""",
                discard,
            )

    def deferred_temporary_daily_dates(
        self, cache_namespace: str, symbol: str, now_ms: int, hours: TradingHours | None = None,
    ) -> set[date]:
        rows = self._conn.execute(
            """SELECT timestamp FROM temporary_daily_bars
               WHERE cache_namespace = ? AND symbol = ? AND retry_after > ?""",
            (cache_namespace, symbol, now_ms),
        )
        return {daily_bar_date(ms_to_datetime(row[0]), hours) for row in rows}

    def store_temporary_daily_bars(
        self,
        cache_namespace: str,
        symbol: str,
        stamps: list[datetime],
        retry_after_ms: int,
        bars: list[Bar],
        cancellation: Event | None,
        hours: TradingHours,
    ) -> None:
        by_stamp = {
            _datetime_to_ms(bar.timestamp): (bar.open, bar.high, bar.low, bar.close, bar.volume)
            for bar in bars
        }
        rows = []
        for stamp in stamps:
            start, end = _daily_date_range(daily_bar_date(stamp, hours), hours)
            stamp_ms = _datetime_to_ms(stamp)
            values = by_stamp.get(stamp_ms, (None,) * 5)
            rows.append((cache_namespace, symbol, stamp_ms, retry_after_ms, *values,
                         cache_namespace, symbol, start, end))
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO temporary_daily_bars
                    (cache_namespace, symbol, timestamp, retry_after, open, high, low, close, volume)
                SELECT ?, ?, ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS (
                    SELECT 1 FROM bars
                    WHERE cache_namespace = ? AND symbol = ? AND timeframe = 'daily'
                      AND timestamp >= ? AND timestamp < ?
                )
                ON CONFLICT(cache_namespace, symbol, timestamp) DO UPDATE SET
                    retry_after = max(temporary_daily_bars.retry_after, excluded.retry_after),
                    open = excluded.open, high = excluded.high, low = excluded.low,
                    close = excluded.close, volume = excluded.volume
                WHERE temporary_daily_bars.open IS NULL
                """,
                rows,
            )
            if cancellation is not None and cancellation.is_set():
                self._conn.rollback()

    def _rewind_temporary_daily_bars(
        self, cache_namespace: str, symbol: str, boundary_ms: int, hours: TradingHours | None,
    ) -> None:
        start = boundary_ms
        if boundary_ms != _MIN_TIMESTAMP_MS:
            day = daily_bar_date(ms_to_datetime(boundary_ms), hours)
            start = _datetime_to_ms(daily_date_start(day, hours))
        self._conn.execute(
            """
            DELETE FROM temporary_daily_bars
            WHERE cache_namespace = ? AND symbol = ? AND timestamp >= ?
            """,
            (cache_namespace, symbol, start),
        )

    def replace_materialized_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
        bars: list[Bar],
        coverage_start_ts_ms: int,
        coverage_end_ts_ms: int,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                DELETE FROM bars
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND timestamp >= ?
                  AND timestamp <= ?
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    start_ts_ms,
                    end_ts_ms,
                ),
            )
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO bars
                    (cache_namespace, symbol, timeframe, timestamp,
                     open, high, low, close, volume, vwap)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        cache_namespace,
                        symbol,
                        timeframe.value,
                        _datetime_to_ms(bar.timestamp),
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                        bar.volume,
                        bar.vwap,
                    )
                    for bar in bars
                ],
            )
            self._conn.execute(
                """
                INSERT INTO bar_fetch_coverage (
                    cache_namespace, symbol, timeframe,
                    start_timestamp, end_timestamp
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_namespace, symbol, timeframe) DO UPDATE SET
                    start_timestamp = excluded.start_timestamp,
                    end_timestamp = excluded.end_timestamp
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    coverage_start_ts_ms,
                    coverage_end_ts_ms,
                ),
            )

    def rewind_symbol_history(
        self,
        cache_namespace: str,
        symbol: str,
        boundaries: Mapping[Timeframe, int],
        synthesized_timeframes: Collection[Timeframe],
        *,
        hours: TradingHours | None = None,
    ) -> None:
        """Delete one symbol's bars at or after each timeframe's boundary.

        ``boundaries`` maps each timeframe to rewind to its boundary in UTC
        ms; timeframes not in it are untouched. Coverage of a native
        timeframe is removed so the next load refetches from scratch.
        Coverage of a synthesized timeframe is cut back to the part before
        its boundary, or removed when nothing before the boundary was
        covered. Corrections and extension records are kept. All changes
        happen in one transaction.
        """
        with self._conn:
            for timeframe, boundary_ms in boundaries.items():
                key = (cache_namespace, symbol, timeframe.value)
                if timeframe == Timeframe.DAILY:
                    self._rewind_temporary_daily_bars(cache_namespace, symbol, boundary_ms, hours)
                self._conn.execute(
                    """
                    DELETE FROM bars
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                      AND timestamp >= ?
                    """,
                    (*key, boundary_ms),
                )
                if timeframe not in synthesized_timeframes:
                    self._conn.execute(
                        """
                        DELETE FROM bar_fetch_coverage
                        WHERE cache_namespace = ?
                          AND symbol = ?
                          AND timeframe = ?
                        """,
                        key,
                    )
                    continue
                self._conn.execute(
                    """
                    DELETE FROM bar_fetch_coverage
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                      AND start_timestamp >= ?
                    """,
                    (*key, boundary_ms),
                )
                self._conn.execute(
                    """
                    UPDATE bar_fetch_coverage
                    SET end_timestamp = MIN(end_timestamp, ?)
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                    """,
                    (boundary_ms, *key),
                )

    def refresh_provider_bar(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        original_timestamp: datetime,
        refreshed_bar: Bar,
        synthesized_timeframes: Collection[Timeframe] = (),
        *,
        hours: TradingHours | None = US_EQUITY,
    ) -> None:
        original_timestamp_ms = _datetime_to_ms(original_timestamp)
        refreshed_timestamp_ms = _datetime_to_ms(refreshed_bar.timestamp)
        _validate_bar(refreshed_bar)
        if bar_session_key(original_timestamp, timeframe, hours) != bar_session_key(
            refreshed_bar.timestamp,
            timeframe,
            hours,
        ):
            raise BarCorrectionError(
                "The refreshed provider bar does not match the same bar session."
            )

        with self._conn:
            # Lock before reading so a background fetch cannot replace the
            # selected row between correction normalization and the writes.
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                """
                SELECT
                    bars.timestamp,
                    bar_corrections.timestamp AS correction_timestamp,
                    bar_corrections.open AS corrected_open,
                    bar_corrections.high AS corrected_high,
                    bar_corrections.low AS corrected_low,
                    bar_corrections.close AS corrected_close,
                    bar_corrections.volume AS corrected_volume
                FROM bars
                LEFT JOIN bar_corrections USING (
                    cache_namespace, symbol, timeframe, timestamp
                )
                WHERE bars.cache_namespace = ?
                  AND bars.symbol = ?
                  AND bars.timeframe = ?
                  AND bars.timestamp = ?
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    original_timestamp_ms,
                ),
            ).fetchone()
            if row is None:
                raise BarCorrectionError("The provider bar to refresh does not exist.")

            if refreshed_timestamp_ms != original_timestamp_ms:
                collision = self._conn.execute(
                    """
                    SELECT 1
                    FROM bars
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                      AND timestamp = ?
                    """,
                    (
                        cache_namespace,
                        symbol,
                        timeframe.value,
                        refreshed_timestamp_ms,
                    ),
                ).fetchone()
                if collision is not None:
                    raise BarCorrectionError(
                        "The refreshed provider timestamp already has a cached bar."
                    )

            correction_values: tuple[
                float | None,
                float | None,
                float | None,
                float | None,
                int | None,
            ] | None = None
            if row["correction_timestamp"] is not None:
                correction_values = (
                    None
                    if row["corrected_open"] == refreshed_bar.open
                    else row["corrected_open"],
                    None
                    if row["corrected_high"] == refreshed_bar.high
                    else row["corrected_high"],
                    None
                    if row["corrected_low"] == refreshed_bar.low
                    else row["corrected_low"],
                    None
                    if row["corrected_close"] == refreshed_bar.close
                    else row["corrected_close"],
                    None
                    if row["corrected_volume"] == refreshed_bar.volume
                    else row["corrected_volume"],
                )

            key = (
                cache_namespace,
                symbol,
                timeframe.value,
                original_timestamp_ms,
            )
            self._conn.execute(
                """
                DELETE FROM bar_corrections
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND timestamp = ?
                """,
                key,
            )
            self._conn.execute(
                """
                DELETE FROM bars
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND timestamp = ?
                """,
                key,
            )
            self._conn.execute(
                """
                INSERT INTO bars (
                    cache_namespace, symbol, timeframe, timestamp,
                    open, high, low, close, volume, vwap
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    refreshed_timestamp_ms,
                    refreshed_bar.open,
                    refreshed_bar.high,
                    refreshed_bar.low,
                    refreshed_bar.close,
                    refreshed_bar.volume,
                    refreshed_bar.vwap,
                ),
            )
            if correction_values is not None and any(
                value is not None for value in correction_values
            ):
                self._conn.execute(
                    """
                    INSERT INTO bar_corrections (
                        cache_namespace, symbol, timeframe, timestamp,
                        open, high, low, close, volume
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cache_namespace,
                        symbol,
                        timeframe.value,
                        refreshed_timestamp_ms,
                        *correction_values,
                    ),
                )
            for synthesized in synthesized_timeframes:
                self._resynthesize_session(
                    cache_namespace,
                    symbol,
                    timeframe,
                    synthesized,
                    refreshed_bar.timestamp,
                    hours,
                )

    def _resynthesize_session(
        self,
        cache_namespace: str,
        symbol: str,
        base_timeframe: Timeframe,
        timeframe: Timeframe,
        timestamp: datetime,
        hours: TradingHours | None,
    ) -> None:
        """
        Rebuild a synthesized timeframe's bars for the exchange day holding
        timestamp from the base timeframe's raw bars, as chart loads build
        them. A day with no synthesized bars is left alone. Runs inside the
        caller's transaction.
        """
        grid = session_grid_hours(hours)
        day = timestamp.astimezone(grid.timezone).date()
        start_ms = _datetime_to_ms(
            datetime.combine(day, time.min, tzinfo=grid.timezone)
        )
        end_ms = _datetime_to_ms(
            datetime.combine(day + timedelta(days=1), time.min, tzinfo=grid.timezone)
        ) - 1
        key = (cache_namespace, symbol, timeframe.value)
        materialized = self._conn.execute(
            """
            SELECT 1 FROM bars
            WHERE cache_namespace = ?
              AND symbol = ?
              AND timeframe = ?
              AND timestamp >= ?
              AND timestamp <= ?
            LIMIT 1
            """,
            (*key, start_ms, end_ms),
        ).fetchone()
        if materialized is None:
            return
        base_bars = self.get_raw_bars(
            cache_namespace,
            symbol,
            base_timeframe,
            start_ms,
            end_ms,
        )
        if hours is not None and hours.regular_session_only:
            base_bars = [
                bar for bar in base_bars if is_regular_session_timestamp(bar.timestamp, hours)
            ]
        self._replace_bar_range(
            cache_namespace,
            symbol,
            timeframe,
            start_ms,
            end_ms,
            resample(base_bars, timeframe, hours),
        )

    def _replace_bar_range(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ms: int,
        end_ms: int,
        bars: list[Bar],
    ) -> None:
        key = (cache_namespace, symbol, timeframe.value)
        self._conn.execute(
            """
            DELETE FROM bars
            WHERE cache_namespace = ?
              AND symbol = ?
              AND timeframe = ?
              AND timestamp >= ?
              AND timestamp <= ?
            """,
            (*key, start_ms, end_ms),
        )
        if bars:
            self._conn.executemany(
                """
                INSERT INTO bars
                    (cache_namespace, symbol, timeframe, timestamp,
                     open, high, low, close, volume, vwap)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        *key,
                        _datetime_to_ms(bar.timestamp),
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                        bar.volume,
                        bar.vwap,
                    )
                    for bar in bars
                ],
            )

    def get_bar_inspection(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        timestamp: datetime,
    ) -> BarInspection | None:
        timestamp_ms = _datetime_to_ms(timestamp)
        row = self._conn.execute(
            """
            SELECT
                bars.timestamp,
                bars.open AS raw_open,
                bars.high AS raw_high,
                bars.low AS raw_low,
                bars.close AS raw_close,
                bars.volume AS raw_volume,
                bars.vwap,
                bar_corrections.open AS corrected_open,
                bar_corrections.high AS corrected_high,
                bar_corrections.low AS corrected_low,
                bar_corrections.close AS corrected_close,
                bar_corrections.volume AS corrected_volume,
                bar_corrections.timestamp AS correction_timestamp
            FROM bars
            LEFT JOIN bar_corrections USING (
                cache_namespace, symbol, timeframe, timestamp
            )
            WHERE bars.cache_namespace = ?
              AND bars.symbol = ?
              AND bars.timeframe = ?
              AND bars.timestamp = ?
            """,
            (cache_namespace, symbol, timeframe.value, timestamp_ms),
        ).fetchone()
        if row is None:
            return None
        return _row_to_bar_inspection(
            row,
            cache_namespace,
            symbol,
            timeframe,
        )

    def get_bar_inspections_for_date(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        session_date: date,
        hours: TradingHours | None = None,
    ) -> list[BarInspection]:
        start_date = session_date_anchor(session_date, timeframe)
        period_days = 7 if timeframe == Timeframe.WEEKLY else 1
        end_date = start_date + timedelta(days=period_days)
        if timeframe.is_intraday:
            start = datetime.combine(start_date, time.min, MARKET_TIMEZONE)
            end = datetime.combine(end_date, time.min, MARKET_TIMEZONE)
        else:
            start = daily_date_start(start_date, hours)
            end = daily_date_start(end_date, hours)
        rows = self._conn.execute(
            """
            SELECT
                bars.timestamp,
                bars.open AS raw_open,
                bars.high AS raw_high,
                bars.low AS raw_low,
                bars.close AS raw_close,
                bars.volume AS raw_volume,
                bars.vwap,
                bar_corrections.open AS corrected_open,
                bar_corrections.high AS corrected_high,
                bar_corrections.low AS corrected_low,
                bar_corrections.close AS corrected_close,
                bar_corrections.volume AS corrected_volume,
                bar_corrections.timestamp AS correction_timestamp
            FROM bars
            LEFT JOIN bar_corrections USING (
                cache_namespace, symbol, timeframe, timestamp
            )
            WHERE bars.cache_namespace = ?
              AND bars.symbol = ?
              AND bars.timeframe = ?
              AND bars.timestamp >= ?
              AND bars.timestamp < ?
            ORDER BY bars.timestamp ASC
            """,
            (
                cache_namespace,
                symbol,
                timeframe.value,
                _datetime_to_ms(start),
                _datetime_to_ms(end),
            ),
        )
        return [
            _row_to_bar_inspection(
                row,
                cache_namespace,
                symbol,
                timeframe,
            )
            for row in rows
        ]

    def find_suspicious_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        minimum_deviation_percent: float,
    ) -> list[SuspiciousBarCandidate]:
        if not math.isfinite(minimum_deviation_percent):
            raise ValueError("Minimum deviation must be finite.")
        if minimum_deviation_percent < 0:
            raise ValueError("Minimum deviation cannot be negative.")
        rows = self._conn.execute(
            """
            SELECT
                bars.timestamp,
                bars.open AS raw_open,
                bars.high AS raw_high,
                bars.low AS raw_low,
                bars.close AS raw_close,
                bars.volume AS raw_volume,
                bars.vwap,
                bar_corrections.open AS corrected_open,
                bar_corrections.high AS corrected_high,
                bar_corrections.low AS corrected_low,
                bar_corrections.close AS corrected_close,
                bar_corrections.volume AS corrected_volume,
                bar_corrections.timestamp AS correction_timestamp
            FROM bars
            LEFT JOIN bar_corrections USING (
                cache_namespace, symbol, timeframe, timestamp
            )
            WHERE bars.cache_namespace = ?
              AND bars.symbol = ?
              AND bars.timeframe = ?
            ORDER BY bars.timestamp ASC
            """,
            (cache_namespace, symbol, timeframe.value),
        )
        candidates: list[SuspiciousBarCandidate] = []
        for row in rows:
            deviation_percent = _bar_deviation_values(
                row["raw_high"],
                row["raw_low"],
                row["raw_close"],
            )
            if deviation_percent < minimum_deviation_percent:
                continue
            inspection = _row_to_bar_inspection(
                row,
                cache_namespace,
                symbol,
                timeframe,
            )
            candidates.append(
                SuspiciousBarCandidate(inspection, deviation_percent)
            )
        return sorted(
            candidates,
            key=lambda candidate: candidate.deviation_percent,
            reverse=True,
        )

    def count_bar_correction_conflicts(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
    ) -> int:
        rows = self._conn.execute(
            """
            SELECT
                bars.timestamp,
                bars.open AS raw_open,
                bars.high AS raw_high,
                bars.low AS raw_low,
                bars.close AS raw_close,
                bars.volume AS raw_volume,
                bars.vwap,
                bar_corrections.open AS corrected_open,
                bar_corrections.high AS corrected_high,
                bar_corrections.low AS corrected_low,
                bar_corrections.close AS corrected_close,
                bar_corrections.volume AS corrected_volume,
                bar_corrections.timestamp AS correction_timestamp
            FROM bars
            JOIN bar_corrections USING (
                cache_namespace, symbol, timeframe, timestamp
            )
            WHERE bars.cache_namespace = ?
              AND bars.symbol = ?
              AND bars.timeframe = ?
              AND bars.timestamp >= ?
              AND bars.timestamp <= ?
            """,
            (
                cache_namespace,
                symbol,
                timeframe.value,
                start_ts_ms,
                end_ts_ms,
            ),
        )
        return sum(
            _row_to_bar_inspection(
                row,
                cache_namespace,
                symbol,
                timeframe,
            ).correction_error
            is not None
            for row in rows
        )

    def put_bar_correction(self, correction: BarCorrection) -> None:
        """Replace the complete override set for one provider bar.

        ``None`` means that field should use the provider value. Values equal
        to the provider bar are normalized back to ``None`` before storage, so
        only actual differences persist. Callers editing an existing
        correction must therefore submit every override they intend to keep.
        """
        timestamp_ms = _datetime_to_ms(correction.timestamp)
        inspection = self.get_bar_inspection(
            correction.cache_namespace,
            correction.symbol,
            correction.timeframe,
            correction.timestamp,
        )
        if inspection is None:
            raise BarCorrectionError("The provider bar to correct does not exist.")
        if all(
            value is None
            for value in (
                correction.open,
                correction.high,
                correction.low,
                correction.close,
                correction.volume,
            )
        ):
            raise BarCorrectionError("A bar correction must override at least one field.")
        effective = _apply_bar_correction(inspection.raw_bar, correction)
        _validate_bar(effective)
        raw = inspection.raw_bar
        normalized = BarCorrection(
            cache_namespace=correction.cache_namespace,
            symbol=correction.symbol,
            timeframe=correction.timeframe,
            timestamp=correction.timestamp,
            open=None if effective.open == raw.open else effective.open,
            high=None if effective.high == raw.high else effective.high,
            low=None if effective.low == raw.low else effective.low,
            close=None if effective.close == raw.close else effective.close,
            volume=None if effective.volume == raw.volume else effective.volume,
        )
        if all(
            value is None
            for value in (
                normalized.open,
                normalized.high,
                normalized.low,
                normalized.close,
                normalized.volume,
            )
        ):
            raise IdenticalCorrectionError("A bar correction must differ from the provider bar.")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO bar_corrections (
                    cache_namespace, symbol, timeframe, timestamp,
                    open, high, low, close, volume
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_namespace, symbol, timeframe, timestamp)
                DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                (
                    correction.cache_namespace,
                    correction.symbol,
                    correction.timeframe.value,
                    timestamp_ms,
                    normalized.open,
                    normalized.high,
                    normalized.low,
                    normalized.close,
                    normalized.volume,
                ),
            )

    def delete_bar_correction(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        timestamp: datetime,
    ) -> None:
        timestamp_ms = _datetime_to_ms(timestamp)
        with self._conn:
            self._conn.execute(
                """
                DELETE FROM bar_corrections
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND timestamp = ?
                """,
                (cache_namespace, symbol, timeframe.value, timestamp_ms),
            )

    def bar_timestamps(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
    ) -> list[int]:
        return [
            int(stamp)
            for (stamp,) in self._conn.execute(
                """
                SELECT timestamp FROM bars
                WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                """,
                (cache_namespace, symbol, timeframe.value),
            )
        ]

    def newest_cached_timestamp(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
    ) -> int | None:
        """
        Return the timestamp (UTC ms) of the most recent cached bar for
        symbol+timeframe, or None if no bars are cached.

        The controller uses this to determine the start point for an
        incremental fetch — rather than re-fetching the full history, it
        only requests bars newer than what's already cached.
        """
        row = self._conn.execute(
            """
            SELECT MAX(timestamp) FROM bars
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
            """,
            (cache_namespace, symbol, timeframe.value),
        ).fetchone()
        return row[0] if row and row[0] is not None else None

    def oldest_cached_timestamp(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int = -(2**63),
    ) -> int | None:
        """The oldest cached bar's timestamp at or after start_ts_ms."""
        row = self._conn.execute(
            """
            SELECT MIN(timestamp) FROM bars
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
              AND timestamp >= ?
            """,
            (cache_namespace, symbol, timeframe.value, start_ts_ms),
        ).fetchone()
        return row[0] if row and row[0] is not None else None

    def get_bar_fetch_coverage(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
    ) -> tuple[int, int] | None:
        row = self._conn.execute(
            """
            SELECT start_timestamp, end_timestamp
            FROM bar_fetch_coverage
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
            """,
            (cache_namespace, symbol, timeframe.value),
        ).fetchone()
        if row is None:
            return None
        return (row["start_timestamp"], row["end_timestamp"])

    def extend_bar_fetch_coverage(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO bar_fetch_coverage (
                    cache_namespace, symbol, timeframe,
                    start_timestamp, end_timestamp
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_namespace, symbol, timeframe) DO UPDATE SET
                    start_timestamp = MIN(
                        start_timestamp, excluded.start_timestamp
                    ),
                    end_timestamp = MAX(end_timestamp, excluded.end_timestamp)
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    start_ts_ms,
                    end_ts_ms,
                ),
            )

    def replace_bar_fetch_coverage(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO bar_fetch_coverage (
                    cache_namespace, symbol, timeframe,
                    start_timestamp, end_timestamp
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_namespace, symbol, timeframe) DO UPDATE SET
                    start_timestamp = excluded.start_timestamp,
                    end_timestamp = excluded.end_timestamp
                """,
                (
                    cache_namespace,
                    symbol,
                    timeframe.value,
                    start_ts_ms,
                    end_ts_ms,
                ),
            )

    def begin_basis_change(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        dependent_timeframes: Collection[Timeframe],
        change: BasisChange,
        boundary_ms: int,
        shown_from_ms: int,
        *,
        hours: TradingHours | None = None,
    ) -> None:
        """Prepare a native timeframe for re-download on a new basis.

        In one transaction, for the timeframe and the timeframes built from
        it: corrections at or after boundary_ms move to the new basis (up to
        the first bar the change says is already on it), and bars at or
        after boundary_ms and all coverage are deleted, so the next fetch
        starts cold. Pending basis changes of the timeframe move to the new
        basis too. When cached bars of the timeframe at or after
        shown_from_ms remain before the boundary, a basis_changes row
        records them as old-basis history from the old coverage start.
        """
        timeframes = (timeframe, *dependent_timeframes)
        corrections_end_ms = (
            change.new_basis_from_ms
            if change.new_basis_from_ms is not None
            else _MAX_TIMESTAMP_MS
        )
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            coverage = self.get_bar_fetch_coverage(cache_namespace, symbol, timeframe)
            for scaled in timeframes:
                key = (cache_namespace, symbol, scaled.value)
                if scaled == Timeframe.DAILY:
                    self._rewind_temporary_daily_bars(cache_namespace, symbol, boundary_ms, hours)
                self._scale_corrections(
                    key,
                    boundary_ms,
                    corrections_end_ms,
                    change.ratio,
                    change.volume_factor,
                )
                self._conn.execute(
                    """
                    DELETE FROM bars
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                      AND timestamp >= ?
                    """,
                    (*key, boundary_ms),
                )
                self._conn.execute(
                    """
                    DELETE FROM bar_fetch_coverage
                    WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                    """,
                    key,
                )
            key = (cache_namespace, symbol, timeframe.value)
            self._conn.execute(
                """
                UPDATE basis_changes
                SET ratio = ratio * ?, volume_factor = volume_factor * ?
                WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                """,
                (change.ratio, change.volume_factor, *key),
            )
            if coverage is None or coverage[0] >= boundary_ms:
                return
            shown_old_bar = self._conn.execute(
                """
                SELECT 1 FROM bars
                WHERE cache_namespace = ?
                  AND symbol = ?
                  AND timeframe = ?
                  AND timestamp >= ?
                  AND timestamp < ?
                LIMIT 1
                """,
                (*key, max(coverage[0], shown_from_ms), boundary_ms),
            ).fetchone()
            if shown_old_bar is None:
                return
            self._conn.execute(
                """
                INSERT OR REPLACE INTO basis_changes (
                    cache_namespace, symbol, timeframe, boundary_timestamp,
                    old_coverage_start, ratio, volume_factor
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    *key,
                    boundary_ms,
                    coverage[0],
                    change.ratio,
                    change.volume_factor,
                ),
            )

    def _scale_corrections(
        self,
        key: tuple[str, str, str],
        start_ms: int,
        end_ms: int,
        ratio: float,
        volume_factor: float,
    ) -> None:
        """Move corrections in [start_ms, end_ms) to a new basis."""
        self._conn.execute(
            """
            UPDATE bar_corrections
            SET open = open * :ratio,
                high = high * :ratio,
                low = low * :ratio,
                close = close * :ratio,
                volume = CAST(ROUND(volume * :volume_factor) AS INTEGER)
            WHERE cache_namespace = :namespace
              AND symbol = :symbol
              AND timeframe = :timeframe
              AND timestamp >= :start
              AND timestamp < :end
            """,
            {
                "ratio": ratio,
                "volume_factor": volume_factor,
                "namespace": key[0],
                "symbol": key[1],
                "timeframe": key[2],
                "start": start_ms,
                "end": end_ms,
            },
        )

    def rescale_basis_changes(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        dependent_timeframes: Collection[Timeframe],
    ) -> None:
        """Move a timeframe's recorded old-basis history to the new basis.

        Records are applied newest first while each one ends where the
        timeframe's coverage starts: its bars and corrections, and those of
        the dependent timeframes, are rescaled and the coverage start moves
        back to the record's old coverage start. A record that no longer
        meets the coverage (something reset it since) is dropped with the
        bars it describes left as they are. All records of the timeframe
        are removed. One transaction.
        """
        key = (cache_namespace, symbol, timeframe.value)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            coverage = self.get_bar_fetch_coverage(cache_namespace, symbol, timeframe)
            if coverage is not None:
                coverage_start_ms = coverage[0]
                records = self._conn.execute(
                    """
                    SELECT old_coverage_start, boundary_timestamp, ratio,
                           volume_factor
                    FROM basis_changes
                    WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                    ORDER BY boundary_timestamp DESC
                    """,
                    key,
                ).fetchall()
                for record in records:
                    if record["boundary_timestamp"] != coverage_start_ms:
                        break
                    for scaled in (timeframe, *dependent_timeframes):
                        scaled_key = (cache_namespace, symbol, scaled.value)
                        self._scale_bars(
                            scaled_key,
                            record["old_coverage_start"],
                            record["boundary_timestamp"],
                            record["ratio"],
                            record["volume_factor"],
                        )
                        self._scale_corrections(
                            scaled_key,
                            record["old_coverage_start"],
                            record["boundary_timestamp"],
                            record["ratio"],
                            record["volume_factor"],
                        )
                    coverage_start_ms = record["old_coverage_start"]
                self._conn.execute(
                    """
                    UPDATE bar_fetch_coverage
                    SET start_timestamp = ?
                    WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                    """,
                    (coverage_start_ms, *key),
                )
            self._delete_basis_changes(key)

    def discard_basis_changes(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        dependent_timeframes: Collection[Timeframe],
    ) -> None:
        """Delete a timeframe's recorded old-basis history.

        Bars before the newest record boundary, and their corrections, are
        deleted for the timeframe and its dependent timeframes; the provider
        no longer returns them, so the corrections could never apply again.
        One transaction.
        """
        key = (cache_namespace, symbol, timeframe.value)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                """
                SELECT MAX(boundary_timestamp)
                FROM basis_changes
                WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
                """,
                key,
            ).fetchone()
            if row[0] is not None:
                for discarded in (timeframe, *dependent_timeframes):
                    for table in ("bars", "bar_corrections"):
                        self._conn.execute(
                            f"""
                            DELETE FROM {table}
                            WHERE cache_namespace = ?
                              AND symbol = ?
                              AND timeframe = ?
                              AND timestamp < ?
                            """,
                            (cache_namespace, symbol, discarded.value, row[0]),
                        )
            self._delete_basis_changes(key)

    def _delete_basis_changes(self, key: tuple[str, str, str]) -> None:
        self._conn.execute(
            """
            DELETE FROM basis_changes
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
            """,
            key,
        )

    def _scale_bars(
        self,
        key: tuple[str, str, str],
        start_ms: int,
        end_ms: int,
        ratio: float,
        volume_factor: float,
    ) -> None:
        """Move bars in [start_ms, end_ms) to a new basis."""
        self._conn.execute(
            """
            UPDATE bars
            SET open = open * :ratio,
                high = high * :ratio,
                low = low * :ratio,
                close = close * :ratio,
                vwap = vwap * :ratio,
                volume = CAST(ROUND(volume * :volume_factor) AS INTEGER)
            WHERE cache_namespace = :namespace
              AND symbol = :symbol
              AND timeframe = :timeframe
              AND timestamp >= :start
              AND timestamp < :end
            """,
            {
                "ratio": ratio,
                "volume_factor": volume_factor,
                "namespace": key[0],
                "symbol": key[1],
                "timeframe": key[2],
                "start": start_ms,
                "end": end_ms,
            },
        )

    def get_basis_change_choice(self) -> BasisChangeChoice | None:
        """The remembered answer to the basis-change question; None asks."""
        row = self._conn.execute(
            """
            SELECT setting_value
            FROM application_settings
            WHERE setting_key = ?
            """,
            (_BASIS_CHANGE_CHOICE_SETTING,),
        ).fetchone()
        return None if row is None else BasisChangeChoice(row[0])

    def set_basis_change_choice(self, choice: BasisChangeChoice | None) -> None:
        with self._conn:
            if choice is None:
                self._conn.execute(
                    "DELETE FROM application_settings WHERE setting_key = ?",
                    (_BASIS_CHANGE_CHOICE_SETTING,),
                )
                return
            self._conn.execute(
                """
                INSERT INTO application_settings (setting_key, setting_value)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value
                """,
                (_BASIS_CHANGE_CHOICE_SETTING, choice.value),
            )

    def get_show_last_price_line(self) -> bool:
        """Whether the chart shows its last-price line; on unless turned off."""
        row = self._conn.execute(
            "SELECT setting_value FROM application_settings WHERE setting_key = ?",
            (_SHOW_LAST_PRICE_LINE_SETTING,),
        ).fetchone()
        return row is None or row[0] == "1"

    def set_show_last_price_line(self, show: bool) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO application_settings (setting_key, setting_value)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value
                """,
                (_SHOW_LAST_PRICE_LINE_SETTING, "1" if show else "0"),
            )

    def get_chart_event_visibility(self) -> tuple[bool, bool]:
        enabled = {
            row[0]
            for row in self._conn.execute(
                """
                SELECT setting_key FROM application_settings
                WHERE setting_key IN (?, ?)
                  AND setting_value = '1'
                """,
                (_SHOW_PAST_EARNINGS_SETTING, _SHOW_DIVIDENDS_SETTING),
            )
        }
        return _SHOW_PAST_EARNINGS_SETTING in enabled, _SHOW_DIVIDENDS_SETTING in enabled

    def set_chart_event_visibility(self, earnings: bool, dividends: bool) -> None:
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO application_settings (setting_key, setting_value)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value
                """,
                (
                    (_SHOW_PAST_EARNINGS_SETTING, "1" if earnings else "0"),
                    (_SHOW_DIVIDENDS_SETTING, "1" if dividends else "0"),
                ),
            )

    def get_theme(self) -> str:
        """The saved theme name; Light until one is chosen."""
        row = self._conn.execute(
            "SELECT setting_value FROM application_settings WHERE setting_key = ?",
            (_THEME_SETTING,),
        ).fetchone()
        return "Light" if row is None else str(row[0])

    def set_theme(self, name: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO application_settings (setting_key, setting_value)
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value
                """,
                (_THEME_SETTING, name),
            )

    def get_basis_changes(
        self,
        cache_namespace: str,
        symbol: str,
    ) -> list[BasisChangeRecord]:
        rows = self._conn.execute(
            """
            SELECT timeframe, old_coverage_start, boundary_timestamp,
                   ratio, volume_factor
            FROM basis_changes
            WHERE cache_namespace = ? AND symbol = ?
            ORDER BY timeframe, boundary_timestamp
            """,
            (cache_namespace, symbol),
        )
        return [
            BasisChangeRecord(
                cache_namespace,
                symbol,
                Timeframe(row["timeframe"]),
                row["old_coverage_start"],
                row["boundary_timestamp"],
                row["ratio"],
                row["volume_factor"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------

    def get_watchlist(self) -> list[str]:
        """Return watchlist symbols in user-defined order."""
        cursor = self._conn.execute(
            "SELECT symbol FROM watchlist ORDER BY sort_order ASC, symbol ASC"
        )
        return [row[0] for row in cursor]

    def add_to_watchlist(self, symbol: str) -> None:
        """Add a symbol to the watchlist. No-op if already present."""
        row = self._conn.execute(
            "SELECT MAX(sort_order) FROM watchlist"
        ).fetchone()
        next_order = 0 if row[0] is None else int(row[0]) + 1
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO watchlist (symbol, sort_order) VALUES (?, ?)",
                (symbol, next_order),
            )

    def remove_from_watchlist(self, symbol: str) -> None:
        """Remove a symbol from the watchlist."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM watchlist WHERE symbol = ?",
                (symbol,),
            )

    def reorder_watchlist(self, symbols: list[str]) -> None:
        """Persist the user-defined order for the current watchlist symbols."""
        with self._conn:
            self._conn.executemany(
                "UPDATE watchlist SET sort_order = ? WHERE symbol = ?",
                [
                    (index, symbol)
                    for index, symbol in enumerate(symbols)
                ],
            )

    # ------------------------------------------------------------------
    # Asset reference
    # ------------------------------------------------------------------

    def get_asset_reference(self, symbol: str, *, source: str | None = None) -> AssetReference | None:
        if source is None:
            source = self.registry.fallback_provider.name
        row = self._conn.execute(
            """
            SELECT symbol, company_name, refreshed_at, source
            FROM asset_reference
            WHERE symbol = ? AND source = ?
            """,
            (symbol.strip().upper(), source),
        ).fetchone()
        if row is None:
            return None
        return AssetReference(
            symbol=row["symbol"],
            company_name=row["company_name"],
            refreshed_at=_ms_to_datetime(row["refreshed_at"]),
            source=row["source"],
        )

    def put_asset_reference(
        self,
        symbol: str,
        company_name: str,
        refreshed_at: datetime,
        *,
        source: str | None = None,
    ) -> None:
        if source is None:
            source = self.registry.fallback_provider.name
        normalized = symbol.strip().upper()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO asset_reference (symbol, company_name, refreshed_at, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    company_name = excluded.company_name,
                    refreshed_at = excluded.refreshed_at,
                    source = excluded.source
                """,
                (normalized, company_name, _datetime_to_ms(refreshed_at), source),
            )

    # ------------------------------------------------------------------
    # Provider connections
    # ------------------------------------------------------------------

    def get_provider_connections(self) -> list[ProviderConnection]:
        owners = {
            connection_id: self.registry.connection_template(connection_id)[0].name
            for connection_id in self.registry.connection_ids
        }
        cursor = self._conn.execute(
            """
            SELECT connection_id, provider_name, options
            FROM provider_connections
            ORDER BY sort_order ASC, display_name ASC
            """
        )
        return [
            self._row_to_provider_connection(row)
            for row in cursor
            if owners.get(row["connection_id"]) == row["provider_name"]
        ]

    def get_provider_connection(
        self,
        connection_id: str,
    ) -> ProviderConnection | None:
        if connection_id not in self.registry.connection_ids:
            return None
        spec, _ = self.registry.connection_template(connection_id)
        row = self._conn.execute(
            """
            SELECT connection_id, options
            FROM provider_connections
            WHERE connection_id = ? AND provider_name = ?
            """,
            (connection_id, spec.name),
        ).fetchone()
        return None if row is None else self._row_to_provider_connection(row)

    def _row_to_provider_connection(self, row: sqlite3.Row) -> ProviderConnection:
        connection_id = row["connection_id"]
        spec, template = self.registry.connection_template(connection_id)
        try:
            stored = json.loads(row["options"])
        except json.JSONDecodeError:
            stored = None
        options = {}
        if isinstance(stored, dict):
            fixed = dict(template.fixed_options)
            options = {
                field.key: value
                for field in spec.option_fields
                if field.key not in fixed
                and isinstance(value := stored.get(field.key), str)
                and value in dict(field.choices)
            }
        return self.registry.build_connection(connection_id, options)

    def set_provider_connection_options(
        self,
        connection_id: str,
        options: Mapping[str, str],
    ) -> None:
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            connection = self.get_provider_connection(connection_id)
            if connection is None:
                raise ValueError("Unknown provider connection.")
            values = dict(connection.options)
            values.update(options)
            updated = self.registry.build_connection(connection_id, values)
            self._conn.execute(
                "UPDATE provider_connections SET options = ? WHERE connection_id = ?",
                (json.dumps(dict(updated.options)), connection_id),
            )

    def get_active_provider_connection_id(self) -> str:
        row = self._conn.execute(
            """
            SELECT setting_value
            FROM application_settings
            WHERE setting_key = 'active_provider_connection'
            """
        ).fetchone()
        if row is None:
            raise RuntimeError("The active provider connection is not configured.")
        return str(row[0])

    def set_active_provider_connection_id(self, connection_id: str) -> None:
        if self.get_provider_connection(connection_id) is None:
            raise ValueError(f"Unknown provider connection: {connection_id}")
        with self._conn:
            self._conn.execute(
                """
                UPDATE application_settings
                SET setting_value = ?
                WHERE setting_key = 'active_provider_connection'
                """,
                (connection_id,),
            )

    # ------------------------------------------------------------------
    # ChartExtension records
    # ------------------------------------------------------------------

    def get_extension_records(
        self,
        store_key: str,
        symbol: str,
    ) -> list[ChartExtensionStoreRecord]:
        cursor = self._conn.execute(
            """
            SELECT record_id, store_key, symbol, sort_key, payload
            FROM extension_records
            WHERE store_key = ?
              AND symbol = ?
            ORDER BY sort_key ASC, record_id ASC
            """,
            (store_key, symbol),
        )
        return [_row_to_extension_record(row) for row in cursor]

    def put_extension_record(
        self,
        store_key: str,
        symbol: str,
        sort_key: int,
        payload: dict[str, Any],
    ) -> ChartExtensionStoreRecord:
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO extension_records (
                    store_key, symbol, sort_key, payload
                )
                VALUES (?, ?, ?, ?)
                """,
                (store_key, symbol, sort_key, json.dumps(payload)),
            )
        record_id = cursor.lastrowid
        if record_id is None:
            raise RuntimeError("SQLite did not return an extension record id.")
        return ChartExtensionStoreRecord(
            record_id=record_id,
            store_key=store_key,
            symbol=symbol,
            sort_key=sort_key,
            payload=dict(payload),
        )

    def update_extension_record(
        self,
        record_id: int,
        sort_key: int,
        payload: dict[str, Any],
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE extension_records
                SET sort_key = ?,
                    payload = ?
                WHERE record_id = ?
                """,
                (sort_key, json.dumps(payload), record_id),
            )

    def delete_extension_record(self, record_id: int) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM extension_records WHERE record_id = ?",
                (record_id,),
            )


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _datetime_to_ms(dt: datetime) -> int:
    """Convert a UTC-aware datetime to a Unix millisecond timestamp."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Bar timestamps must be timezone-aware.")
    return int(dt.timestamp() * 1000)


def _daily_date_range(day: date, hours: TradingHours | None) -> tuple[int, int]:
    return (
        _datetime_to_ms(daily_date_start(day, hours)),
        _datetime_to_ms(daily_date_start(day + timedelta(days=1), hours)),
    )


def _ms_to_datetime(ms: int) -> datetime:
    """Convert a Unix millisecond timestamp to a UTC-aware datetime."""
    return ms_to_datetime(ms)


def _row_to_bar(row: sqlite3.Row, bar_type: type[Bar] = Bar) -> Bar:
    return bar_type(
        timestamp=_ms_to_datetime(row["timestamp"]),
        open=row["open"],
        high=row["high"],
        low=row["low"],
        close=row["close"],
        volume=row["volume"],
        vwap=row["vwap"],
    )


def _row_to_effective_bar(
    row: sqlite3.Row,
) -> Bar:
    bar = _row_to_bar(row)
    if row["correction_timestamp"] is None:
        return bar
    try:
        _validate_bar(bar)
    except ValueError:
        return _row_to_raw_bar(row)
    return bar


def _row_to_bar_inspection(
    row: sqlite3.Row,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
) -> BarInspection:
    timestamp = _ms_to_datetime(row["timestamp"])
    raw_bar = _row_to_raw_bar(row)

    correction = None
    if row["correction_timestamp"] is not None:
        correction = BarCorrection(
            cache_namespace=cache_namespace,
            symbol=symbol,
            timeframe=timeframe,
            timestamp=timestamp,
            open=row["corrected_open"],
            high=row["corrected_high"],
            low=row["corrected_low"],
            close=row["corrected_close"],
            volume=row["corrected_volume"],
        )
    effective_bar = (
        raw_bar
        if correction is None
        else _apply_bar_correction(raw_bar, correction)
    )
    correction_error = None
    if correction is not None:
        try:
            _validate_bar(effective_bar)
        except BarCorrectionError as exc:
            correction_error = str(exc)
    return BarInspection(
        cache_namespace=cache_namespace,
        symbol=symbol,
        timeframe=timeframe,
        raw_bar=raw_bar,
        effective_bar=effective_bar,
        correction=correction,
        correction_error=correction_error,
    )


def _row_to_raw_bar(row: sqlite3.Row) -> Bar:
    return Bar(
        timestamp=_ms_to_datetime(row["timestamp"]),
        open=row["raw_open"],
        high=row["raw_high"],
        low=row["raw_low"],
        close=row["raw_close"],
        volume=row["raw_volume"],
        vwap=row["vwap"],
    )


def _apply_bar_correction(raw: Bar, correction: BarCorrection) -> Bar:
    return Bar(
        timestamp=raw.timestamp,
        open=raw.open if correction.open is None else correction.open,
        high=raw.high if correction.high is None else correction.high,
        low=raw.low if correction.low is None else correction.low,
        close=raw.close if correction.close is None else correction.close,
        volume=raw.volume if correction.volume is None else correction.volume,
        vwap=raw.vwap,
    )


def _validate_bar(bar: Bar) -> None:
    prices = (bar.open, bar.high, bar.low, bar.close)
    if not all(math.isfinite(value) and value > 0 for value in prices):
        raise BarCorrectionError("Corrected prices must be positive and finite.")
    if bar.high < max(bar.open, bar.close):
        raise BarCorrectionError("Corrected high cannot be below open or close.")
    if bar.low > min(bar.open, bar.close):
        raise BarCorrectionError("Corrected low cannot be above open or close.")
    if (
        not isinstance(bar.volume, int)
        or isinstance(bar.volume, bool)
        or bar.volume < 0
    ):
        raise BarCorrectionError("Corrected volume must be a nonnegative integer.")


def _bar_deviation_values(high: float, low: float, close: float) -> float:
    if high <= 0 or low <= 0 or close <= 0:
        return math.inf
    return max(
        high / close - 1.0,
        close / low - 1.0,
    ) * 100.0


def _row_to_extension_record(row: sqlite3.Row) -> ChartExtensionStoreRecord:
    payload = json.loads(row["payload"])
    if not isinstance(payload, dict):
        raise ValueError("ChartExtension record payload must be a JSON object.")
    return ChartExtensionStoreRecord(
        record_id=row["record_id"],
        store_key=row["store_key"],
        symbol=row["symbol"],
        sort_key=row["sort_key"],
        payload=payload,
    )

