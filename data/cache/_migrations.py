"""Schema initialization and backwards-compatible SQLite migrations."""

import json
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path

from data.aggregator import (
    SYNTHESIS_BASES,
    resample,
)
from data.cache._common import (
    INTRADAY_TIMEFRAMES,
    NATIVE_INTRADAY_TIMEFRAMES,
    fetch_raw_bars,
    replace_bar_range,
    truncate_coverage,
)
from data.models import Bar, Timeframe
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry
from data.session import bucket_start
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import US_EQUITY, TradingHours


_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema.sql"
# Bump _SCHEMA_VERSION (and update _SCHEMA_SHA256) whenever data/schema.sql changes so existing databases re-run it.
_SCHEMA_VERSION = 1
_SCHEMA_SHA256 = "6508300dc97bdb9bf2aac3aefc1b5c66db001cbc7501297c6c6114d67e817b9e"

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

_SPLIT_ONLY_MIGRATION_SETTING = "split_only_bar_cache_migrated"
_FOREIGN_SYNTHESIZED_MIGRATION_SETTING = "foreign_stock_synthesized_bars_cleared"
_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING = "early_close_intraday_bars_repaired"
_REQUIRED_SETTINGS = (
    "active_provider_connection",
    _SPLIT_ONLY_MIGRATION_SETTING,
    _FOREIGN_SYNTHESIZED_MIGRATION_SETTING,
    _EARLY_CLOSE_INTRADAY_MIGRATION_SETTING,
)


def init_schema(conn: sqlite3.Connection, registry: ProviderRegistry) -> None:
    """Initialize tables and run pending migrations, skipping work when current."""
    if _is_schema_current(conn, registry):
        return

    conn.executescript(_SCHEMA_PATH.read_text())
    _migrate_bars_cache_namespace(conn, registry)
    _migrate_watchlist_sort_order(conn)
    _init_provider_connections(conn, registry)
    _migrate_asset_reference_source(conn, registry)
    _migrate_split_only_bar_cache(conn, registry)
    _migrate_foreign_stock_synthesized_bars(conn, registry)
    _migrate_early_close_intraday_bars(conn, registry)
    # Last, so a failed startup leaves an existing database unchanged.
    conn.execute(_TEMPORARY_DAILY_BARS_DDL)
    conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def _is_schema_current(conn: sqlite3.Connection, registry: ProviderRegistry) -> bool:
    """Read-only fast path so worker threads avoid DDL and write-lock contention."""
    try:
        version_row = conn.execute("PRAGMA user_version").fetchone()
        if version_row is None or version_row[0] != _SCHEMA_VERSION:
            return False
        temp_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'temporary_daily_bars'"
        ).fetchone()
        if temp_table is None:
            return False
        markers_row = conn.execute(
            """
            SELECT COUNT(*) FROM application_settings
            WHERE setting_key IN (?, ?, ?, ?)
            """,
            _REQUIRED_SETTINGS,
        ).fetchone()
        if markers_row is None or markers_row[0] != len(_REQUIRED_SETTINGS):
            return False
        options_by_id = {
            row["connection_id"]: row["options"]
            for row in conn.execute("SELECT connection_id, options FROM provider_connections")
        }
        for conn_id in registry.connection_ids:
            if conn_id not in options_by_id:
                return False
            if options_by_id[conn_id] == "{}" and registry.build_connection(conn_id).options:
                return False
        return True
    except sqlite3.OperationalError:
        return False


def _migrate_bars_cache_namespace(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(bars)")}
    if "cache_namespace" in columns:
        return

    with conn:
        conn.execute(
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
        conn.execute(
            """
            INSERT INTO bars_with_namespace (
                cache_namespace, symbol, timeframe, timestamp,
                open, high, low, close, volume, vwap
            )
            SELECT ?, symbol, timeframe, timestamp,
                   open, high, low, close, volume, vwap
            FROM bars
            """,
            (registry.build_connection(registry.fallback_connection_id).cache_namespace,),
        )
        conn.execute("DROP TABLE bars")
        conn.execute("ALTER TABLE bars_with_namespace RENAME TO bars")


def _migrate_split_only_bar_cache(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        marker = conn.execute(
            "SELECT 1 FROM application_settings WHERE setting_key = ?",
            (_SPLIT_ONLY_MIGRATION_SETTING,),
        ).fetchone()
        if marker is not None:
            return

        for namespace, timeframes in registry.legacy_dividend_adjusted_namespaces.items():
            where = "cache_namespace = ?"
            parameters: tuple[str, ...] = (namespace,)
            if timeframes is not None:
                placeholders = ", ".join("?" for _ in timeframes)
                where += f" AND timeframe IN ({placeholders})"
                parameters += tuple(timeframe.value for timeframe in timeframes)
            for table in ("bars", "bar_fetch_coverage", "basis_changes", "bar_corrections"):
                conn.execute(f"DELETE FROM {table} WHERE {where}", parameters)

        conn.execute(
            "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
            (_SPLIT_ONLY_MIGRATION_SETTING,),
        )


def _migrate_foreign_stock_synthesized_bars(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    timeframes = (Timeframe.MIN39.value, Timeframe.MIN65.value)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        marker = conn.execute(
            "SELECT 1 FROM application_settings WHERE setting_key = ?",
            (_FOREIGN_SYNTHESIZED_MIGRATION_SETTING,),
        ).fetchone()
        if marker is not None:
            return

        rows = conn.execute(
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
                (hours := registry.trading_hours_for_namespace(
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
                conn.executemany(
                    f"DELETE FROM {table} WHERE cache_namespace = ? AND symbol = ? AND timeframe IN (?, ?)",
                    params,
                )

        conn.execute(
            "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
            (_FOREIGN_SYNTHESIZED_MIGRATION_SETTING,),
        )


def _migrate_early_close_intraday_bars(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        marker = conn.execute(
            "SELECT 1 FROM application_settings WHERE setting_key = ?",
            (_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING,),
        ).fetchone()
        if marker is not None:
            return

        spans = conn.execute(
            """
            SELECT cache_namespace, symbol,
                   MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts
            FROM bars
            WHERE timeframe IN (?, ?, ?, ?, ?, ?)
            GROUP BY cache_namespace, symbol
            """,
            INTRADAY_TIMEFRAMES,
        ).fetchall()

        for row in spans:
            namespace = row["cache_namespace"]
            symbol = row["symbol"]
            hours = registry.trading_hours_for_namespace(namespace, symbol)
            if hours is None or not hours.regular_session_only:
                continue
            first_day = ms_to_datetime(row["min_ts"]).astimezone(hours.timezone).date()
            last_day = ms_to_datetime(row["max_ts"]).astimezone(hours.timezone).date()
            day = first_day
            while day <= last_day:
                early = hours.early_close(day) if day.weekday() in hours.weekdays else None
                if early is not None:
                    _repair_early_close_day(conn, namespace, symbol, hours, day, early)
                day += timedelta(days=1)

        conn.execute(
            "INSERT INTO application_settings (setting_key, setting_value) VALUES (?, '1')",
            (_EARLY_CLOSE_INTRADAY_MIGRATION_SETTING,),
        )


def _repair_early_close_day(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    hours: TradingHours,
    day: date,
    early_close: time,
) -> None:
    closed_at = datetime.combine(day, early_close, tzinfo=hours.timezone)
    day_end_ms = datetime_to_ms(
        datetime.combine(day + timedelta(days=1), time.min, tzinfo=hours.timezone)
    ) - 1
    conn.execute(
        """
        DELETE FROM bars
        WHERE cache_namespace = ?
          AND symbol = ?
          AND timeframe IN (?, ?, ?, ?)
          AND timestamp >= ?
          AND timestamp <= ?
        """,
        (cache_namespace, symbol, *NATIVE_INTRADAY_TIMEFRAMES, datetime_to_ms(closed_at), day_end_ms),
    )
    for timeframe, bases in SYNTHESIS_BASES.items():
        minutes = timeframe.minutes
        assert minutes is not None
        # Only the bar holding the last minute can mix in later prices.
        start_ms = datetime_to_ms(bucket_start(closed_at - timedelta(minutes=1), minutes, hours))
        key = (cache_namespace, symbol, timeframe.value)
        if conn.execute(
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
        for base in bases:
            base_bars = fetch_raw_bars(conn, cache_namespace, symbol, base, start_ms, day_end_ms)
            if base_bars:
                break
        replace_bar_range(
            conn,
            cache_namespace,
            symbol,
            timeframe,
            start_ms,
            day_end_ms,
            resample(base_bars, timeframe, hours),
        )
        if not base_bars:
            truncate_coverage(conn, key, start_ms)


def _migrate_watchlist_sort_order(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(watchlist)")}
    if "sort_order" in columns:
        return

    with conn:
        conn.execute(
            "ALTER TABLE watchlist ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"
        )
        rows = conn.execute(
            "SELECT rowid, symbol FROM watchlist ORDER BY rowid ASC"
        ).fetchall()
        conn.executemany(
            "UPDATE watchlist SET sort_order = ? WHERE symbol = ?",
            [(index, row["symbol"]) for index, row in enumerate(rows)],
        )


def _migrate_asset_reference_source(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(asset_reference)")}
    if "source" in columns:
        return

    with conn:
        conn.execute("BEGIN IMMEDIATE")
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(asset_reference)")}
        if "source" not in columns:
            conn.execute(
                "ALTER TABLE asset_reference ADD COLUMN source TEXT NOT NULL DEFAULT ''"
            )
            conn.execute(
                "UPDATE asset_reference SET source = ?", (registry.fallback_provider.name,),
            )


def _init_provider_connections(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
) -> None:
    fallback_id = registry.fallback_connection_id
    connection_ids = sorted(registry.connection_ids, key=lambda key: key != fallback_id)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(provider_connections)")}
        if "options" not in columns:
            conn.execute(
                "ALTER TABLE provider_connections ADD COLUMN options TEXT NOT NULL DEFAULT '{}'"
            )
        for sort_order, connection_id in enumerate(connection_ids):
            default = registry.build_connection(connection_id)
            if default.options:
                _migrate_legacy_connection(conn, registry, default)
            conn.execute(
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
        conn.execute(
            """
            INSERT OR IGNORE INTO application_settings (setting_key, setting_value)
            VALUES ('active_provider_connection', ?)
            """,
            (fallback_id,),
        )


def _migrate_legacy_connection(
    conn: sqlite3.Connection,
    registry: ProviderRegistry,
    default: ProviderConnection,
) -> None:
    # A connection first seen after its provider returns still has its legacy columns.
    row = conn.execute(
        """
        SELECT environment, feed
        FROM provider_connections
        WHERE connection_id = ? AND provider_name = ? AND options = '{}'
        """,
        (default.connection_id, default.provider_name),
    ).fetchone()
    if row is None:
        return
    spec, template = registry.connection_template(default.connection_id)
    fixed = dict(template.fixed_options)
    legacy_options = {
        field.key: row[field.key]
        for field in spec.option_fields
        if field.key in row.keys()
        and field.key not in fixed
        and row[field.key] in dict(field.choices)
    }
    connection = registry.build_connection(default.connection_id, legacy_options)
    conn.execute(
        "UPDATE provider_connections SET options = ? WHERE connection_id = ?",
        (json.dumps(dict(connection.options)), default.connection_id),
    )
