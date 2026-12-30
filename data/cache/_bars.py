"""Bar storage, temporary daily bars, fetch coverage, and symbol rewind."""

import sqlite3
from collections.abc import Collection, Mapping
from datetime import date, datetime
from threading import Event

import numpy as np

from data.adjustment import SAME_BASIS_TOLERANCE
from data.cache._common import (
    MAX_TIMESTAMP_MS,
    MIN_TIMESTAMP_MS,
    TemporaryDailyBar,
    daily_date_range,
    fetch_bar_coverage,
    fetch_raw_bars,
    insert_bars,
    replace_bar_range,
    rewind_temporary_daily_bars,
    row_to_bar,
    row_to_effective_bar,
    truncate_coverage,
)
from data.models import Bar, Timeframe
from data.session import daily_bar_date
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import TradingHours


class _BarsMixin:
    _conn: sqlite3.Connection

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
        """Return cached effective bars in [start_ts_ms, end_ts_ms], oldest-first."""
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
            row_to_bar(row, TemporaryDailyBar) if row["temporary"] else row_to_effective_bar(row)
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
        return fetch_raw_bars(
            self._conn, cache_namespace, symbol, timeframe, start_ts_ms, end_ts_ms,
        )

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
        """Insert or replace bars in a single transaction."""
        evening_daily = (
            timeframe == Timeframe.DAILY and hours is not None and hours.open_previous_day
        )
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
                    [(datetime_to_ms(replace_futures_tail_from), MAX_TIMESTAMP_MS)]
                    if replace_futures_tail_from is not None
                    else [
                        (start, end - 1)
                        for start, end in (
                            daily_date_range(day, hours) for day in session_dates
                        )
                    ]
                )
                self._conn.executemany(
                    """DELETE FROM bars WHERE cache_namespace = ? AND symbol = ?
                       AND timeframe = 'daily' AND timestamp BETWEEN ? AND ?""",
                    ((cache_namespace, symbol, start, end) for start, end in ranges),
                )
            insert_bars(self._conn, cache_namespace, symbol, timeframe, bars, replace=True)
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
                    (
                        cache_namespace,
                        symbol,
                        stamp,
                        *daily_date_range(daily_bar_date(ms_to_datetime(stamp), hours), hours),
                    )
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
            datetime_to_ms(bar.timestamp): (bar.open, bar.high, bar.low, bar.close, bar.volume)
            for bar in bars
        }
        rows = []
        for stamp in stamps:
            start, end = daily_date_range(daily_bar_date(stamp, hours), hours)
            stamp_ms = datetime_to_ms(stamp)
            values = by_stamp.get(stamp_ms, (None,) * 5)
            rows.append((
                cache_namespace, symbol, stamp_ms, retry_after_ms, *values,
                cache_namespace, symbol, start, end,
            ))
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

    def replace_history_bars(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
        bars: list[Bar],
    ) -> None:
        """
        Replace the bars in [start_ts_ms, end_ts_ms) in one transaction. A bar
        at end_ts_ms belongs to the newer range and is ignored.
        """
        owned = [bar for bar in bars if start_ts_ms <= datetime_to_ms(bar.timestamp) < end_ts_ms]
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._prune_replaced_corrections(
                cache_namespace, symbol, timeframe, start_ts_ms, end_ts_ms - 1, owned,
            )
            replace_bar_range(
                self._conn,
                cache_namespace,
                symbol,
                timeframe,
                start_ts_ms,
                end_ts_ms - 1,
                owned,
                or_replace=True,
            )

    def _prune_replaced_corrections(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        start_ts_ms: int,
        end_ts_ms: int,
        bars: list[Bar],
    ) -> None:
        """
        Delete corrections in the range whose cached bar is about to be removed
        or replaced on another basis. One without a cached bar is kept: the app
        removed that bar itself and has already rescaled the correction.
        """
        key = (cache_namespace, symbol, timeframe.value)
        corrected = self._conn.execute(
            """
            SELECT bars.timestamp, bars.open, bars.close
            FROM bar_corrections JOIN bars USING (cache_namespace, symbol, timeframe, timestamp)
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ?
              AND timestamp BETWEEN ? AND ?
            """,
            (*key, start_ts_ms, end_ts_ms),
        )
        replacements = {datetime_to_ms(bar.timestamp): bar for bar in bars}
        discarded: list[tuple[str, str, str, int]] = []
        for stamp, old_open, old_close in corrected:
            replacement = replacements.get(stamp)
            if (
                replacement is None
                or abs(replacement.open - old_open) > old_open * SAME_BASIS_TOLERANCE
                or abs(replacement.close - old_close) > old_close * SAME_BASIS_TOLERANCE
            ):
                discarded.append((*key, stamp))
        self._conn.executemany(
            """
            DELETE FROM bar_corrections
            WHERE cache_namespace = ? AND symbol = ? AND timeframe = ? AND timestamp = ?
            """,
            discarded,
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
        *,
        prune_corrections: bool = False,
    ) -> None:
        """Replace materialized bars in [start_ts_ms, end_ts_ms] and coverage in one transaction."""
        with self._conn:
            if prune_corrections:
                self._conn.execute("BEGIN IMMEDIATE")
                self._prune_replaced_corrections(
                    cache_namespace, symbol, timeframe, start_ts_ms, end_ts_ms, bars,
                )
            replace_bar_range(
                self._conn,
                cache_namespace,
                symbol,
                timeframe,
                start_ts_ms,
                end_ts_ms,
                bars,
                or_replace=True,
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
        """
        Delete one symbol's bars at or after each timeframe's boundary in a
        single transaction, clearing native coverage and truncating synthesized
        coverage to the boundary.
        """
        with self._conn:
            for timeframe, boundary_ms in boundaries.items():
                key = (cache_namespace, symbol, timeframe.value)
                if timeframe == Timeframe.DAILY:
                    rewind_temporary_daily_bars(
                        self._conn, cache_namespace, symbol, boundary_ms, hours,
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
                truncate_coverage(self._conn, key, boundary_ms)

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
        start_ts_ms: int = MIN_TIMESTAMP_MS,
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
        return fetch_bar_coverage(self._conn, cache_namespace, symbol, timeframe)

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
                    start_timestamp = MIN(start_timestamp, excluded.start_timestamp),
                    end_timestamp = MAX(end_timestamp, excluded.end_timestamp)
                """,
                (cache_namespace, symbol, timeframe.value, start_ts_ms, end_ts_ms),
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
                (cache_namespace, symbol, timeframe.value, start_ts_ms, end_ts_ms),
            )
