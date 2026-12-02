"""Adjustment basis-change ledger and transactional bar/correction rescaling."""

import sqlite3
from collections.abc import Collection

from data.adjustment import BasisChange, BasisChangeRecord
from data.cache._common import (
    MAX_TIMESTAMP_MS,
    fetch_bar_coverage,
    rewind_temporary_daily_bars,
    scale_corrections,
)
from data.models import Timeframe
from data.trading_hours import TradingHours


class _BasisMixin:
    _conn: sqlite3.Connection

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
        """
        Prepare a native timeframe and its dependents for re-download on a new
        adjustment basis in a single transaction.
        """
        timeframes = (timeframe, *dependent_timeframes)
        corrections_end_ms = (
            change.new_basis_from_ms
            if change.new_basis_from_ms is not None
            else MAX_TIMESTAMP_MS
        )
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            coverage = fetch_bar_coverage(self._conn, cache_namespace, symbol, timeframe)
            for scaled in timeframes:
                key = (cache_namespace, symbol, scaled.value)
                if scaled == Timeframe.DAILY:
                    rewind_temporary_daily_bars(
                        self._conn, cache_namespace, symbol, boundary_ms, hours,
                    )
                scale_corrections(
                    self._conn,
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
                (*key, boundary_ms, coverage[0], change.ratio, change.volume_factor),
            )

    def rescale_basis_changes(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        dependent_timeframes: Collection[Timeframe],
    ) -> None:
        """
        Move a timeframe's contiguous recorded old-basis bars and corrections
        to the new basis and clear the basis-change ledger in a single transaction.
        """
        key = (cache_namespace, symbol, timeframe.value)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            coverage = fetch_bar_coverage(self._conn, cache_namespace, symbol, timeframe)
            if coverage is not None:
                coverage_start_ms = coverage[0]
                records = self._conn.execute(
                    """
                    SELECT old_coverage_start, boundary_timestamp, ratio, volume_factor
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
                        scale_corrections(
                            self._conn,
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
        """
        Delete a timeframe's recorded old-basis bars, corrections, and
        basis-change ledger in a single transaction.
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
