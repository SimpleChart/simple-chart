"""Bar inspection, suspicious-bar scanning, user corrections, and bar refresh."""

import math
import sqlite3
from collections.abc import Collection
from datetime import date, datetime, time, timedelta

from data.aggregator import synthesize_bars
from data.cache._common import (
    BAR_INSPECTION_COLUMNS,
    BarCorrectionError,
    IdenticalCorrectionError,
    apply_bar_correction,
    bar_deviation_values,
    fetch_raw_bars,
    replace_bar_range,
    row_to_bar_inspection,
    validate_bar,
)
from data.calendar import MARKET_TIMEZONE, bar_session_key, session_date_anchor
from data.models import (
    Bar,
    BarCorrection,
    BarInspection,
    SuspiciousBarCandidate,
    Timeframe,
)
from data.session import daily_date_start, session_grid_hours
from data.timestamps import datetime_to_ms
from data.trading_hours import US_EQUITY, TradingHours


class _CorrectionsMixin:
    _conn: sqlite3.Connection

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
        """
        Replace one cached provider bar, re-key or prune its correction, and
        rebuild affected materialized synthesized bars in a single transaction.
        """
        original_timestamp_ms = datetime_to_ms(original_timestamp)
        refreshed_timestamp_ms = datetime_to_ms(refreshed_bar.timestamp)
        validate_bar(refreshed_bar)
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
                (cache_namespace, symbol, timeframe.value, original_timestamp_ms),
            ).fetchone()
            if row is None:
                raise BarCorrectionError("The provider bar to refresh does not exist.")

            if refreshed_timestamp_ms != original_timestamp_ms:
                collision = self._conn.execute(
                    """
                    SELECT 1 FROM bars
                    WHERE cache_namespace = ?
                      AND symbol = ?
                      AND timeframe = ?
                      AND timestamp = ?
                    """,
                    (cache_namespace, symbol, timeframe.value, refreshed_timestamp_ms),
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
                    None if row["corrected_open"] == refreshed_bar.open else row["corrected_open"],
                    None if row["corrected_high"] == refreshed_bar.high else row["corrected_high"],
                    None if row["corrected_low"] == refreshed_bar.low else row["corrected_low"],
                    None if row["corrected_close"] == refreshed_bar.close else row["corrected_close"],
                    None if row["corrected_volume"] == refreshed_bar.volume else row["corrected_volume"],
                )

            key = (cache_namespace, symbol, timeframe.value, original_timestamp_ms)
            for table in ("bar_corrections", "bars"):
                self._conn.execute(
                    f"""
                    DELETE FROM {table}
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
            if correction_values is not None and any(v is not None for v in correction_values):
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
        """Rebuild materialized synthesized bars for one exchange day inside caller's txn."""
        grid = session_grid_hours(hours)
        day = timestamp.astimezone(grid.timezone).date()
        start_ms = datetime_to_ms(datetime.combine(day, time.min, tzinfo=grid.timezone))
        end_ms = datetime_to_ms(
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
        base_bars = fetch_raw_bars(
            self._conn, cache_namespace, symbol, base_timeframe, start_ms, end_ms,
        )
        replace_bar_range(
            self._conn,
            cache_namespace,
            symbol,
            timeframe,
            start_ms,
            end_ms,
            synthesize_bars(base_bars, timeframe, hours),
        )

    def get_bar_inspection(
        self,
        cache_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        timestamp: datetime,
    ) -> BarInspection | None:
        timestamp_ms = datetime_to_ms(timestamp)
        row = self._conn.execute(
            f"""
            SELECT {BAR_INSPECTION_COLUMNS}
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
        return row_to_bar_inspection(row, cache_namespace, symbol, timeframe)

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
            zone = MARKET_TIMEZONE if hours is None else hours.timezone
            start = datetime.combine(start_date, time.min, zone)
            end = datetime.combine(end_date, time.min, zone)
        else:
            start = daily_date_start(start_date, hours)
            end = daily_date_start(end_date, hours)
        rows = self._conn.execute(
            f"""
            SELECT {BAR_INSPECTION_COLUMNS}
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
                datetime_to_ms(start),
                datetime_to_ms(end),
            ),
        )
        return [
            row_to_bar_inspection(row, cache_namespace, symbol, timeframe)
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
            f"""
            SELECT {BAR_INSPECTION_COLUMNS}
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
            deviation_percent = bar_deviation_values(
                row["raw_high"],
                row["raw_low"],
                row["raw_close"],
            )
            if deviation_percent < minimum_deviation_percent:
                continue
            inspection = row_to_bar_inspection(row, cache_namespace, symbol, timeframe)
            candidates.append(SuspiciousBarCandidate(inspection, deviation_percent))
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
            f"""
            SELECT {BAR_INSPECTION_COLUMNS}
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
            (cache_namespace, symbol, timeframe.value, start_ts_ms, end_ts_ms),
        )
        return sum(
            row_to_bar_inspection(
                row, cache_namespace, symbol, timeframe,
            ).correction_error is not None
            for row in rows
        )

    def put_bar_correction(self, correction: BarCorrection) -> None:
        """
        Replace the complete override set for one provider bar in a single
        transaction, dropping overrides that match the raw provider values.
        """
        timestamp_ms = datetime_to_ms(correction.timestamp)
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
        effective = apply_bar_correction(inspection.raw_bar, correction)
        validate_bar(effective)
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
        """Delete one bar correction in a single transaction, keeping the raw bar."""
        timestamp_ms = datetime_to_ms(timestamp)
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
