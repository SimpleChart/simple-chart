"""Shared SQLite row mappers, bar validation, and low-level bar/coverage helpers."""

import json
import math
import sqlite3
from collections.abc import Iterable
from datetime import date, timedelta

from data.errors import UserFacingError
from data.models import (
    Bar,
    BarCorrection,
    BarInspection,
    ChartExtensionStoreRecord,
    Timeframe,
)
from data.session import daily_bar_date, daily_date_start
from data.timestamps import datetime_to_ms, ms_to_datetime
from data.trading_hours import TradingHours


MIN_TIMESTAMP_MS = -(2**63)
MAX_TIMESTAMP_MS = 2**63 - 1
NATIVE_INTRADAY_TIMEFRAMES = (
    Timeframe.MIN1.value,
    Timeframe.MIN5.value,
    Timeframe.MIN15.value,
    Timeframe.MIN30.value,
)
INTRADAY_TIMEFRAMES = (
    *NATIVE_INTRADAY_TIMEFRAMES,
    Timeframe.MIN39.value,
    Timeframe.MIN65.value,
)

BAR_INSPECTION_COLUMNS = """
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
"""

SETTING_UPSERT_SQL = """
    INSERT INTO application_settings (setting_key, setting_value)
    VALUES (?, ?)
    ON CONFLICT(setting_key) DO UPDATE SET
        setting_value = excluded.setting_value
"""


class BarCorrectionError(UserFacingError, ValueError):
    """A bar correction or provider-bar refresh the user must change."""


class IdenticalCorrectionError(BarCorrectionError):
    """A bar correction whose values all match the provider bar."""


class TemporaryDailyBar(Bar):
    # Bar equality includes the concrete type, so identical provider values still redraw.
    __slots__ = ()


def daily_date_range(day: date, hours: TradingHours | None) -> tuple[int, int]:
    return (
        datetime_to_ms(daily_date_start(day, hours)),
        datetime_to_ms(daily_date_start(day + timedelta(days=1), hours)),
    )


def fetch_raw_bars(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    start_ts_ms: int,
    end_ts_ms: int,
) -> list[Bar]:
    cursor = conn.execute(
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
    return [row_to_bar(row) for row in cursor]


def fetch_bar_coverage(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
) -> tuple[int, int] | None:
    row = conn.execute(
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


def insert_bars(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    bars: Iterable[Bar],
    *,
    replace: bool = True,
) -> None:
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    key = (cache_namespace, symbol, timeframe.value)
    rows = [
        (
            *key,
            datetime_to_ms(bar.timestamp),
            bar.open,
            bar.high,
            bar.low,
            bar.close,
            bar.volume,
            bar.vwap,
        )
        for bar in bars
    ]
    if not rows:
        return
    conn.executemany(
        f"""
        {verb} INTO bars
            (cache_namespace, symbol, timeframe, timestamp,
             open, high, low, close, volume, vwap)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def replace_bar_range(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
    start_ms: int,
    end_ms: int,
    bars: list[Bar],
    *,
    or_replace: bool = False,
) -> None:
    conn.execute(
        """
        DELETE FROM bars
        WHERE cache_namespace = ?
          AND symbol = ?
          AND timeframe = ?
          AND timestamp >= ?
          AND timestamp <= ?
        """,
        (cache_namespace, symbol, timeframe.value, start_ms, end_ms),
    )
    insert_bars(conn, cache_namespace, symbol, timeframe, bars, replace=or_replace)


def truncate_coverage(
    conn: sqlite3.Connection,
    key: tuple[str, str, str],
    boundary_ms: int,
) -> None:
    conn.execute(
        """
        DELETE FROM bar_fetch_coverage
        WHERE cache_namespace = ?
          AND symbol = ?
          AND timeframe = ?
          AND start_timestamp >= ?
        """,
        (*key, boundary_ms),
    )
    conn.execute(
        """
        UPDATE bar_fetch_coverage
        SET end_timestamp = MIN(end_timestamp, ?)
        WHERE cache_namespace = ?
          AND symbol = ?
          AND timeframe = ?
        """,
        (boundary_ms, *key),
    )


def rewind_temporary_daily_bars(
    conn: sqlite3.Connection,
    cache_namespace: str,
    symbol: str,
    boundary_ms: int,
    hours: TradingHours | None,
) -> None:
    start = boundary_ms
    if boundary_ms != MIN_TIMESTAMP_MS:
        day = daily_bar_date(ms_to_datetime(boundary_ms), hours)
        start = datetime_to_ms(daily_date_start(day, hours))
    conn.execute(
        """
        DELETE FROM temporary_daily_bars
        WHERE cache_namespace = ? AND symbol = ? AND timestamp >= ?
        """,
        (cache_namespace, symbol, start),
    )


def scale_corrections(
    conn: sqlite3.Connection,
    key: tuple[str, str, str],
    start_ms: int,
    end_ms: int,
    ratio: float,
    volume_factor: float,
) -> None:
    """Move corrections in [start_ms, end_ms) to a new basis."""
    conn.execute(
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


def row_to_bar(row: sqlite3.Row, bar_type: type[Bar] = Bar) -> Bar:
    return bar_type(
        timestamp=ms_to_datetime(row["timestamp"]),
        open=row["open"],
        high=row["high"],
        low=row["low"],
        close=row["close"],
        volume=row["volume"],
        vwap=row["vwap"],
    )


def row_to_raw_bar(row: sqlite3.Row) -> Bar:
    return Bar(
        timestamp=ms_to_datetime(row["timestamp"]),
        open=row["raw_open"],
        high=row["raw_high"],
        low=row["raw_low"],
        close=row["raw_close"],
        volume=row["raw_volume"],
        vwap=row["vwap"],
    )


def row_to_effective_bar(row: sqlite3.Row) -> Bar:
    bar = row_to_bar(row)
    if row["correction_timestamp"] is None:
        return bar
    try:
        validate_bar(bar)
    except ValueError:
        return row_to_raw_bar(row)
    return bar


def row_to_bar_inspection(
    row: sqlite3.Row,
    cache_namespace: str,
    symbol: str,
    timeframe: Timeframe,
) -> BarInspection:
    timestamp = ms_to_datetime(row["timestamp"])
    raw_bar = row_to_raw_bar(row)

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
        else apply_bar_correction(raw_bar, correction)
    )
    correction_error = None
    if correction is not None:
        try:
            validate_bar(effective_bar)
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


def apply_bar_correction(raw: Bar, correction: BarCorrection) -> Bar:
    return Bar(
        timestamp=raw.timestamp,
        open=raw.open if correction.open is None else correction.open,
        high=raw.high if correction.high is None else correction.high,
        low=raw.low if correction.low is None else correction.low,
        close=raw.close if correction.close is None else correction.close,
        volume=raw.volume if correction.volume is None else correction.volume,
        vwap=raw.vwap,
    )


def validate_bar(bar: Bar) -> None:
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


def bar_deviation_values(high: float, low: float, close: float) -> float:
    if high <= 0 or low <= 0 or close <= 0:
        return math.inf
    return max(high / close - 1.0, close / low - 1.0) * 100.0


def row_to_extension_record(row: sqlite3.Row) -> ChartExtensionStoreRecord:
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
