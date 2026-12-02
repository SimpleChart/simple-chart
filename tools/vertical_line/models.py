from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class VerticalLineRecord:
    symbol: str
    timestamp_ms: int
    timeframe: str
    color: str = "#8b5a2b"
    line_width: float = 1.0
    line_style: str = "solid"
    persist_across_timeframes: bool = False
    persist_across_sessions: bool = False
    updated_at_ms: int = 0
    age_off_days: float = 60.0
    line_id: int | None = None


class VerticalLineShape:
    """Timestamp-anchored adapter shared by the vertical-line tool and store."""

    key_prefix = "vertical_line"
    coord_infix = "ts"

    def _coord_of(self, record: VerticalLineRecord) -> float:
        return float(record.timestamp_ms)

    def _encode_coord(self, coord: float) -> int:
        return int(coord)

    def _decode_coord(self, encoded: int) -> float:
        return float(encoded)

    def _build_record(
        self,
        coord: float,
        symbol: str,
        timeframe: str,
        **fields: Any,
    ) -> VerticalLineRecord:
        return VerticalLineRecord(
            symbol=symbol,
            timestamp_ms=int(coord),
            timeframe=timeframe,
            **fields,
        )

    def _with_coord(self, record: VerticalLineRecord, coord: float) -> VerticalLineRecord:
        return replace(record, timestamp_ms=int(coord))
