from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class HorizontalLineRecord:
    symbol: str
    price: float
    timeframe: str
    color: str = "#8b5a2b"
    line_width: float = 1.0
    line_style: str = "solid"
    persist_across_timeframes: bool = False
    persist_across_sessions: bool = False
    updated_at_ms: int = 0
    age_off_days: float = 365.0
    line_id: int | None = None


class HorizontalLineShape:
    """Price-anchored adapter shared by the horizontal-line tool and store."""

    key_prefix = "horizontal_line"
    coord_infix = "price"

    def _coord_of(self, record: HorizontalLineRecord) -> float:
        return record.price

    def _encode_coord(self, coord: float) -> int:
        return int(coord * 1_000_000)

    def _decode_coord(self, encoded: int) -> float:
        return encoded / 1_000_000.0

    def _build_record(
        self,
        coord: float,
        symbol: str,
        timeframe: str,
        **fields: Any,
    ) -> HorizontalLineRecord:
        return HorizontalLineRecord(
            symbol=symbol,
            price=coord,
            timeframe=timeframe,
            **fields,
        )

    def _with_coord(self, record: HorizontalLineRecord, coord: float) -> HorizontalLineRecord:
        return replace(record, price=coord)
