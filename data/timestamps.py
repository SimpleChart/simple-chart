"""
data/timestamps.py

UTC millisecond timestamp conversions on every platform:
datetime.fromtimestamp rejects times before 1970 on Windows.
"""

from datetime import UTC, datetime, timedelta

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND = timedelta(milliseconds=1)


def ms_to_datetime(timestamp_ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=timestamp_ms)


def datetime_to_ms(dt: datetime) -> int:
    """Convert a timezone-aware datetime to exact UTC milliseconds."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Bar timestamps must be timezone-aware.")
    return (dt.astimezone(UTC) - _EPOCH) // _MILLISECOND
