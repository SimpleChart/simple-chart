"""
data/cache

SQLite-backed cache for OHLCV bar data, bar corrections, adjustment basis
changes, provider connections, application settings, watchlist, asset
reference, and plugin-owned extension records.
"""

import sqlite3

from data.cache._app_store import _AppStoreMixin
from data.cache._bars import _BarsMixin
from data.cache._basis import _BasisMixin
from data.cache._common import (
    BarCorrectionError as BarCorrectionError,
    IdenticalCorrectionError as IdenticalCorrectionError,
    TemporaryDailyBar as TemporaryDailyBar,
)
from data.cache._corrections import _CorrectionsMixin
from data.cache._migrations import init_schema
from data.provider.registry import ProviderRegistry


class Cache(_BarsMixin, _CorrectionsMixin, _BasisMixin, _AppStoreMixin):
    """Wraps a SQLite connection and exposes all persistence operations."""

    def __init__(self, db_path: str, *, registry: ProviderRegistry) -> None:
        self.db_path = db_path
        self.registry = registry
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # WAL mode allows concurrent reads while background workers write.
        self._conn.execute("PRAGMA journal_mode=WAL")
        try:
            init_schema(self._conn, self.registry)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
