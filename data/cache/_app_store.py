"""Application settings, watchlist, asset reference, provider connections, and extension records."""

import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from data.adjustment import BasisChangeChoice
from data.cache._common import SETTING_UPSERT_SQL, row_to_extension_record
from data.models import AssetReference, ChartExtensionStoreRecord, ChartTimeMode
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry
from data.timestamps import datetime_to_ms, ms_to_datetime


_BASIS_CHANGE_CHOICE_SETTING = "basis_change_choice"
_SHOW_LAST_PRICE_LINE_SETTING = "show_last_price_line"
_SHOW_PAST_EARNINGS_SETTING = "show_past_earnings"
_SHOW_DIVIDENDS_SETTING = "show_dividends"
_THEME_SETTING = "theme"
_CHART_TIME_SETTING = "chart_time"


class _AppStoreMixin:
    _conn: sqlite3.Connection
    registry: ProviderRegistry

    # ------------------------------------------------------------------
    # Application settings
    # ------------------------------------------------------------------

    def _get_setting(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT setting_value FROM application_settings WHERE setting_key = ?",
            (key,),
        ).fetchone()
        return None if row is None else str(row[0])

    def _set_setting(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(SETTING_UPSERT_SQL, (key, value))

    def get_basis_change_choice(self) -> BasisChangeChoice | None:
        """The remembered answer to the basis-change question; None asks."""
        value = self._get_setting(_BASIS_CHANGE_CHOICE_SETTING)
        return None if value is None else BasisChangeChoice(value)

    def set_basis_change_choice(self, choice: BasisChangeChoice | None) -> None:
        if choice is None:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM application_settings WHERE setting_key = ?",
                    (_BASIS_CHANGE_CHOICE_SETTING,),
                )
            return
        self._set_setting(_BASIS_CHANGE_CHOICE_SETTING, choice.value)

    def get_show_last_price_line(self) -> bool:
        """Whether the chart shows its last-price line; on unless turned off."""
        value = self._get_setting(_SHOW_LAST_PRICE_LINE_SETTING)
        return value is None or value == "1"

    def set_show_last_price_line(self, show: bool) -> None:
        self._set_setting(_SHOW_LAST_PRICE_LINE_SETTING, "1" if show else "0")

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
                SETTING_UPSERT_SQL,
                (
                    (_SHOW_PAST_EARNINGS_SETTING, "1" if earnings else "0"),
                    (_SHOW_DIVIDENDS_SETTING, "1" if dividends else "0"),
                ),
            )

    def get_theme(self) -> str:
        """The saved theme name; Light until one is chosen."""
        value = self._get_setting(_THEME_SETTING)
        return "Light" if value is None else value

    def set_theme(self, name: str) -> None:
        self._set_setting(_THEME_SETTING, name)

    def get_chart_time(self) -> ChartTimeMode:
        """The saved chart time mode ('Local' or 'Market'); Local until chosen."""
        return "Market" if self._get_setting(_CHART_TIME_SETTING) == "Market" else "Local"

    def set_chart_time(self, mode: ChartTimeMode) -> None:
        if mode not in ("Local", "Market"):
            raise ValueError(f"Unsupported chart time mode: {mode!r}")
        self._set_setting(_CHART_TIME_SETTING, mode)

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
        row = self._conn.execute("SELECT MAX(sort_order) FROM watchlist").fetchone()
        next_order = 0 if row[0] is None else int(row[0]) + 1
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO watchlist (symbol, sort_order) VALUES (?, ?)",
                (symbol, next_order),
            )

    def remove_from_watchlist(self, symbol: str) -> None:
        """Remove a symbol from the watchlist."""
        with self._conn:
            self._conn.execute("DELETE FROM watchlist WHERE symbol = ?", (symbol,))

    def reorder_watchlist(self, symbols: list[str]) -> None:
        """Persist the user-defined order for the current watchlist symbols."""
        with self._conn:
            self._conn.executemany(
                "UPDATE watchlist SET sort_order = ? WHERE symbol = ?",
                [(index, symbol) for index, symbol in enumerate(symbols)],
            )

    # ------------------------------------------------------------------
    # Asset reference
    # ------------------------------------------------------------------

    def get_asset_reference(
        self, symbol: str, *, source: str | None = None,
    ) -> AssetReference | None:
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
            refreshed_at=ms_to_datetime(row["refreshed_at"]),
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
                (normalized, company_name, datetime_to_ms(refreshed_at), source),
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
        value = self._get_setting("active_provider_connection")
        if value is None:
            raise RuntimeError("The active provider connection is not configured.")
        return value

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
        """Return extension records for (store_key, symbol), ordered by sort_key then record_id."""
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
        return [row_to_extension_record(row) for row in cursor]

    def put_extension_record(
        self,
        store_key: str,
        symbol: str,
        sort_key: int,
        payload: dict[str, Any],
    ) -> ChartExtensionStoreRecord:
        """Insert one extension record in a single transaction and return it with its record_id."""
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO extension_records (store_key, symbol, sort_key, payload)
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
        """Update an extension record's sort_key and payload in a single transaction."""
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
        """Delete an extension record by record_id in a single transaction."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM extension_records WHERE record_id = ?",
                (record_id,),
            )
