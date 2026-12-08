from abc import ABC, abstractmethod
from enum import Enum
import time
from typing import Any, Callable, Generic, TypeVar

from simplechart.extensions._base import (
    ChartExtensionMutation,
    ChartExtensionStoreContext,
)


class AxisPolicy(Enum):
    """
    How a drawing tool treats one persistence axis.

    FIXED_ON   — always persists on that axis; no user toggle.
    FIXED_OFF  — never persists on that axis; no user toggle.
    USER       — the per-drawing choice decides; the tool surfaces a toggle in
                 its Configure dialog and the choice rides in the record.
    """

    FIXED_ON = "fixed_on"
    FIXED_OFF = "fixed_off"
    USER = "user"


R = TypeVar("R")


class VolatileDrawingStore:
    """In-memory volatile drawing records and shared negative-id allocator."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], list[Any]] = {}
        self._next_id = -1

    def next_id(self) -> int:
        record_id = self._next_id
        self._next_id -= 1
        return record_id

    def records(self, store_key: str, symbol: str) -> list[Any]:
        return list(self._records.get((store_key, symbol), ()))

    def add(self, store_key: str, symbol: str, record: Any) -> None:
        self._records.setdefault((store_key, symbol), []).append(record)

    def replace(
        self,
        store_key: str,
        symbol: str,
        match: Callable[[Any], bool],
        record: Any,
    ) -> bool:
        key = (store_key, symbol)
        existing = self._records.get(key)
        if not existing:
            return False
        changed = False
        updated: list[Any] = []
        for current in existing:
            if match(current):
                updated.append(record)
                changed = True
            else:
                updated.append(current)
        if changed:
            self._records[key] = updated
        return changed

    def delete(
        self,
        store_key: str,
        symbol: str,
        match: Callable[[Any], bool],
    ) -> bool:
        key = (store_key, symbol)
        existing = self._records.get(key)
        if not existing:
            return False
        remaining = [current for current in existing if not match(current)]
        if len(remaining) == len(existing):
            return False
        self._records[key] = remaining
        return True


class DrawingStore(ABC, Generic[R]):
    """
    Generic persistence handler for a drawing tool's records.

    A tool subclasses this, sets the class-level configuration, and implements
    the record hooks. The base honors the tool's persistence policy on two
    independent axes:

      - timeframe: whether a drawing shows on every timeframe (no tag) or only
        the timeframe it was created on (tagged).
      - session: whether a drawing survives an app restart (durable, stored via
        the context's SQLite-backed records) or lives only for the current run
        (volatile, kept in process memory).

    Each axis is FIXED_ON, FIXED_OFF, or USER (see AxisPolicy). For a USER axis,
    the base consults the per-drawing hook (wants_timeframe_persistence /
    wants_session_persistence) and the tool surfaces that choice as a toggle.

    Records flow through the standard mutation vocabulary:
        operation "add"     payload {"record": R}  (no id yet)
        operation "update"  payload {"record": R}  (id set)
        operation "delete"  payload {"record": R}  (id set)

    The base assigns ids: durable records receive the positive SQLite row id;
    volatile records receive a negative id so the two backings never collide and
    a record's backing can be told from the sign of its id.
    """

    extension_name: str
    store_key: str
    params_key: str
    timeframe_axis: AxisPolicy
    session_axis: AxisPolicy

    def __init__(
        self,
        context: ChartExtensionStoreContext,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self._context = context
        self._now_ms = now_ms if now_ms is not None else _now_ms
        self._active_symbol: str | None = None
        # Durable records for the active symbol, reloaded on each load_for_symbol.
        self._durable: list[R] = []
        shared_volatile = getattr(context, "volatile_store", None)
        self._volatile_store: VolatileDrawingStore = (
            shared_volatile
            if isinstance(shared_volatile, VolatileDrawingStore)
            else VolatileDrawingStore()
        )

    # ------------------------------------------------------------------
    # Hooks the tool implements
    # ------------------------------------------------------------------

    @abstractmethod
    def to_payload(self, record: R) -> dict[str, Any]: ...

    @abstractmethod
    def from_payload(
        self,
        record_id: int,
        symbol: str,
        sort_key: int,
        payload: dict[str, Any],
    ) -> R: ...

    @abstractmethod
    def sort_key(self, record: R) -> int: ...

    @abstractmethod
    def record_id(self, record: R) -> int | None: ...

    @abstractmethod
    def with_id(self, record: R, record_id: int) -> R: ...

    @abstractmethod
    def series_key(self, record: R) -> str: ...

    @abstractmethod
    def created_timeframe(self, record: R) -> str: ...

    def updated_at_ms(self, record: R) -> int:
        return 0

    def age_off_days(self, record: R) -> float:
        return 0.0

    def touch_record(self, record: R, updated_at_ms: int) -> R:
        return record

    def wants_timeframe_persistence(self, record: R) -> bool:
        """Per-drawing choice for the timeframe axis; consulted only when USER."""
        return True

    def wants_session_persistence(self, record: R) -> bool:
        """Per-drawing choice for the session axis; consulted only when USER."""
        return True

    # ------------------------------------------------------------------
    # Store handler interface
    # ------------------------------------------------------------------

    def load_for_symbol(self, symbol: str) -> None:
        self._active_symbol = symbol
        now_ms = self._now_ms()
        self._durable = []
        for stored in self._context.get_extension_records(self.store_key, symbol):
            record = self.from_payload(stored.record_id, stored.symbol, stored.sort_key, stored.payload)
            normalized = self._normalize_lifecycle(record, now_ms)
            if self._is_expired(normalized, now_ms):
                self._context.delete_extension_record(stored.record_id)
                self._context.remove_series_visibility(self.extension_name, self.series_key(normalized))
                continue
            should_backfill = (
                ("updated_at_ms" not in stored.payload or "age_off_days" not in stored.payload)
                and (
                    self.updated_at_ms(normalized) > 0
                    or self.age_off_days(normalized) > 0.0
                )
            )
            if normalized is not record or should_backfill:
                self._context.update_extension_record(
                    stored.record_id,
                    self.sort_key(normalized),
                    self.to_payload(normalized),
                )
            self._durable.append(normalized)
        self._reconcile_state()

    def params_for(
        self,
        extension_name: str,
        base_params: dict[str, Any],
    ) -> dict[str, Any]:
        if extension_name != self.extension_name:
            return base_params
        params = dict(base_params)
        params[self.params_key] = self._active_records()
        return params

    def apply(self, mutation: ChartExtensionMutation) -> None:
        if mutation.extension_name != self.extension_name:
            return
        if mutation.operation == "add":
            self._add(mutation.payload["record"])
            self._reconcile_state()
        elif mutation.operation == "update":
            self._update(mutation.payload["record"])
        elif mutation.operation == "delete":
            self._delete(mutation.payload["record"])

    def prepare_active_extensions(self) -> None:
        self._expire_stale_records()
        self._reconcile_state()

    def clear_transient(self) -> None:
        # Delete every active-symbol record visible on the current timeframe that
        # is not session-durable. "Persist across sessions" is the only thing that
        # protects a drawing from erasure; the timeframe axis does not matter.
        # _active_records already returns a fresh list, so deleting as we iterate
        # is safe.
        for record in self._active_records():
            if not self._is_durable(record):
                self._delete(record)

    # ------------------------------------------------------------------
    # Policy resolution
    # ------------------------------------------------------------------

    def _is_durable(self, record: R) -> bool:
        if self.session_axis == AxisPolicy.FIXED_ON:
            return True
        if self.session_axis == AxisPolicy.FIXED_OFF:
            return False
        return self.wants_session_persistence(record)

    def _timeframe_tag(self, record: R) -> str | None:
        # None means "show on every timeframe"; a value pins the record to the
        # timeframe it was created on.
        if self.timeframe_axis == AxisPolicy.FIXED_ON:
            return None
        if self.timeframe_axis == AxisPolicy.FIXED_OFF:
            return self.created_timeframe(record)
        if self.wants_timeframe_persistence(record):
            return None
        return self.created_timeframe(record)

    def _visible_on_current_timeframe(self, record: R) -> bool:
        tag = self._timeframe_tag(record)
        return tag is None or tag == self._context.current_timeframe()

    # ------------------------------------------------------------------
    # Record operations
    # ------------------------------------------------------------------

    def _active_records(self) -> list[R]:
        if self._active_symbol is None:
            return []
        volatile: list[R] = self._volatile_store.records(self.store_key, self._active_symbol)
        records = self._durable + volatile
        return [record for record in records if self._visible_on_current_timeframe(record)]

    def _matches_id(self, record_id: int) -> Callable[[Any], bool]:
        return lambda current: self.record_id(current) == record_id

    def _mark_context_mutated(self) -> None:
        mark = getattr(self._context, "mark_mutated", None)
        if callable(mark):
            mark()

    def _add(self, record: R) -> None:
        symbol = self._context.current_symbol()
        if symbol is None:
            return
        record = self.touch_record(record, self._now_ms())
        if self._is_durable(record):
            persisted = self._context.put_extension_record(
                self.store_key,
                symbol,
                self.sort_key(record),
                self.to_payload(record),
            )
            self._durable.append(
                self.from_payload(persisted.record_id, persisted.symbol, persisted.sort_key, persisted.payload)
            )
        else:
            stored = self.with_id(record, self._volatile_store.next_id())
            self._volatile_store.add(self.store_key, symbol, stored)
            self._mark_context_mutated()

    def _update(self, record: R) -> None:
        record_id = self.record_id(record)
        if record_id is None:
            return
        record = self.touch_record(record, self._now_ms())
        was_durable = record_id >= 0
        now_durable = self._is_durable(record)
        if was_durable != now_durable:
            # A USER session toggle flipped the backing: remove from the old
            # backing and re-add to the new one. _add ignores the incoming id
            # and assigns a fresh one for the new backing.
            self._delete(record, reconcile=False)
            self._add(record)
            self._reconcile_state()
            return
        if now_durable:
            self._context.update_extension_record(record_id, self.sort_key(record), self.to_payload(record))
            self._durable = [record if self.record_id(c) == record_id else c for c in self._durable]
        elif self._active_symbol is not None:
            if self._volatile_store.replace(
                self.store_key,
                self._active_symbol,
                self._matches_id(record_id),
                record,
            ):
                self._mark_context_mutated()

    def _delete(self, record: R, *, reconcile: bool = True) -> None:
        record_id = self.record_id(record)
        if record_id is None:
            return
        if record_id >= 0:
            self._context.delete_extension_record(record_id)
            self._durable = [c for c in self._durable if self.record_id(c) != record_id]
        elif self._active_symbol is not None:
            if self._volatile_store.delete(
                self.store_key,
                self._active_symbol,
                self._matches_id(record_id),
            ):
                self._mark_context_mutated()
        self._context.remove_series_visibility(self.extension_name, self.series_key(record))
        if reconcile:
            self._reconcile_state()

    def _reconcile_state(self) -> None:
        if self._active_records():
            self._context.ensure_extension_state(self.extension_name, {self.params_key: []})
        else:
            self._context.remove_extension_state(self.extension_name)

    def _normalize_lifecycle(self, record: R, now_ms: int) -> R:
        if self.updated_at_ms(record) <= 0:
            return self.touch_record(record, now_ms)
        return record

    def _is_expired(self, record: R, now_ms: int) -> bool:
        age_off_days = self.age_off_days(record)
        if age_off_days <= 0.0:
            return False
        expires_at = self.updated_at_ms(record) + int(age_off_days * 86_400_000)
        return expires_at <= now_ms

    def _expire_stale_records(self) -> None:
        if self._active_symbol is None:
            return
        now_ms = self._now_ms()
        for record in list(self._durable):
            if self._is_expired(record, now_ms):
                record_id = self.record_id(record)
                if record_id is not None:
                    self._context.delete_extension_record(record_id)
                self._durable = [c for c in self._durable if c is not record]
                self._context.remove_series_visibility(self.extension_name, self.series_key(record))
        for record in self._volatile_store.records(self.store_key, self._active_symbol):
            if self._is_expired(record, now_ms):
                record_id = self.record_id(record)
                if record_id is not None:
                    self._volatile_store.delete(
                        self.store_key,
                        self._active_symbol,
                        self._matches_id(record_id),
                    )
                self._context.remove_series_visibility(self.extension_name, self.series_key(record))


def _now_ms() -> int:
    return int(time.time() * 1000)
