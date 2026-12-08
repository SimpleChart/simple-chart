from collections.abc import Callable, Sequence
from typing import Any

from app.state import ChartExtensionState
from app.state import State
from data.cache import Cache
from simplechart.extensions._drawing_store import VolatileDrawingStore
from simplechart.extensions._guard import call_store_handler
from simplechart.extensions._store_registry import (
    all_store_handlers,
    store_handler_owner,
)
from simplechart.api import (
    ChartExtensionMutation,
    ChartExtensionStoreHandler,
    ChartExtensionStoreRecord,
    DrawingStore,
)


class ChartExtensionStore:
    # Every handler call goes through the guard individually: a handler that
    # raises turns off only its owner's extensions, and the loop goes on.

    def __init__(
        self,
        state: State,
        cache: Cache,
        handlers: Sequence[ChartExtensionStoreHandler] | None = None,
        *,
        volatile_store: VolatileDrawingStore | None = None,
        on_mutated: Callable[[str], None] | None = None,
        context: AppChartExtensionStoreContext | None = None,
    ) -> None:
        self._state = state
        self._context = (
            context
            if context is not None
            else AppChartExtensionStoreContext(state, cache, volatile_store=volatile_store)
        )
        self._on_mutated = on_mutated
        self._handlers: list[tuple[str, ChartExtensionStoreHandler]] = []
        if handlers is not None:
            for handler in handlers:
                owner = store_handler_owner(type(handler))
                self._handlers.append(
                    (owner if owner is not None else type(handler).__module__, handler)
                )
            return
        for factory, owner in all_store_handlers():
            created = call_store_handler(owner, factory, self._context)
            if created is not None:
                self._handlers.append((owner, created))

    def load_for_symbol(self, symbol: str) -> None:
        for owner, handler in self._handlers:
            call_store_handler(owner, handler.load_for_symbol, symbol)

    def apply(self, mutation: ChartExtensionMutation) -> None:
        self._context.reset_mutated()
        for owner, handler in self._handlers:
            call_store_handler(owner, handler.apply, mutation)
        self._notify_if_mutated()

    def prepare_active_extensions(self) -> None:
        for owner, handler in self._handlers:
            call_store_handler(owner, handler.prepare_active_extensions)

    def clear_transient_drawings(self) -> None:
        self._context.reset_mutated()
        # Only drawing stores own erasable drawings; indicator handlers (e.g.
        # AVWAP anchors) are not drawings and are never touched here.
        for owner, handler in self._handlers:
            if isinstance(handler, DrawingStore):
                call_store_handler(owner, handler.clear_transient)
        self._notify_if_mutated()

    def _notify_if_mutated(self) -> None:
        if self._context.mutated and self._on_mutated is not None:
            symbol = self._state.symbol
            if symbol is not None:
                self._on_mutated(symbol)

    def params_for(
        self,
        extension_name: str,
        base_params: dict[str, Any],
    ) -> dict[str, Any]:
        params = base_params
        for owner, handler in self._handlers:
            resolved = call_store_handler(
                owner,
                handler.params_for,
                extension_name,
                params,
            )
            if resolved is not None:
                params = resolved
        return params


class AppChartExtensionStoreContext:

    def __init__(
        self,
        state: State,
        cache: Cache,
        volatile_store: VolatileDrawingStore | None = None,
    ) -> None:
        self._state = state
        self._cache = cache
        self._volatile_store = (
            volatile_store if volatile_store is not None else VolatileDrawingStore()
        )
        self._mutated = False

    @property
    def volatile_store(self) -> VolatileDrawingStore:
        return self._volatile_store

    @property
    def mutated(self) -> bool:
        return self._mutated

    def reset_mutated(self) -> None:
        self._mutated = False

    def mark_mutated(self) -> None:
        self._mutated = True

    def current_symbol(self) -> str | None:
        return self._state.symbol

    def current_timeframe(self) -> str | None:
        return self._state.timeframe.value

    def get_extension_records(
        self,
        store_key: str,
        symbol: str,
    ) -> list[ChartExtensionStoreRecord]:
        return self._cache.get_extension_records(store_key, symbol)

    def put_extension_record(
        self,
        store_key: str,
        symbol: str,
        sort_key: int,
        payload: dict[str, Any],
    ) -> ChartExtensionStoreRecord:
        self._mutated = True
        return self._cache.put_extension_record(store_key, symbol, sort_key, payload)

    def update_extension_record(
        self,
        record_id: int,
        sort_key: int,
        payload: dict[str, Any],
    ) -> None:
        self._mutated = True
        self._cache.update_extension_record(record_id, sort_key, payload)

    def delete_extension_record(self, record_id: int) -> None:
        self._mutated = True
        self._cache.delete_extension_record(record_id)

    def ensure_extension_state(
        self,
        name: str,
        params: dict[str, Any],
    ) -> None:
        if self._state.get_extension(name) is None:
            self._state.extensions.append(ChartExtensionState(name=name, params=params))
            self._mutated = True

    def remove_extension_state(self, name: str) -> None:
        remaining = [
            state for state in self._state.extensions
            if state.name != name
        ]
        if len(remaining) != len(self._state.extensions):
            self._state.extensions = remaining
            self._mutated = True

    def remove_series_visibility(
        self,
        extension_name: str,
        series_key: str,
    ) -> None:
        ind_state = self._state.get_extension(extension_name)
        if ind_state is not None:
            ind_state.series_visibility.pop(series_key, None)
