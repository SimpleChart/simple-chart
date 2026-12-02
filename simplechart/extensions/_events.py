"""Interaction events, sessions, mutations, and store protocols for extensions."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

from data.models import ChartExtensionStoreRecord
from simplechart.extensions._primitives import ChartExtensionRender


class ChartExtensionAddMode(str, Enum):
    DIALOG = "dialog"
    CONTEXT = "context"
    TOOLBAR = "toolbar"
    HIDDEN = "hidden"


@dataclass(frozen=True)
class ChartEvent:
    x: float
    y: float
    bar_index: int | None
    timestamp_ms: int | None
    button: str = "left"
    modifiers: frozenset[str] = field(default_factory=frozenset)
    pixel_size_x: float = 0.0
    pixel_size_y: float = 0.0


@dataclass(frozen=True)
class ChartExtensionAction:
    extension_name: str
    action_key: str
    label: str


@dataclass(frozen=True)
class ChartExtensionMutation:
    extension_name: str
    operation: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ChartExtensionConfig:
    label: str
    params: dict[str, Any]


@dataclass(frozen=True)
class HitTestResult:
    extension_name: str
    handle_key: str
    cursor: str | None = None
    priority: int | float | np.integer[Any] | np.floating[Any] | np.bool_ = 0


@dataclass
class DragSession:
    extension_name: str
    handle_key: str
    original_params: dict[str, Any]
    working_params: dict[str, Any]


@dataclass
class DrawingSession:
    extension_name: str
    tool_key: str
    original_params: dict[str, Any]
    working_params: dict[str, Any]


@dataclass
class DrawingToolResult:
    session: DrawingSession | None = None
    render: ChartExtensionRender | None = None
    mutation: ChartExtensionMutation | None = None
    done: bool = False
    cancel: bool = False
    deactivate_tool: bool = False
    # Request the generic "clear transient drawings" capability: delete every
    # active-symbol drawing visible on the current timeframe that does not
    # persist across sessions. The runtime fans this out across the stores.
    clear_transient: bool = False


class ChartExtensionStoreContext(Protocol):

    def current_symbol(self) -> str | None: ...

    def current_timeframe(self) -> str | None: ...

    def get_extension_records(
        self,
        store_key: str,
        symbol: str,
    ) -> list[ChartExtensionStoreRecord]: ...

    def put_extension_record(
        self,
        store_key: str,
        symbol: str,
        sort_key: int,
        payload: dict[str, Any],
    ) -> ChartExtensionStoreRecord: ...

    def update_extension_record(
        self,
        record_id: int,
        sort_key: int,
        payload: dict[str, Any],
    ) -> None: ...

    def delete_extension_record(self, record_id: int) -> None: ...

    def ensure_extension_state(
        self,
        name: str,
        params: dict[str, Any],
    ) -> None: ...

    def remove_extension_state(self, name: str) -> None: ...

    def remove_series_visibility(
        self,
        extension_name: str,
        series_key: str,
    ) -> None: ...


class ChartExtensionStoreHandler(Protocol):

    def load_for_symbol(self, symbol: str) -> None: ...

    def apply(self, mutation: ChartExtensionMutation) -> None: ...

    def prepare_active_extensions(self) -> None: ...

    def params_for(
        self,
        extension_name: str,
        base_params: dict[str, Any],
    ) -> dict[str, Any]: ...
