import math
from typing import Any, SupportsFloat, cast

import numpy as np

from data.timestamps import ms_to_datetime
from simplechart.extensions._base import (
    ChartExtension,
    ChartExtensionAction,
    ChartExtensionConfig,
    ChartExtensionMutation,
    ChartExtensionRender,
    DrawingSession,
    DrawingToolResult,
    DragSession,
    HitTestResult,
)


def require_type[T](value: object, expected: type[T]) -> T:
    if not issubclass(type(value), expected):
        raise TypeError(f"Expected {expected.__name__} from extension")
    return cast(T, value)


def checked_instance(value: ChartExtension, _name: str) -> ChartExtension:
    if not issubclass(type(value), ChartExtension):
        raise TypeError("Expected a ChartExtension instance")
    return value


def checked_name(value: str, _name: str = "") -> str:
    if str.__len__(require_type(value, str)) == 0:
        raise ValueError("Extension name and label must be non-empty")
    return value


def checked_params(value: dict[str, Any], _name: str = "") -> dict[str, Any]:
    for key in require_type(value, dict):
        require_type(key, str)
    return value


def checked_identity(keys: tuple[str, ...], defaults: dict[str, Any]) -> tuple[str, ...]:
    for key in require_type(keys, tuple):
        if require_type(key, str) not in defaults:
            raise ValueError("Identity parameter is missing from the extension defaults")
    return keys


def _check_owner(value: object, name: str) -> None:
    if str.__str__(require_type(value, str)) != name:
        raise ValueError("Extension result must name the answering extension")


def checked_actions(actions: list[ChartExtensionAction], name: str) -> list[ChartExtensionAction]:
    result = list(actions)
    for action in result:
        require_type(action, ChartExtensionAction)
        _check_owner(action.extension_name, name)
        require_type(action.action_key, str)
        require_type(action.label, str)
    return result


def checked_mutation(
    mutation: ChartExtensionMutation | None, name: str,
) -> ChartExtensionMutation | None:
    if mutation is not None:
        require_type(mutation, ChartExtensionMutation)
        _check_owner(mutation.extension_name, name)
        require_type(mutation.operation, str)
        require_type(mutation.payload, dict)
    return mutation


def checked_config(config: ChartExtensionConfig | None, _name: str) -> ChartExtensionConfig | None:
    if config is not None:
        require_type(config, ChartExtensionConfig)
        require_type(config.label, str)
        checked_params(config.params)
    return config


def checked_render_target(target: str, _name: str) -> str:
    return str.__str__(require_type(target, str))


def checked_hit(hit: HitTestResult | None, name: str) -> tuple[HitTestResult, float] | None:
    if hit is None:
        return None
    require_type(hit, HitTestResult)
    _check_owner(hit.extension_name, name)
    require_type(hit.handle_key, str)
    return hit, _checked_priority(hit.priority)


def _checked_priority(value: object) -> float:
    value_type = type(value)
    # NumPy also lists timedelta64 as a subclass of integer.
    if value_type is np.timedelta64 or not issubclass(
        value_type, (int, float, np.integer, np.floating, np.bool_),
    ):
        raise TypeError("Hit priority must be an integer or float")
    priority = float(cast(SupportsFloat, value))
    if math.isnan(priority):
        raise ValueError("Hit priority must be ordered")
    return priority


def checked_session[T: (DrawingSession, DragSession)](session: T, name: str) -> T:
    _check_owner(session.extension_name, name)
    checked_params(session.original_params)
    checked_params(session.working_params)
    return session


def checked_drag(session: DragSession, name: str) -> DragSession:
    require_type(session, DragSession)
    require_type(session.handle_key, str)
    return checked_session(session, name)


def checked_render(render: ChartExtensionRender, _name: str = "") -> ChartExtensionRender:
    require_type(render, ChartExtensionRender)
    if render.notice is not None:
        require_type(render.notice, str)
    if render.pending_history_start_ms is not None:
        ms_to_datetime(render.pending_history_start_ms)
    return render


def checked_optional_render(
    render: ChartExtensionRender | None, _name: str = "",
) -> ChartExtensionRender | None:
    return None if render is None else checked_render(render)


def checked_drawing(result: DrawingToolResult, name: str) -> DrawingToolResult:
    require_type(result, DrawingToolResult)
    session = result.session
    if session is not None:
        require_type(session, DrawingSession)
        require_type(session.tool_key, str)
        checked_session(session, name)
    return DrawingToolResult(
        session=session,
        render=checked_optional_render(result.render),
        mutation=checked_mutation(result.mutation, name),
        done=bool(result.done),
        cancel=bool(result.cancel),
        deactivate_tool=bool(result.deactivate_tool),
        clear_transient=bool(result.clear_transient),
    )


def checked_truth(value: object, _name: str) -> bool:
    return bool(value)
