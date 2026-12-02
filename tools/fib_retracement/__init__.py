from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from simplechart.api import (
    ChartEvent,
    ChartExtensionAddMode,
    ChartExtensionConfig,
    ChartExtensionMutation,
    ChartExtensionRender,
    ChoiceParam,
    DragSession,
    DrawingSession,
    DrawingToolResult,
    HitTestResult,
    HorizontalSegmentRender,
    LINE_STYLE_OPTIONS,
    MarkerRender,
    OHLCVSeries,
    ToolIconLine,
    ToolIconSpec,
    register_extension,
    register_store_handler,
    series_arrays,
)
from simplechart.extensions._params import choice_value, float_value
from tools._common import (
    DEFAULT_COLOR,
    DrawingTool,
    age_off_param,
    exact_timestamp_index,
)
from tools.fib_retracement.models import FIB_LEVELS, FibRetracementRecord
from tools.fib_retracement.session_store import (
    FibRetracementStore,
    fib_drawing_key,
)

_ANCHOR_MODE_OPTIONS: list[str] = ["swing_wick", "close"]
_LABEL_POSITION_OPTIONS: list[str] = ["right", "left"]
_DEFAULT_AGE_OFF_DAYS = 2.0
_HIT_X_BUFFER = 0.65
_HANDLE_HIT_Y_FRACTION = 0.004
_LEVEL_PARAM_KEYS: tuple[tuple[float, str], ...] = tuple(
    (level, f"show_{level * 100.0:.1f}".replace(".", "_"))
    for level in FIB_LEVELS
)


class FibonacciRetracementIndicator(DrawingTool):

    def name(self) -> str:
        return "fib_retracement"

    def history_lookback_days(self, params: dict[str, Any]) -> int | None:
        # Anchors resolve by exact timestamp; an unloaded anchor is not drawn.
        return 0

    def label(self) -> str:
        return "Fibonacci Retracement"

    def default_params(self) -> dict[str, Any]:
        return {
            "drawings": [],
            "anchor_price_mode": ChoiceParam("swing_wick", _ANCHOR_MODE_OPTIONS),
            "color": DEFAULT_COLOR,
            "line_width": 1.0,
            "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS),
            "persist_across_sessions": False,
            "age_off_days": age_off_param(_DEFAULT_AGE_OFF_DAYS),
            "show_price_labels": False,
            "label_position": ChoiceParam("right", _LABEL_POSITION_OPTIONS),
            "show_anchor_handles": True,
            **{key: True for _, key in _LEVEL_PARAM_KEYS},
        }

    def add_mode(self) -> ChartExtensionAddMode:
        return ChartExtensionAddMode.TOOLBAR

    def toolbar_icon(self) -> ToolIconSpec:
        return ToolIconSpec(lines=tuple(
            ToolIconLine(3, y, 3 + length, y)
            for y, length in ((5, 18), (9, 14), (14, 11), (19, 18))
        ))

    def preserve_ui_state_per_symbol(self) -> bool:
        return False

    def render(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> ChartExtensionRender:
        render = ChartExtensionRender()
        timestamps = series_arrays(series).timestamps_ms
        for drawing in _drawings_for_series(params, series):
            layout = _drawing_layout(series, drawing, timestamps)
            if layout is None:
                continue
            _append_drawing_render(render, drawing, layout, len(series.bars))
        return render

    def start_drawing(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
    ) -> DrawingToolResult:
        if event.bar_index is None or event.timestamp_ms is None:
            return DrawingToolResult()
        return DrawingToolResult(
            session=DrawingSession(
                extension_name=self.name(),
                tool_key="fib_retracement",
                original_params=dict(params),
                working_params={
                    "start_index": event.bar_index,
                    "start_timestamp_ms": event.timestamp_ms,
                    "params": _drawing_defaults(params),
                },
            )
        )

    def preview_drawing(
        self,
        series: OHLCVSeries,
        session: DrawingSession,
        event: ChartEvent,
    ) -> ChartExtensionRender | None:
        drawing = _session_drawing(series, session, event)
        if drawing is None:
            return ChartExtensionRender()
        render = ChartExtensionRender()
        timestamps = series_arrays(series).timestamps_ms
        layout = _live_drawing_layout(series, drawing, event, timestamps)
        if layout is None:
            return render
        _append_drawing_render(
            render,
            drawing,
            layout,
            len(series.bars),
            key=_live_preview_key(session),
        )
        return render

    def advance_drawing(
        self,
        series: OHLCVSeries,
        session: DrawingSession,
        event: ChartEvent,
    ) -> DrawingToolResult:
        drawing = _session_drawing(series, session, event)
        if drawing is None:
            return DrawingToolResult(cancel=True, deactivate_tool=True)
        return DrawingToolResult(
            mutation=ChartExtensionMutation(
                extension_name=self.name(),
                operation="add",
                payload={"record": drawing},
            ),
            done=True,
            deactivate_tool=True,
        )

    def cancel_drawing(
        self,
        session: DrawingSession,
    ) -> ChartExtensionMutation | None:
        return None

    def hit_test(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
        visible_keys: set[str],
    ) -> HitTestResult | None:
        timestamps = series_arrays(series).timestamps_ms
        for drawing in _drawings_for_series(params, series):
            key = fib_drawing_key(drawing)
            hit_key = _visible_drawing_key(key, visible_keys)
            if hit_key is None:
                continue
            layout = _drawing_layout(series, drawing, timestamps)
            if layout is None:
                continue
            level_hit_key = _level_hit_key(drawing, key, layout, event, visible_keys)
            if _end_handle_hit(series, layout, event) and (
                level_hit_key is None or level_hit_key == key
            ):
                return HitTestResult(self.name(), hit_key, cursor="drag", priority=20)
            if level_hit_key is not None:
                return HitTestResult(self.name(), level_hit_key, cursor=None, priority=10)
        return None

    def begin_drag(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        hit: HitTestResult,
    ) -> DragSession:
        drawings = _drawings_for_series(params, series)
        handle_key = _drawing_base_key(hit.handle_key)
        return DragSession(
            extension_name=self.name(),
            handle_key=handle_key,
            original_params={"drawings": list(drawings)},
            working_params={"drawings": list(drawings)},
        )

    def drag_to(
        self,
        series: OHLCVSeries,
        session: DragSession,
        event: ChartEvent,
    ) -> ChartExtensionRender | None:
        timestamps = series_arrays(series).timestamps_ms
        updated = _updated_drag_drawing(series, session, event, timestamps)
        if updated is None:
            return None
        session.working_params["drawings"] = [
            updated if fib_drawing_key(drawing) == session.handle_key else drawing
            for drawing in session.working_params["drawings"]
        ]
        render = ChartExtensionRender()
        layout = _live_drawing_layout(series, updated, event, timestamps)
        if layout is not None:
            _append_drawing_render(
                render,
                updated,
                layout,
                len(series.bars),
                key=_drawing_base_key(session.handle_key),
            )
        return render

    def finish_drag(
        self,
        series: OHLCVSeries,
        session: DragSession,
        event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        self.drag_to(series, session, event)
        drawing = fib_drawing_for_key(
            session.working_params["drawings"],
            session.handle_key,
        )
        if drawing is None:
            return None
        return ChartExtensionMutation(
            extension_name=self.name(),
            operation="update",
            payload={"record": drawing},
        )

    def cancel_drag(self, session: DragSession) -> ChartExtensionMutation | None:
        # Dragging only produces preview renders; the store is untouched, so a
        # cancel needs no mutation — the controller re-renders from store state.
        return None

    def config_for_series(
        self,
        series_key: str,
        params: dict[str, Any],
    ) -> ChartExtensionConfig | None:
        drawing = fib_drawing_for_key(params.get("drawings", []), series_key)
        if drawing is None:
            return None
        return ChartExtensionConfig(
            label="Fibonacci Retracement",
            params={
                "anchor_price_mode": ChoiceParam(drawing.anchor_price_mode, _ANCHOR_MODE_OPTIONS),
                "color": drawing.color,
                "line_width": drawing.line_width,
                "line_style": ChoiceParam(drawing.line_style, LINE_STYLE_OPTIONS),
                "persist_across_sessions": drawing.persist_across_sessions,
                "age_off_days": age_off_param(drawing.age_off_days),
                "label_position": ChoiceParam(drawing.label_position, _LABEL_POSITION_OPTIONS),
                "show_price_labels": drawing.show_price_labels,
                "show_anchor_handles": drawing.show_anchor_handles,
                **{key: level in drawing.visible_levels for level, key in _LEVEL_PARAM_KEYS},
            },
        )

    def apply_config_to_series(
        self,
        series_key: str,
        params: dict[str, Any],
        edited_params: dict[str, Any],
        y_range: tuple[float, float] | None = None,
    ) -> ChartExtensionMutation | None:
        drawing = fib_drawing_for_key(params.get("drawings", []), series_key)
        if drawing is None:
            return None
        return ChartExtensionMutation(
            extension_name=self.name(),
            operation="update",
            payload={"record": _configured_drawing(drawing, edited_params)},
        )

    def remove_series(
        self,
        series_key: str,
        params: dict[str, Any],
    ) -> ChartExtensionMutation | None:
        drawing = fib_drawing_for_key(params.get("drawings", []), series_key)
        if drawing is None:
            return None
        return ChartExtensionMutation(
            extension_name=self.name(),
            operation="delete",
            payload={"record": drawing},
        )


@dataclass(frozen=True, slots=True)
class _DrawingLayout:
    start_index: int
    end_index: float
    start_price: float
    end_price: float


def fib_drawing_for_key(
    drawings: list[FibRetracementRecord],
    series_key: str,
) -> FibRetracementRecord | None:
    if series_key.startswith("fib_retracement_ref_ts_"):
        suffix = series_key.removeprefix("fib_retracement_ref_ts_")
        suffix = suffix.split("_ref_", 1)[0]
        start_ts, end_ts = [int(value) for value in suffix.split("_", 1)]
        return next(
            (
                drawing for drawing in drawings
                if drawing.start_timestamp_ms == start_ts
                and drawing.end_timestamp_ms == end_ts
            ),
            None,
        )
    if series_key.startswith("fib_retracement_ref_"):
        suffix = series_key.removeprefix("fib_retracement_ref_")
        drawing_id = int(suffix.split("_ref_", 1)[0])
        return next((drawing for drawing in drawings if drawing.drawing_id == drawing_id), None)
    return None


def _visible_drawing_key(
    drawing_key: str,
    visible_keys: set[str],
) -> str | None:
    if drawing_key in visible_keys:
        return drawing_key
    prefix = f"{drawing_key}_ref_"
    return next((key for key in visible_keys if key.startswith(prefix)), None)


def _live_preview_key(session: DrawingSession) -> str:
    return f"fib_retracement_preview_{session.tool_key}"


def _drawing_base_key(series_key: str) -> str:
    if series_key.startswith("fib_retracement_ref_ts_"):
        suffix = series_key.removeprefix("fib_retracement_ref_ts_")
        start_end = suffix.split("_ref_", 1)[0]
        return f"fib_retracement_ref_ts_{start_end}"
    if series_key.startswith("fib_retracement_ref_"):
        suffix = series_key.removeprefix("fib_retracement_ref_")
        drawing_id = suffix.split("_ref_", 1)[0]
        return f"fib_retracement_ref_{drawing_id}"
    return series_key


def _drawing_defaults(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "anchor_price_mode": choice_value(params.get("anchor_price_mode", "swing_wick")),
        "color": str(params.get("color", DEFAULT_COLOR)),
        "line_width": float(params.get("line_width", 1.0)),
        "line_style": choice_value(params.get("line_style", "solid")),
        "persist_across_sessions": bool(params.get("persist_across_sessions", False)),
        "age_off_days": float_value(params.get("age_off_days", _DEFAULT_AGE_OFF_DAYS)),
        "show_price_labels": bool(params.get("show_price_labels", False)),
        "label_position": choice_value(params.get("label_position", "right")),
        "show_anchor_handles": bool(params.get("show_anchor_handles", True)),
        "visible_levels": _visible_levels_from_params(params),
    }


def _session_drawing(
    series: OHLCVSeries,
    session: DrawingSession,
    event: ChartEvent,
) -> FibRetracementRecord | None:
    start_index = int(session.working_params["start_index"])
    if event.bar_index is None or event.timestamp_ms is None:
        return None
    if event.bar_index <= start_index:
        return None
    defaults: dict[str, Any] = session.working_params["params"]
    return FibRetracementRecord(
        symbol=series.symbol,
        timeframe=series.timeframe.value,
        start_timestamp_ms=int(session.working_params["start_timestamp_ms"]),
        end_timestamp_ms=event.timestamp_ms,
        direction=_direction_for_event(series, start_index, event),
        anchor_price_mode=str(defaults["anchor_price_mode"]),
        color=str(defaults["color"]),
        line_width=float(defaults["line_width"]),
        line_style=str(defaults["line_style"]),
        persist_across_sessions=bool(defaults["persist_across_sessions"]),
        age_off_days=float(defaults["age_off_days"]),
        show_price_labels=bool(defaults["show_price_labels"]),
        label_position=str(defaults["label_position"]),
        show_anchor_handles=bool(defaults["show_anchor_handles"]),
        visible_levels=defaults["visible_levels"],
    )


def _append_drawing_render(
    render: ChartExtensionRender,
    drawing: FibRetracementRecord,
    layout: _DrawingLayout,
    bar_count: int,
    *,
    key: str | None = None,
) -> None:
    if key is None:
        key = fib_drawing_key(drawing)
    x_end = float(max(layout.end_index, bar_count - 1))
    label_index = _label_index(drawing, layout, bar_count)
    for level in FIB_LEVELS:
        if level not in drawing.visible_levels:
            continue
        level_key = _level_render_key(key, level)
        price = _level_price(layout, level)
        render.segments.append(
            HorizontalSegmentRender(
                key=level_key,
                x_start=float(layout.start_index),
                x_end=x_end,
                y_value=price,
                label="Fibonacci Retracement",
                color=drawing.color,
                line_width=drawing.line_width,
                line_style=drawing.line_style,
                # A fib retracement is managed entirely on-chart (drag handles,
                # right-click configure/remove); no level belongs in the legend.
                reference=True,
            )
        )
        render.markers.append(
            MarkerRender(
                key=f"{level_key}_label",
                x_index=label_index,
                y_value=price,
                text=_level_label(level, price, drawing.show_price_labels),
                color=drawing.color,
                font_size=9,
            )
        )
    if drawing.show_anchor_handles:
        render.markers.append(
            MarkerRender(
                key=f"{key}_start_handle",
                x_index=layout.start_index,
                y_value=layout.start_price,
                text="S",
                color=drawing.color,
                font_size=8,
            )
        )
        render.markers.append(
            MarkerRender(
                key=f"{key}_end_handle",
                x_index=round(layout.end_index),
                y_value=layout.end_price,
                text="E",
                color=drawing.color,
                font_size=8,
            )
        )


def _drawings_for_series(
    params: dict[str, Any],
    series: OHLCVSeries,
) -> list[FibRetracementRecord]:
    return [
        drawing for drawing in params.get("drawings", [])
        if drawing.symbol == series.symbol
        and drawing.timeframe == series.timeframe.value
    ]


def _drawing_layout(
    series: OHLCVSeries,
    drawing: FibRetracementRecord,
    timestamps: np.ndarray,
) -> _DrawingLayout | None:
    start_index = exact_timestamp_index(drawing.start_timestamp_ms, timestamps)
    end_index = exact_timestamp_index(drawing.end_timestamp_ms, timestamps)
    if start_index is None or end_index is None:
        return None
    start_bar = series.bars[start_index]
    end_bar = series.bars[end_index]
    if drawing.anchor_price_mode == "close":
        return _DrawingLayout(start_index, end_index, float(start_bar.close), float(end_bar.close))
    if drawing.direction == "up":
        return _DrawingLayout(start_index, float(end_index), float(start_bar.low), float(end_bar.high))
    return _DrawingLayout(start_index, float(end_index), float(start_bar.high), float(end_bar.low))


def _live_drawing_layout(
    series: OHLCVSeries,
    drawing: FibRetracementRecord,
    event: ChartEvent,
    timestamps: np.ndarray,
) -> _DrawingLayout | None:
    start_index = exact_timestamp_index(drawing.start_timestamp_ms, timestamps)
    if start_index is None:
        return None
    start_bar = series.bars[start_index]
    if drawing.anchor_price_mode == "close":
        return _DrawingLayout(start_index, event.x, float(start_bar.close), event.y)
    if drawing.direction == "up":
        return _DrawingLayout(start_index, event.x, float(start_bar.low), event.y)
    return _DrawingLayout(start_index, event.x, float(start_bar.high), event.y)


def _updated_drag_drawing(
    series: OHLCVSeries,
    session: DragSession,
    event: ChartEvent,
    timestamps: np.ndarray,
) -> FibRetracementRecord | None:
    if event.bar_index is None or event.timestamp_ms is None:
        return None
    drawing = fib_drawing_for_key(session.working_params["drawings"], session.handle_key)
    if drawing is None:
        return None
    start_index = exact_timestamp_index(drawing.start_timestamp_ms, timestamps)
    if start_index is None or event.bar_index <= start_index:
        return None
    return replace(
        drawing,
        end_timestamp_ms=event.timestamp_ms,
        direction=_direction_for_event(series, start_index, event),
    )


def _configured_drawing(
    drawing: FibRetracementRecord,
    params: dict[str, Any],
) -> FibRetracementRecord:
    return replace(
        drawing,
        anchor_price_mode=choice_value(params["anchor_price_mode"]),
        color=str(params["color"]),
        line_width=float(params["line_width"]),
        line_style=choice_value(params["line_style"]),
        persist_across_sessions=bool(params["persist_across_sessions"]),
        age_off_days=float_value(params["age_off_days"]),
        show_price_labels=bool(params["show_price_labels"]),
        label_position=choice_value(params["label_position"]),
        show_anchor_handles=bool(params["show_anchor_handles"]),
        visible_levels=_visible_levels_from_params(params),
    )


def _direction_for_event(
    series: OHLCVSeries,
    start_index: int,
    event: ChartEvent,
) -> str:
    start_price = float(series.bars[start_index].close)
    return "up" if event.y >= start_price else "down"


def _level_price(layout: _DrawingLayout, level: float) -> float:
    return layout.end_price + ((layout.start_price - layout.end_price) * level)


def _level_label(level: float, price: float, show_price: bool) -> str:
    percent = f"{level * 100.0:g}%"
    if show_price:
        return f"{percent} {price:.2f}"
    return percent


def _level_key(level: float) -> str:
    return f"{level * 1000.0:.0f}"


def _level_render_key(drawing_key: str, level: float) -> str:
    if level == 0.0:
        return drawing_key
    return f"{drawing_key}_ref_{_level_key(level)}"


def _label_index(
    drawing: FibRetracementRecord,
    layout: _DrawingLayout,
    bar_count: int,
) -> int:
    if drawing.label_position == "left":
        return layout.start_index
    return max(0, bar_count - 1)


def _level_hit_key(
    drawing: FibRetracementRecord,
    drawing_key: str,
    layout: _DrawingLayout,
    event: ChartEvent,
    visible_keys: set[str],
) -> str | None:
    if event.x < min(layout.start_index, layout.end_index) - _HIT_X_BUFFER:
        return None
    low = min(layout.start_price, layout.end_price)
    high = max(layout.start_price, layout.end_price)
    buffer = max(abs(high - low) * 0.015, max(abs(high), 1.0) * 0.0005)
    candidates: list[tuple[float, float, str]] = []
    for level in drawing.visible_levels:
        level_key = _level_render_key(drawing_key, level)
        if level_key not in visible_keys:
            continue
        distance = abs(event.y - _level_price(layout, level))
        if distance <= buffer:
            candidates.append((distance, level, level_key))
    if not candidates:
        return None
    return min(candidates)[2]


def _end_handle_hit(
    series: OHLCVSeries,
    layout: _DrawingLayout,
    event: ChartEvent,
) -> bool:
    if abs(event.x - float(layout.end_index)) > _HIT_X_BUFFER:
        return False
    buffer = max(
        abs(layout.end_price) * _HANDLE_HIT_Y_FRACTION,
        _local_price_range(series, round(layout.end_index)) * 0.4,
    )
    return abs(event.y - layout.end_price) <= buffer


def _local_price_range(series: OHLCVSeries, index: int) -> float:
    start = max(0, index - 5)
    end = min(len(series.bars), index + 6)
    ranges = [
        abs(bar.high - bar.low)
        for bar in series.bars[start:end]
        if abs(bar.high - bar.low) > 0.0
    ]
    return max(ranges) if ranges else 0.0


def _visible_levels_from_params(params: dict[str, Any]) -> tuple[float, ...]:
    return tuple(
        level
        for level, key in _LEVEL_PARAM_KEYS
        if bool(params.get(key, True))
    )


register_extension(FibonacciRetracementIndicator)
register_store_handler(FibRetracementStore)
