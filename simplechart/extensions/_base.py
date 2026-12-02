"""
simplechart/extensions/_base.py

Abstract base class for all chart extensions (indicators and tools), plus
legacy compute-to-render conversion. Re-exports parameter, render primitive,
and event/session types from their focused internal modules.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from data.models import OHLCVSeries
from simplechart.extensions._events import (
    ChartEvent as ChartEvent,
    ChartExtensionAction as ChartExtensionAction,
    ChartExtensionAddMode as ChartExtensionAddMode,
    ChartExtensionConfig as ChartExtensionConfig,
    ChartExtensionMutation as ChartExtensionMutation,
    ChartExtensionStoreContext as ChartExtensionStoreContext,
    ChartExtensionStoreHandler as ChartExtensionStoreHandler,
    DragSession as DragSession,
    DrawingSession as DrawingSession,
    DrawingToolResult as DrawingToolResult,
    HitTestResult as HitTestResult,
)
from simplechart.extensions._params import (
    LINE_STYLE_OPTIONS as LINE_STYLE_OPTIONS,
    ChoiceParam as ChoiceParam,
    FloatParam as FloatParam,
    choice_value,
)
from simplechart.extensions._period import PeriodUnit, PeriodView, build_period_view
from simplechart.extensions._primitives import (
    RENDER_CHART as RENDER_CHART,
    AxisPriceLabelRender as AxisPriceLabelRender,
    ChartExtensionRender as ChartExtensionRender,
    FillBetweenRender as FillBetweenRender,
    HorizontalLineRender as HorizontalLineRender,
    HorizontalSegmentRender as HorizontalSegmentRender,
    MarkerRender as MarkerRender,
    PolylineRender as PolylineRender,
    SeriesRender as SeriesRender,
    ToolIconLine as ToolIconLine,
    ToolIconSpec as ToolIconSpec,
    VerticalLineRender as VerticalLineRender,
    _RenderPrimitive as _RenderPrimitive,
)


class ChartExtension(ABC):
    """
    Base class for every indicator and tool.

    Extensions are stateless. All per-use state — configured parameters, drawn
    records, in-progress drags — flows through method arguments (`params`, the
    `ChartEvent`/`DragSession`/`DrawingSession` objects) and the extension's
    `DrawingStore`, never through instance attributes. The framework constructs,
    discards, and may share instances freely, so any instance-held state would
    bleed across drawings, symbols, and timeframes.
    """

    @abstractmethod
    def name(self) -> str:
        """Unique machine-readable identifier used as registry key and series prefix."""

    @abstractmethod
    def label(self) -> str:
        """Human-readable display name shown in the legend and config dialog."""

    @abstractmethod
    def default_params(self) -> dict[str, Any]:
        """Return the default parameter set for this extension."""

    def identity_params(self) -> tuple[str, ...]:
        """Name the settings that distinguish dialog-added instances of this extension."""
        return ()

    @abstractmethod
    def compute(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """
        Compute plot series from bar data and return named bar-aligned arrays.

        Each key is a unique, stable series name; if a key changes between
        calls, the chart creates a new plot line instead of updating the
        existing one. Each value is a NumPy array the same length as
        series.bars, aligned to the bar timestamps, using np.nan where the
        indicator has no value.
        """

    def render(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> ChartExtensionRender:
        result = self.compute(series, params)
        return render_from_legacy(self, params, result)

    def context_actions(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
    ) -> list[ChartExtensionAction]:
        return []

    def apply_action(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        action_key: str,
        event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        return None

    def hit_test(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
        visible_keys: set[str],
    ) -> HitTestResult | None:
        return None

    def begin_drag(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        hit: HitTestResult,
    ) -> DragSession:
        return DragSession(
            extension_name=hit.extension_name,
            handle_key=hit.handle_key,
            original_params=dict(params),
            working_params=dict(params),
        )

    def drag_to(
        self,
        series: OHLCVSeries,
        session: DragSession,
        event: ChartEvent,
    ) -> ChartExtensionRender | None:
        return None

    def finish_drag(
        self,
        series: OHLCVSeries,
        session: DragSession,
        event: ChartEvent,
    ) -> ChartExtensionMutation | None:
        return None

    def cancel_drag(
        self,
        session: DragSession,
    ) -> ChartExtensionMutation | None:
        return None

    def start_drawing(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
    ) -> DrawingToolResult:
        return DrawingToolResult()

    def preview_drawing(
        self,
        series: OHLCVSeries,
        session: DrawingSession,
        event: ChartEvent,
    ) -> ChartExtensionRender | None:
        return None

    def advance_drawing(
        self,
        series: OHLCVSeries,
        session: DrawingSession,
        event: ChartEvent,
    ) -> DrawingToolResult:
        return DrawingToolResult(session=session)

    def cancel_drawing(
        self,
        session: DrawingSession,
    ) -> ChartExtensionMutation | None:
        return None

    def commit_drawing(
        self,
        series: OHLCVSeries,
        session: DrawingSession,
    ) -> DrawingToolResult:
        """Finish a multi-point drawing in progress (e.g. Enter). Default cancels."""
        return DrawingToolResult(cancel=True, deactivate_tool=True)

    def add_mode(self) -> ChartExtensionAddMode:
        return ChartExtensionAddMode.DIALOG

    def toolbar_icon(self) -> ToolIconSpec | None:
        return None

    def preserve_ui_state_per_symbol(self) -> bool:
        return True

    def period_unit(self) -> PeriodUnit:
        """Choose chart bars (the default) or trading days for the period setting."""
        return PeriodUnit.BARS

    def period_view(self, series: OHLCVSeries, params: dict[str, Any]) -> PeriodView:
        """Build the read-only inputs for a formula using this extension's period unit."""
        return build_period_view(
            _resolve_period_unit(self),
            series,
            params.get("_daily_bars") or [],
            params.get("_daily_reference_start"),
        )

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        """Return prior periods needed for a partial load, or None to use history_lookback_days."""
        return None

    def legend_label(self, series_key: str, params: dict[str, Any]) -> str:
        """Label a compute series in the default renderer. Defaults to its series key."""
        return series_key

    def history_lookback_days(self, params: dict[str, Any]) -> int | None:
        """
        Trading days of bars this extension needs before the first visible bar
        for its output there to be exact.

        While older history is still loading, the extension is rendered once
        loaded bars cover this lookback, and the first chart fetch is sized to
        cover the longest lookback on the chart (within a cap). None (the
        default) means output may depend on any older bar: the extension is not
        rendered or hit-tested until the full history window arrives. Return 0
        when output on a truncated series is exact. Extensions with
        timestamp-anchored content may return 0, omit anchors older than the
        first loaded bar while params["_history_complete"] is False, and report
        them through ChartExtensionRender.pending_history_start_ms so the chart
        loads older history until it reaches them.
        """
        return None

    def toggles_series_independently(
        self,
        series_key: str,
        params: dict[str, Any],
    ) -> bool:
        return False

    def config_for_series(
        self,
        series_key: str,
        params: dict[str, Any],
    ) -> ChartExtensionConfig | None:
        return None

    def apply_config_to_series(
        self,
        series_key: str,
        params: dict[str, Any],
        edited_params: dict[str, Any],
        y_range: tuple[float, float] | None = None,
    ) -> ChartExtensionMutation | None:
        return None

    def remove_series(
        self,
        series_key: str,
        params: dict[str, Any],
    ) -> ChartExtensionMutation | None:
        return None

    def render_target(self) -> str:
        """
        Return RENDER_CHART (the default) to draw on the price chart sharing
        its time and price axes, or a short lowercase string naming a dedicated
        panel below the chart that shares only the x (time) axis. Two instances
        returning the same string share one panel.
        """
        return RENDER_CHART


def _resolve_period_unit(extension: ChartExtension) -> PeriodUnit:
    unit = extension.period_unit()
    if type(unit) is not PeriodUnit:
        raise TypeError("period_unit must return a PeriodUnit")
    return unit


def render_from_legacy(
    extension: ChartExtension,
    params: dict[str, Any],
    result: dict[str, np.ndarray],
) -> ChartExtensionRender:
    color: str = str(params.get("color", "#ffffff"))
    line_width: float = float(params.get("line_width", 1.0))
    line_style: str = choice_value(
        params.get("line_style", ChoiceParam("solid", LINE_STYLE_OPTIONS))
    )
    render_target: str = extension.render_target()
    return ChartExtensionRender(
        series=[
            SeriesRender(
                key=key,
                values=values,
                label=extension.legend_label(key, params),
                color="#AAAAAA" if _is_legacy_reference(key) else color,
                line_width=0.8 if _is_legacy_reference(key) else line_width,
                line_style="dash" if _is_legacy_reference(key) else line_style,
                render_target=render_target,
                reference=_is_legacy_reference(key),
            )
            for key, values in result.items()
        ]
    )


def _is_legacy_reference(series_key: str) -> bool:
    return "_ref_" in series_key
