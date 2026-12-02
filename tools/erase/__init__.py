from typing import Any

from simplechart.api import (
    ChartEvent,
    ChartExtensionAddMode,
    ChartExtensionRender,
    DrawingToolResult,
    OHLCVSeries,
    ToolIconLine,
    ToolIconSpec,
    register_extension,
)
from tools._common import DrawingTool


class EraseTool(DrawingTool):
    """
    Toolbar action that wipes the chart's transient drawings.

    Selecting Erase and clicking the chart deletes every active-symbol drawing
    visible on the current timeframe that does not persist across sessions.
    Session-durable drawings are left untouched. The tool owns no records: it
    requests the generic clear capability and the runtime fans it out across
    the stores.
    """

    def name(self) -> str:
        return "erase"

    def history_lookback_days(self, params: dict[str, Any]) -> int | None:
        # Draws nothing itself.
        return 0

    def label(self) -> str:
        return "Erase"

    def default_params(self) -> dict[str, Any]:
        return {}

    def add_mode(self) -> ChartExtensionAddMode:
        return ChartExtensionAddMode.TOOLBAR

    def toolbar_icon(self) -> ToolIconSpec:
        return ToolIconSpec(lines=(
            ToolIconLine(5, 17, 11, 8),
            ToolIconLine(11, 8, 20, 8),
            ToolIconLine(20, 8, 14, 17),
            ToolIconLine(14, 17, 5, 17),
            ToolIconLine(9, 17, 15, 8),
        ))

    def preserve_ui_state_per_symbol(self) -> bool:
        return False

    def render(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
    ) -> ChartExtensionRender:
        return ChartExtensionRender()

    def start_drawing(
        self,
        series: OHLCVSeries,
        params: dict[str, Any],
        event: ChartEvent,
    ) -> DrawingToolResult:
        return DrawingToolResult(clear_transient=True, done=True, deactivate_tool=True)


register_extension(EraseTool)
