from collections.abc import Sequence

import numpy as np

from tools._common import timestamp_to_index
from tools._polyline import PolylineTool
from tools.trend_line.measure import measurement_text
from tools.trend_line.session_store import TrendLineStore
from simplechart.api import (
    ChartEvent,
    MarkerRender,
    OHLCVSeries,
    ToolIconLine,
    ToolIconSpec,
    register_extension,
    register_store_handler,
)

_DEFAULT_AGE_OFF_DAYS = 365.0
_MEASURE_FILL = "#3b3e45"
_MEASURE_TEXT = "#d1d4dc"
_MEASURE_SUFFIX = "__measure"


class TrendLineTool(PolylineTool):

    def name(self) -> str:
        return "trend_line"

    def label(self) -> str:
        return "Trend Line"

    def key_prefix(self) -> str:
        return "trend_line"

    def max_vertices(self) -> int:
        return 2

    def default_age_off_days(self) -> float:
        return _DEFAULT_AGE_OFF_DAYS

    def toolbar_icon(self) -> ToolIconSpec:
        return ToolIconSpec(lines=(ToolIconLine(4, 19, 20, 5),))

    def _measurement_marker(
        self,
        series: OHLCVSeries,
        timestamps: np.ndarray,
        key: str,
        vertices: Sequence[tuple[int, float]],
        event: ChartEvent,
    ) -> MarkerRender | None:
        if len(vertices) < 2:
            return None
        first, second = vertices[0], vertices[1]
        return MarkerRender(
            key=f"{key}{_MEASURE_SUFFIX}",
            x_index=timestamp_to_index(first[0], timestamps),
            y_value=first[1],
            text=measurement_text(
                series, timestamps, first, second, event.pixel_size_x, event.pixel_size_y,
            ),
            color=_MEASURE_TEXT,
            font_size=9,
            # Bottom-right corner just above-left of the first point.
            anchor=(1.08, 1.08),
            fill_color=_MEASURE_FILL,
        )


register_extension(TrendLineTool)
register_store_handler(TrendLineStore)
