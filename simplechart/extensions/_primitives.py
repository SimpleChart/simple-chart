"""Render primitives returned by chart extensions."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


RENDER_CHART: str = "chart"


@dataclass
class SeriesRender:
    key: str
    values: np.ndarray
    label: str
    color: str
    line_width: float
    line_style: str = "solid"
    render_target: str = RENDER_CHART
    visible: bool = True
    # Reference lines (e.g. RSI overbought/oversold) are drawn but kept out of
    # the legend. Set explicitly by the extension rather than inferred from key.
    reference: bool = False


@dataclass
class HorizontalSegmentRender:
    key: str
    x_start: float
    x_end: float
    y_value: float
    label: str
    color: str
    line_width: float
    line_style: str = "solid"
    render_target: str = RENDER_CHART
    visible: bool = True
    reference: bool = False


@dataclass
class VerticalLineRender:
    key: str
    x_index: float
    label: str
    color: str
    line_width: float
    line_style: str = "solid"
    render_target: str = RENDER_CHART
    visible: bool = True


@dataclass
class HorizontalLineRender:
    key: str
    y_value: float
    label: str
    color: str
    line_width: float
    line_style: str = "solid"
    render_target: str = RENDER_CHART
    visible: bool = True


@dataclass
class PolylineRender:
    """
    A connected path through an ordered list of (x_index, y_value) points.

    The chart draws the points as a single open polyline. A two-point path is a
    straight (diagonal) segment; more points form a multi-vertex line. x is a
    bar index (fractional allowed); y is a price-axis value.
    """

    key: str
    points: tuple[tuple[float, float], ...]
    label: str
    color: str
    line_width: float
    line_style: str = "solid"
    render_target: str = RENDER_CHART
    visible: bool = True
    reference: bool = False


@dataclass
class AxisPriceLabelRender:
    key: str
    y_value: float
    text: str
    fill_color: str
    text_color: str
    render_target: str = RENDER_CHART
    visible: bool = True


@dataclass(frozen=True)
class ToolIconLine:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class ToolIconSpec:
    lines: tuple[ToolIconLine, ...]
    color: str = "#555555"
    line_width: int = 2


@dataclass
class MarkerRender:
    """
    Text marker anchored to a bar/price coordinate on the main price chart.

    Markers intentionally do not accept a render_target. Panel extensions
    should use line/segment render primitives inside their own panel.
    """

    key: str
    x_index: float
    y_value: float
    text: str
    color: str
    font_size: int = 14
    z: int = 20
    visible: bool = True
    # Fraction of the text's bounding box that maps to (x_index, y_value):
    # (0.5, 0.5) centers the glyph on the point; the default sits it just above,
    # which suits labels that annotate a bar from overhead.
    anchor: tuple[float, float] = (0.5, 0.72)
    # Background drawn behind the text; None leaves the text unboxed.
    fill_color: str | None = None


@dataclass
class FillBetweenRender:
    """Shade between two bar-aligned value arrays without a legend entry.

    Color at index i applies from bar i-1 to i. None or a NaN endpoint
    leaves that stretch empty. Opacity ranges from 0 (clear) to 1 (opaque).
    """

    key: str
    first: np.ndarray
    second: np.ndarray
    color: str | Sequence[str | None] | np.ndarray
    opacity: float
    render_target: str = RENDER_CHART
    visible: bool = True


class _RenderPrimitive(Protocol):
    key: str
    visible: bool


@dataclass
class ChartExtensionRender:
    series: list[SeriesRender] = field(default_factory=list)
    segments: list[HorizontalSegmentRender] = field(default_factory=list)
    vertical_lines: list[VerticalLineRender] = field(default_factory=list)
    horizontal_lines: list[HorizontalLineRender] = field(default_factory=list)
    polylines: list[PolylineRender] = field(default_factory=list)
    axis_price_labels: list[AxisPriceLabelRender] = field(default_factory=list)
    markers: list[MarkerRender] = field(default_factory=list)
    # Newest timestamp (UTC ms) of content omitted because older history is
    # still loading; the chart re-renders once loaded history reaches it.
    pending_history_start_ms: int | None = None
    # Short text the chart shows in its status bar, e.g. why content is not
    # drawn on this chart. None when there is nothing to say.
    notice: str | None = None
    fills: list[FillBetweenRender] = field(default_factory=list)

    def iter_primitives(self) -> Iterator[_RenderPrimitive]:
        """Yield the current render items in chart draw order."""
        yield from self.series
        yield from self.segments
        yield from self.vertical_lines
        yield from self.horizontal_lines
        yield from self.polylines
        yield from self.axis_price_labels
        yield from self.markers
        yield from self.fills
