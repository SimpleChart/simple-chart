from collections.abc import Iterator
from math import ceil, floor
from typing import Protocol, cast

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath
from PyQt6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget

from chart._items import YScale
from simplechart.api import FillBetweenRender

# Limit Qt's raster work on paths with many disjoint subpaths. A contiguous
# run always stays whole, so this never introduces a seam.
_RUNS_PER_PATH = 96


class _FillViewBoxLike(Protocol):
    sigRangeChanged: object
    x_indexed: bool
    yscale: YScale

    def viewRect(self) -> QRectF: ...


class FillBetweenItem(QGraphicsItem):
    def __init__(
        self, viewbox: _FillViewBoxLike, fill: FillBetweenRender, times: np.ndarray | None,
    ) -> None:
        super().__init__()
        self._viewbox = viewbox
        self._bounds = QRectF()
        self._fill: FillBetweenRender | None = None
        self._times: np.ndarray | None = None
        self._cache_key: tuple[int, int, bool, str, float] | None = None
        self._paths: list[tuple[QColor, QPainterPath]] = []
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.set_fill(fill, times)
        viewbox.sigRangeChanged.connect(self._view_changed)  # type: ignore[attr-defined]
        self._view_changed()

    def disconnect_view(self) -> None:
        try:
            self._viewbox.sigRangeChanged.disconnect(self._view_changed)  # type: ignore[attr-defined]
        except (TypeError, RuntimeError):
            pass

    def set_fill(self, fill: FillBetweenRender, times: np.ndarray | None) -> None:
        count = len(times) if times is not None else len(fill.first)
        for values in (fill.first, fill.second):
            array = np.asarray(values)
            if array.shape != (count,):
                raise ValueError("Fill endpoints must have one value per bar")
            if array.dtype.kind not in "biuf":
                # Paint converts the visible slice to float. Check the entire
                # input here, including slices outside the current viewport.
                np.asarray(values, dtype=float)
        if not 0 <= fill.opacity <= 1:
            raise ValueError("Fill opacity must be between 0 and 1")
        colors: set[str | None]
        if isinstance(fill.color, str):
            colors = {fill.color}
        else:
            if len(fill.color) != count:
                raise ValueError("Fill colors must have one entry per bar")
            colors = set(fill.color)
        for color in colors:
            if color is not None:
                if not isinstance(color, str):
                    raise TypeError("Fill colors must be strings or None")
                brush = pg.mkColor(color)
                brush.setAlphaF(brush.alphaF() * fill.opacity)

        self._fill = fill
        self._times = times
        self._cache_key = None
        self._paths = []
        self.update()

    def setVisible(self, visible: bool) -> None:
        # Key visibility and the extension's own visibility must both allow it.
        super().setVisible(visible and self._fill is not None and self._fill.visible)

    def _view_changed(self) -> None:
        # The ViewBox clips the item. Use the same bounds for scene culling,
        # independent of what is in either value array.
        bounds = self._viewbox.viewRect()
        if bounds != self._bounds:
            self.prepareGeometryChange()
            self._bounds = bounds
            self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(self._bounds)

    def shape(self) -> QPainterPath:
        return QPainterPath()

    def paint(
        self, painter: QPainter | None, option: QStyleOptionGraphicsItem | None,
        widget: QWidget | None = None,
    ) -> None:
        fill = self._fill
        if painter is None or fill is None or fill.opacity == 0 or len(fill.first) < 2:
            return
        times = None if self._viewbox.x_indexed else self._times
        left, right = self._bounds.left(), self._bounds.right()
        # Take one endpoint beyond the visible bar ordinals on either side.
        if times is None:
            start, stop = ceil(left) - 1, floor(right) + 2
        else:
            start = int(times.searchsorted(left)) - 1
            stop = int(times.searchsorted(right, side="right")) + 1
        start, stop = max(0, start), min(len(fill.first), stop)
        if stop - start < 2:
            return

        scale = self._viewbox.yscale
        cache_key = (start, stop, times is None, scale.scaletype, scale.scalef)
        if cache_key != self._cache_key:
            xs = np.arange(start, stop, dtype=float) if times is None else times[start:stop]
            # Copy slices into float arrays before applying the y-scale transform.
            with np.errstate(divide="ignore", invalid="ignore"):
                first = scale.invxform(np.array(fill.first[start:stop], dtype=float))
                second = scale.invxform(np.array(fill.second[start:stop], dtype=float))
            self._paths = _fill_paths(fill, start, stop, xs, first, second)
            self._cache_key = cache_key

        for color, path in self._paths:
            painter.fillPath(path, color)


def _fill_paths(
    fill: FillBetweenRender,
    start: int,
    stop: int,
    xs: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> list[tuple[QColor, QPainterPath]]:
    colors = (
        np.full(stop - start - 1, fill.color, dtype=object) if isinstance(fill.color, str)
        else np.asarray(fill.color[start + 1:stop], dtype=object)
    )
    finite = np.isfinite(first) & np.isfinite(second)
    valid = finite[:-1] & finite[1:] & np.not_equal(colors, np.asarray(None, dtype=object))
    joined = valid[:-1] & valid[1:] & (colors[:-1] == colors[1:])
    starts = np.flatnonzero(valid & ~np.r_[False, joined])
    ends = np.flatnonzero(valid & ~np.r_[joined, False]) + 1
    groups: dict[str, list[int]] = {}
    for run, color in enumerate(colors[starts].tolist()):
        groups.setdefault(color, []).append(run)

    # Follow the upper edge forward and the lower edge backward. Insert the
    # intersection where the edges swap, so both lobes meet at a single point.
    above, below = first > second, first < second
    crosses = valid & ((above[:-1] & below[1:]) | (below[:-1] & above[1:]))
    crossings = np.flatnonzero(crosses)
    upper, lower = np.maximum(first, second), np.minimum(first, second)
    if crossings.size:
        before = first[crossings] - second[crossings]
        after = first[crossings + 1] - second[crossings + 1]
        fraction = before / (before - after)
        x = xs[crossings] + (xs[crossings + 1] - xs[crossings]) * fraction
        y = first[crossings] + (first[crossings + 1] - first[crossings]) * fraction
        xs = np.insert(xs.astype(float, copy=False), crossings + 1, x)
        upper = np.insert(upper, crossings + 1, y)
        lower = np.insert(lower, crossings + 1, y)
        offsets = np.cumsum(np.r_[False, crosses])
        starts += offsets[starts]
        ends += offsets[ends]

    paths: list[tuple[QColor, QPainterPath]] = []
    for color, runs in groups.items():
        brush = pg.mkColor(color)
        brush.setAlphaF(brush.alphaF() * fill.opacity)
        paths.extend((brush, path) for path in _run_paths(xs, upper, lower, starts[runs], ends[runs]))
    return paths


def _run_paths(
    xs: np.ndarray, upper: np.ndarray, lower: np.ndarray, starts: np.ndarray, ends: np.ndarray,
) -> Iterator[QPainterPath]:
    if len(starts) == 1:
        section = slice(starts[0], ends[0] + 1)
        x = xs[section]
        yield cast(QPainterPath, pg.arrayToQPath(
            np.concatenate((x, x[::-1])),
            np.concatenate((upper[section], lower[section][::-1])),
            finiteCheck=False,
        ))
        return

    # Pack the vertices of all disjoint runs before passing batches to Qt.
    # Qt closes each polygon automatically when it fills the path.
    lengths = ends - starts + 1
    sizes = 2 * lengths
    offsets = sizes.cumsum()
    position = np.arange(offsets[-1]) - np.repeat(offsets - sizes, sizes)
    length = np.repeat(lengths, sizes)
    forward = position < length
    index = np.repeat(starts, sizes) + np.where(forward, position, 2 * length - 1 - position)
    connect = np.ones(offsets[-1], dtype=np.int32)
    connect[offsets - 1] = 0
    x, y = xs[index], np.where(forward, upper[index], lower[index])
    first = 0
    for last in np.r_[offsets[_RUNS_PER_PATH - 1:-1:_RUNS_PER_PATH], offsets[-1]]:
        vertices = slice(first, int(last))
        yield cast(QPainterPath, pg.arrayToQPath(
            x[vertices], y[vertices], connect[vertices], finiteCheck=False,
        ))
        first = int(last)
