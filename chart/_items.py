"""
chart/_items.py

Native pyqtgraph graphics items and y-scale transforms for candlesticks
and volume bars.

Draws directly from contiguous numpy arrays with visible-range slicing,
cached QPictures, and automatic LOD downsampling when zoomed far out —
no pandas DataFrames and no global mutable chart state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, cast, overload

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QLineF, QRectF
from PyQt6.QtGui import QBrush, QPainter, QPen, QPicture
from PyQt6.QtWidgets import QStyleOptionGraphicsItem, QWidget

from chart.styles import ChartColors

_CANDLE_HALF_WIDTH = 0.3
_LOD_THRESHOLD_BARS = 1_500
_LOD_TARGET_BARS = 1_000


class _RectLike(Protocol):
    def left(self) -> float: ...
    def right(self) -> float: ...


class _ScaleViewBoxLike(Protocol):
    yscale: "YScale"

    def viewRect(self) -> _RectLike: ...


@dataclass(frozen=True, slots=True)
class YScale:
    """
    Transform between raw price/value space and pyqtgraph view space.

    xform:    view coordinate -> raw data value
    invxform: raw data value  -> view coordinate
    """

    scaletype: Literal["linear", "log"] = "linear"
    scalef: float = 1.0

    @overload
    def xform(self, y: float) -> float: ...

    @overload
    def xform(self, y: np.ndarray) -> np.ndarray: ...

    def xform(self, y: float | np.ndarray) -> float | np.ndarray:
        if self.scaletype == "log":
            if isinstance(y, np.ndarray):
                return cast(np.ndarray, np.power(10.0, y) * self.scalef)
            return float((10.0 ** y) * self.scalef)
        if isinstance(y, np.ndarray):
            return cast(np.ndarray, y * self.scalef)
        return float(y * self.scalef)

    @overload
    def invxform(self, y: float, verify: bool = False) -> float: ...

    @overload
    def invxform(self, y: np.ndarray, verify: bool = False) -> np.ndarray: ...

    def invxform(self, y: float | np.ndarray, verify: bool = False) -> float | np.ndarray:
        if isinstance(y, np.ndarray):
            scaled = np.asarray(y, dtype=float) / self.scalef
            if self.scaletype == "log":
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.log10(scaled)
            return scaled
        scaled_f = float(y) / self.scalef
        if self.scaletype == "log":
            if scaled_f <= 0.0:
                if verify:
                    return -100.0
                return float("nan")
            return math.log10(scaled_f)
        return scaled_f


def classify_candles(
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    previous_close: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Classify candles into four hollow/filled masks:
      (bull, weak_bull, weak_bear, bear)

    Green means close >= previous close (bar 0 compares against its open unless
    previous_close is given). Hollow means close >= open.
    """
    n = len(opens)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty, empty, empty

    prev = np.empty(n, dtype=float)
    prev[0] = float(opens[0]) if previous_close is None else previous_close
    if n > 1:
        prev[1:] = closes[:-1]

    green = closes >= prev
    hollow = closes >= opens
    return (
        green & hollow,
        green & ~hollow,
        ~green & hollow,
        ~green & ~hollow,
    )


def candle_group_name(
    opens: np.ndarray,
    closes: np.ndarray,
    index: int,
) -> str:
    """Return the 4-state group name ('bull', 'weak_bull', 'weak_bear', 'bear') for one bar."""
    prev = float(opens[0]) if index == 0 else float(closes[index - 1])
    green = float(closes[index]) >= prev
    hollow = float(closes[index]) >= float(opens[index])
    if green and hollow:
        return "bull"
    if green:
        return "weak_bull"
    if hollow:
        return "weak_bear"
    return "bear"


def _downsample_ohlc(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    start: int,
    stop: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate [start:stop] into stride-bar buckets for high-zoom-out rendering."""
    count = stop - start
    n_buckets = (count + stride - 1) // stride
    full = (count // stride) * stride

    xs = np.empty(n_buckets, dtype=float)
    b_open = np.empty(n_buckets, dtype=float)
    b_high = np.empty(n_buckets, dtype=float)
    b_low = np.empty(n_buckets, dtype=float)
    b_close = np.empty(n_buckets, dtype=float)

    full_buckets = full // stride
    if full_buckets > 0:
        sl = slice(start, start + full)
        o2 = opens[sl].reshape(full_buckets, stride)
        h2 = highs[sl].reshape(full_buckets, stride)
        l2 = lows[sl].reshape(full_buckets, stride)
        c2 = closes[sl].reshape(full_buckets, stride)
        xs[:full_buckets] = start + np.arange(full_buckets, dtype=float) * stride + (stride - 1) * 0.5
        b_open[:full_buckets] = o2[:, 0]
        b_high[:full_buckets] = h2.max(axis=1)
        b_low[:full_buckets] = l2.min(axis=1)
        b_close[:full_buckets] = c2[:, -1]

    if full < count:
        rem_start = start + full
        xs[-1] = rem_start + (stop - rem_start - 1) * 0.5
        b_open[-1] = opens[rem_start]
        b_high[-1] = highs[rem_start:stop].max()
        b_low[-1] = lows[rem_start:stop].min()
        b_close[-1] = closes[stop - 1]

    return xs, b_open, b_high, b_low, b_close


def _downsample_volume(
    opens: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    start: int,
    stop: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = stop - start
    n_buckets = (count + stride - 1) // stride
    full = (count // stride) * stride

    xs = np.empty(n_buckets, dtype=float)
    b_open = np.empty(n_buckets, dtype=float)
    b_close = np.empty(n_buckets, dtype=float)
    b_vol = np.empty(n_buckets, dtype=float)

    full_buckets = full // stride
    if full_buckets > 0:
        sl = slice(start, start + full)
        o2 = opens[sl].reshape(full_buckets, stride)
        c2 = closes[sl].reshape(full_buckets, stride)
        v2 = volumes[sl].reshape(full_buckets, stride)
        xs[:full_buckets] = start + np.arange(full_buckets, dtype=float) * stride + (stride - 1) * 0.5
        b_open[:full_buckets] = o2[:, 0]
        b_close[:full_buckets] = c2[:, -1]
        b_vol[:full_buckets] = v2.max(axis=1)

    if full < count:
        rem_start = start + full
        xs[-1] = rem_start + (stop - rem_start - 1) * 0.5
        b_open[-1] = opens[rem_start]
        b_close[-1] = closes[stop - 1]
        b_vol[-1] = volumes[rem_start:stop].max()

    return xs, b_open, b_close, b_vol


def _visible_slice(viewbox: _ScaleViewBoxLike, count: int) -> tuple[int, int]:
    if count == 0:
        return 0, 0
    rect = viewbox.viewRect()
    left = float(rect.left())
    right = float(rect.right())
    start = max(0, math.floor(left) - 1)
    stop = min(count, math.ceil(right) + 2)
    return start, max(start, stop)


def _finite_minmax(arr: np.ndarray) -> tuple[float, float] | None:
    if arr.size == 0:
        return None
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    return float(finite.min()), float(finite.max())


class CandlestickItem(pg.GraphicsObject):  # type: ignore[misc]
    """
    Four-color hollow/filled candlestick renderer backed directly by numpy arrays.

    boundingRect() always spans the full loaded series so Qt always calls paint()
    after arbitrarily large pan/zoom jumps, while paint() slices and caches only
    the visible bar window.
    """

    def __init__(
        self,
        viewbox: _ScaleViewBoxLike,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        colors: ChartColors = ChartColors(),
    ) -> None:
        super().__init__()
        self._viewbox = viewbox
        self.colors: dict[str, str] = {
            "bull_body":        colors.hollow_body,
            "bull_frame":       colors.candle_up,
            "bull_shadow":      colors.candle_up,
            "weak_bull_body":   colors.candle_up,
            "weak_bull_frame":  colors.candle_up,
            "weak_bull_shadow": colors.candle_up,
            "weak_bear_body":   colors.hollow_body,
            "weak_bear_frame":  colors.candle_down,
            "weak_bear_shadow": colors.candle_down,
            "bear_body":        colors.candle_down,
            "bear_frame":       colors.candle_down,
            "bear_shadow":      colors.candle_down,
        }
        self._opens = np.empty(0, dtype=float)
        self._highs = np.empty(0, dtype=float)
        self._lows = np.empty(0, dtype=float)
        self._closes = np.empty(0, dtype=float)
        self._bounds = QRectF()
        self._picture: QPicture | None = None
        self._cache_key: tuple[int, int, int, str, float, tuple[str, ...]] | None = None
        self.update_data(opens, highs, lows, closes)

    @property
    def bar_count(self) -> int:
        return int(len(self._opens))

    def invalidate_cache(self) -> None:
        self._picture = None
        self._cache_key = None
        self._recompute_bounds()
        self.update()

    def update_data(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
    ) -> None:
        self._opens = np.asarray(opens, dtype=float)
        self._highs = np.asarray(highs, dtype=float)
        self._lows = np.asarray(lows, dtype=float)
        self._closes = np.asarray(closes, dtype=float)
        self._picture = None
        self._cache_key = None
        self._recompute_bounds()
        self.update()

    def y_bounds(self, x0: float, x1: float) -> tuple[float, float, int]:
        n = len(self._opens)
        if n == 0:
            return math.nan, math.nan, 0
        start = max(0, math.floor(x0))
        stop = min(n, math.ceil(x1) + 1)
        if stop <= start:
            return math.nan, math.nan, 0
        lo_slice = self._lows[start:stop]
        hi_slice = self._highs[start:stop]
        lo_mm = _finite_minmax(lo_slice)
        hi_mm = _finite_minmax(hi_slice)
        if lo_mm is None or hi_mm is None:
            return math.nan, math.nan, 0
        return lo_mm[0], hi_mm[1], stop - start

    def global_y_bounds(self) -> tuple[float, float] | None:
        lo_mm = _finite_minmax(self._lows)
        hi_mm = _finite_minmax(self._highs)
        if lo_mm is None or hi_mm is None:
            return None
        return lo_mm[0], hi_mm[1]

    def candle_group(self, index: int) -> str:
        return candle_group_name(self._opens, self._closes, index)

    def _recompute_bounds(self) -> None:
        self.prepareGeometryChange()
        n = len(self._opens)
        if n == 0:
            self._bounds = QRectF()
            return
        mm = self.global_y_bounds()
        if mm is None:
            self._bounds = QRectF()
            return
        scale = self._viewbox.yscale
        y0 = scale.invxform(mm[0], verify=True)
        y1 = scale.invxform(mm[1], verify=True)
        if not (math.isfinite(y0) and math.isfinite(y1)):
            self._bounds = QRectF()
            return
        height = max(abs(y1 - y0), 1e-6)
        self._bounds = QRectF(-0.5, min(y0, y1), float(n), height)

    def boundingRect(self) -> QRectF:
        return QRectF(self._bounds)

    def paint(
        self,
        painter: QPainter | None,
        option: QStyleOptionGraphicsItem | None = None,
        widget: QWidget | None = None,
    ) -> None:
        if painter is None or len(self._opens) == 0:
            return
        start, stop = _visible_slice(self._viewbox, len(self._opens))
        if stop <= start:
            return
        visible = stop - start
        stride = max(1, visible // _LOD_TARGET_BARS) if visible > _LOD_THRESHOLD_BARS else 1
        scale = self._viewbox.yscale
        color_sig = (
            self.colors["bull_body"],
            self.colors["bull_frame"],
            self.colors["weak_bull_body"],
            self.colors["weak_bear_body"],
            self.colors["bear_body"],
            self.colors["bear_frame"],
        )
        key = (start, stop, stride, scale.scaletype, scale.scalef, color_sig)
        if self._picture is None or self._cache_key != key:
            self._picture = self._build_picture(start, stop, stride, scale)
            self._cache_key = key
        self._picture.play(painter)

    def _build_picture(
        self,
        start: int,
        stop: int,
        stride: int,
        scale: YScale,
    ) -> QPicture:
        picture = QPicture()
        p = QPainter(picture)
        if stride == 1:
            xs = np.arange(start, stop, dtype=float)
            o_raw = self._opens[start:stop]
            h_raw = self._highs[start:stop]
            l_raw = self._lows[start:stop]
            c_raw = self._closes[start:stop]
            prev_close = None if start == 0 else float(self._closes[start - 1])
            half_w = _CANDLE_HALF_WIDTH
        else:
            xs, o_raw, h_raw, l_raw, c_raw = _downsample_ohlc(
                self._opens, self._highs, self._lows, self._closes, start, stop, stride,
            )
            prev_close = None
            half_w = _CANDLE_HALF_WIDTH * stride

        bull, weak_bull, weak_bear, bear = classify_candles(
            o_raw, c_raw, previous_close=prev_close,
        )
        o_v = scale.invxform(o_raw)
        h_v = scale.invxform(h_raw)
        l_v = scale.invxform(l_raw)
        c_v = scale.invxform(c_raw)
        finite = np.isfinite(o_v) & np.isfinite(h_v) & np.isfinite(l_v) & np.isfinite(c_v)

        groups: tuple[tuple[str, np.ndarray, bool], ...] = (
            ("bull", bull & finite, True),
            ("weak_bull", weak_bull & finite, False),
            ("weak_bear", weak_bear & finite, True),
            ("bear", bear & finite, False),
        )
        for name, mask, is_hollow in groups:
            indices = np.flatnonzero(mask)
            if not indices.size:
                continue
            shadow_pen: QPen = pg.mkPen(self.colors[f"{name}_shadow"], width=1)
            frame_pen: QPen = pg.mkPen(self.colors[f"{name}_frame"], width=1)
            body_brush: QBrush = pg.mkBrush(self.colors[f"{name}_body"])

            gx = xs[indices].tolist()
            go = o_v[indices].tolist()
            gh = h_v[indices].tolist()
            gl = l_v[indices].tolist()
            gc = c_v[indices].tolist()

            if is_hollow:
                p.setPen(shadow_pen)
                for x, o, h, lo, c in zip(gx, go, gh, gl, gc, strict=True):
                    top = c if c > o else o
                    bot = o if c > o else c
                    if h > top:
                        p.drawLine(QLineF(x, top, x, h))
                    if lo < bot:
                        p.drawLine(QLineF(x, lo, x, bot))
            else:
                p.setPen(shadow_pen)
                for x, lo, h in zip(gx, gl, gh, strict=True):
                    p.drawLine(QLineF(x, lo, x, h))

            p.setPen(frame_pen)
            p.setBrush(body_brush)
            width = half_w * 2.0
            for x, o, c in zip(gx, go, gc, strict=True):
                if o == c:
                    p.drawLine(QLineF(x - half_w, o, x + half_w, o))
                else:
                    bot = o if o < c else c
                    p.drawRect(QRectF(x - half_w, bot, width, abs(c - o)))

        p.end()
        return picture


class VolumeItem(pg.GraphicsObject):  # type: ignore[misc]
    """Two-color volume bar renderer backed directly by numpy arrays."""

    def __init__(
        self,
        viewbox: _ScaleViewBoxLike,
        opens: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        colors: ChartColors = ChartColors(),
    ) -> None:
        super().__init__()
        self._viewbox = viewbox
        self.colors: dict[str, str] = {
            "bull_frame": colors.volume_up,
            "bull_body":  colors.volume_up,
            "bear_frame": colors.volume_down,
            "bear_body":  colors.volume_down,
        }
        self._opens = np.empty(0, dtype=float)
        self._closes = np.empty(0, dtype=float)
        self._volumes = np.empty(0, dtype=float)
        self._bounds = QRectF()
        self._picture: QPicture | None = None
        self._cache_key: tuple[int, int, int, str, float, tuple[str, ...]] | None = None
        self.update_data(opens, closes, volumes)

    @property
    def bar_count(self) -> int:
        return int(len(self._volumes))

    def invalidate_cache(self) -> None:
        self._picture = None
        self._cache_key = None
        self._recompute_bounds()
        self.update()

    def update_data(
        self,
        opens: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
    ) -> None:
        self._opens = np.asarray(opens, dtype=float)
        self._closes = np.asarray(closes, dtype=float)
        self._volumes = np.asarray(volumes, dtype=float)
        self._picture = None
        self._cache_key = None
        self._recompute_bounds()
        self.update()

    def y_bounds(self, x0: float, x1: float) -> tuple[float, float, int]:
        n = len(self._volumes)
        if n == 0:
            return math.nan, math.nan, 0
        start = max(0, math.floor(x0))
        stop = min(n, math.ceil(x1) + 1)
        if stop <= start:
            return math.nan, math.nan, 0
        mm = _finite_minmax(self._volumes[start:stop])
        if mm is None:
            return math.nan, math.nan, 0
        return 0.0, max(mm[1], 1.0), stop - start

    def global_y_bounds(self) -> tuple[float, float] | None:
        mm = _finite_minmax(self._volumes)
        if mm is None:
            return None
        return 0.0, max(mm[1], 1.0)

    def _recompute_bounds(self) -> None:
        self.prepareGeometryChange()
        n = len(self._volumes)
        if n == 0:
            self._bounds = QRectF()
            return
        mm = self.global_y_bounds()
        if mm is None:
            self._bounds = QRectF()
            return
        scale = self._viewbox.yscale
        y1 = scale.invxform(mm[1], verify=True)
        if not math.isfinite(y1):
            self._bounds = QRectF()
            return
        self._bounds = QRectF(-0.5, 0.0, float(n), max(y1, 1e-6))

    def boundingRect(self) -> QRectF:
        return QRectF(self._bounds)

    def paint(
        self,
        painter: QPainter | None,
        option: QStyleOptionGraphicsItem | None = None,
        widget: QWidget | None = None,
    ) -> None:
        if painter is None or len(self._volumes) == 0:
            return
        start, stop = _visible_slice(self._viewbox, len(self._volumes))
        if stop <= start:
            return
        visible = stop - start
        stride = max(1, visible // _LOD_TARGET_BARS) if visible > _LOD_THRESHOLD_BARS else 1
        scale = self._viewbox.yscale
        color_sig = (
            self.colors["bull_frame"],
            self.colors["bull_body"],
            self.colors["bear_frame"],
            self.colors["bear_body"],
        )
        key = (start, stop, stride, scale.scaletype, scale.scalef, color_sig)
        if self._picture is None or self._cache_key != key:
            self._picture = self._build_picture(start, stop, stride, scale)
            self._cache_key = key
        self._picture.play(painter)

    def _build_picture(
        self,
        start: int,
        stop: int,
        stride: int,
        scale: YScale,
    ) -> QPicture:
        picture = QPicture()
        p = QPainter(picture)
        if stride == 1:
            xs = np.arange(start, stop, dtype=float)
            o_raw = self._opens[start:stop]
            c_raw = self._closes[start:stop]
            v_raw = self._volumes[start:stop]
            half_w = _CANDLE_HALF_WIDTH
        else:
            xs, o_raw, c_raw, v_raw = _downsample_volume(
                self._opens, self._closes, self._volumes, start, stop, stride,
            )
            half_w = _CANDLE_HALF_WIDTH * stride

        v_v = scale.invxform(v_raw)
        finite = np.isfinite(v_v) & (v_v > 0.0)
        bull = (c_raw >= o_raw) & finite
        bear = (c_raw < o_raw) & finite
        width = half_w * 2.0

        for name, mask in (("bull", bull), ("bear", bear)):
            indices = np.flatnonzero(mask)
            if not indices.size:
                continue
            p.setPen(pg.mkPen(self.colors[f"{name}_frame"], width=1))
            p.setBrush(pg.mkBrush(self.colors[f"{name}_body"]))
            for x, h in zip(xs[indices].tolist(), v_v[indices].tolist(), strict=True):
                p.drawRect(QRectF(x - half_w, 0.0, width, h))

        p.end()
        return picture
