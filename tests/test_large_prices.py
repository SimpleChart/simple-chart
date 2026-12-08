from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol, cast

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QNativeGestureEvent, QPointingDevice
from PyQt6.QtWidgets import QApplication, QWidget
from pytestqt.qtbot import QtBot

from app.controller import MainWindow
import tools.horizontal_line  # noqa: F401
from chart._fill_between import FillBetweenItem
from chart._items import CandlestickItem, YScale
from chart.viewport import restore_viewports, snapshot_viewports
from chart.window import ChartWidget
from data.models import Bar, OHLCVSeries, Timeframe
from simplechart.api import (
    AxisPriceLabelRender,
    FillBetweenRender,
    HorizontalLineRender,
    HorizontalSegmentRender,
    MarkerRender,
    PolylineRender,
    SeriesRender,
)
from test_controller_render import render_window as render_window  # noqa: F401
from test_duplicate_line_guard import _render
from test_fill_between import _paint

_PRICE = 15_000_000.0
_FIRST = datetime(2026, 6, 1, 13, 30, tzinfo=UTC)


class _MouseClick(Protocol):
    def __call__(self, widget: QWidget, button: Qt.MouseButton, *, pos: QPoint) -> None: ...


def _mouse_click(qtbot: QtBot, widget: QWidget, button: Qt.MouseButton, *, pos: QPoint) -> None:
    cast(_MouseClick, qtbot.mouseClick)(widget, button, pos=pos)


def _large_series(count: int = 40, price: float = _PRICE) -> OHLCVSeries:
    bars = [
        Bar(
            timestamp=_FIRST + timedelta(minutes=5 * i),
            open=price,
            high=price + 200_000.0,
            low=price - 200_000.0,
            close=price,
            volume=1_000,
        )
        for i in range(count)
    ]
    return OHLCVSeries("BTC-JPY", Timeframe.MIN5, bars)


def _chart_with_series(qtbot: QtBot, series: OHLCVSeries) -> ChartWidget:
    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    chart.resize(1000, 700)
    chart.show()
    qtbot.waitExposed(chart)
    chart.plot_manager.draw_candles(series)
    chart.plot_manager.draw_volume(series)
    chart.plot_manager.refresh()
    QApplication.processEvents()
    return chart


def _candle_scene_y(chart: ChartWidget, bar_index: int = 20) -> float:
    pm = chart.plot_manager
    candle = pm._candle_plot
    assert isinstance(candle, CandlestickItem)
    center_y = float(candle.boundingRect().center().y())
    return float(candle.mapToScene(QPointF(float(bar_index), center_y)).y())


def _place_all_primitives(chart: ChartWidget, count: int, price: float) -> None:
    pm = chart.plot_manager
    values = np.full(count, price, dtype=float)
    pm.draw_primitive(SeriesRender("lp_series", values, "Series", "#ff0000", 1.0))
    pm.draw_primitive(HorizontalSegmentRender("lp_seg", 5.0, 25.0, price, "Seg", "#00aa00", 1.0))
    pm.draw_primitive(
        PolylineRender("lp_poly", ((5.0, price), (25.0, price)), "Poly", "#0000ff", 1.0)
    )
    pm.draw_primitive(HorizontalLineRender("lp_hline", price, "HLine", "#ff8800", 1.0))
    pm.draw_primitive(MarkerRender("lp_marker", 20.0, price, "M", "#aa00aa"))
    pm.draw_primitive(AxisPriceLabelRender("lp_tag", price, f"{price:.2f}", "#ffffff", "#333333"))
    pm.draw_primitive(
        FillBetweenRender(
            "lp_fill",
            np.full(count, price + 50_000.0),
            np.full(count, price - 50_000.0),
            "#0088ff",
            0.3,
        )
    )


def _assert_primitive_scene_y(chart: ChartWidget, kind: str, expected_scene_y: float) -> None:
    pm = chart.plot_manager
    vb = pm.price_viewbox()
    if kind == "series":
        item = pm._drawn["lp_series"][SeriesRender].item
        y_view = float(item.getData()[1][20])
        actual_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
    elif kind == "segment":
        item = pm._drawn["lp_seg"][HorizontalSegmentRender].item
        y_view = float(item.getData()[1][0])
        actual_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
    elif kind == "polyline":
        item = pm._drawn["lp_poly"][PolylineRender].item
        y_view = float(item.getData()[1][0])
        actual_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
    elif kind == "hline":
        item = pm._drawn["lp_hline"][HorizontalLineRender].item
        y_view = float(item.value())
        actual_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
    elif kind == "marker":
        item = pm._drawn["lp_marker"][MarkerRender].item
        actual_y = float(vb.mapViewToScene(item.pos()).y())
    elif kind == "axis_tag":
        item = pm._drawn["lp_tag"][AxisPriceLabelRender].item
        actual_y = float(item.pos().y())
    elif kind == "fill":
        item = pm._drawn["lp_fill"][FillBetweenRender].item
        assert isinstance(item, FillBetweenItem)
        _paint(item)
        assert item._paths
        y_view = float(item._paths[0][1].boundingRect().center().y())
        actual_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
    elif kind == "last_price":
        assert pm._last_price_line is not None and pm._last_price_label is not None
        y_view = float(pm._last_price_line.getData()[1][0])
        line_scene_y = float(vb.mapViewToScene(QPointF(20.0, y_view)).y())
        tag_scene_y = float(pm._last_price_label.text_item.pos().y())
        assert line_scene_y == pytest.approx(expected_scene_y, abs=1.5)
        actual_y = tag_scene_y
    else:
        raise AssertionError(f"Unknown kind {kind}")
    assert actual_y == pytest.approx(expected_scene_y, abs=1.5)


@pytest.mark.parametrize(
    "kind",
    ["series", "segment", "polyline", "hline", "marker", "axis_tag", "fill", "last_price"],
)
def test_large_price_primitives_match_candle_position(qtbot: QtBot, kind: str) -> None:
    series = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=_PRICE,
                high=_PRICE + 2_000_000.0,
                low=_PRICE - 2_000_000.0,
                close=_PRICE,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    chart = _chart_with_series(qtbot, series)
    assert chart.plot_manager.price_viewbox().yscale.scalef == 1_000_000.0
    _place_all_primitives(chart, len(series.bars), _PRICE)
    QApplication.processEvents()
    _assert_primitive_scene_y(chart, kind, _candle_scene_y(chart))


@pytest.mark.parametrize(
    "kind",
    ["series", "segment", "polyline", "hline", "marker", "axis_tag", "fill", "last_price"],
)
def test_large_price_primitives_reproject_when_yscale_changes(qtbot: QtBot, kind: str) -> None:
    base_price = 900_000.0
    initial = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=base_price,
                high=base_price + 50_000.0,
                low=base_price - 50_000.0,
                close=base_price,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    chart = _chart_with_series(qtbot, initial)
    vb = chart.plot_manager.price_viewbox()
    assert vb.yscale.scalef == 1.0
    _place_all_primitives(chart, len(initial.bars), base_price)

    crossed = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=base_price,
                high=1_050_000.0,
                low=750_000.0,
                close=base_price,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    with chart.plot_manager.preserving_viewport():
        chart.plot_manager.draw_candles(crossed)
    assert vb.yscale.scalef == 1_000_000.0
    QApplication.processEvents()
    _assert_primitive_scene_y(chart, kind, _candle_scene_y(chart))


def test_snapshot_restore_viewports_keeps_price_range_across_yscale_change(qtbot: QtBot) -> None:
    initial = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=900_000.0,
                high=950_000.0,
                low=850_000.0,
                close=900_000.0,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    chart = _chart_with_series(qtbot, initial)
    price_ax = chart._price_panel.ax
    vb = chart.plot_manager.price_viewbox()
    assert vb.yscale.scalef == 1.0

    before = vb.viewRect()
    before_low = float(vb.yscale.xform(before.top()))
    before_high = float(vb.yscale.xform(before.bottom()))
    before_left = float(before.left())
    before_right = float(before.right())

    snapshot = snapshot_viewports([price_ax])
    crossed = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=900_000.0,
                high=1_200_000.0,
                low=800_000.0,
                close=900_000.0,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    chart.plot_manager.draw_candles(crossed)
    assert vb.yscale.scalef == 1_000_000.0

    restore_viewports(snapshot)
    after = vb.viewRect()
    assert float(after.left()) == pytest.approx(before_left, abs=1e-6)
    assert float(after.right()) == pytest.approx(before_right, abs=1e-6)
    assert float(vb.yscale.xform(after.top())) == pytest.approx(before_low, rel=1e-6)
    assert float(vb.yscale.xform(after.bottom())) == pytest.approx(before_high, rel=1e-6)

    vb.set_yscale(YScale(1.0))
    restore_viewports(snapshot)
    restored_back = vb.viewRect()
    assert float(vb.yscale.xform(restored_back.top())) == pytest.approx(before_low, rel=1e-6)
    assert float(vb.yscale.xform(restored_back.bottom())) == pytest.approx(before_high, rel=1e-6)


def test_large_price_click_and_drag_report_data_price(qtbot: QtBot) -> None:
    series = OHLCVSeries(
        "BTC-JPY",
        Timeframe.MIN5,
        [
            Bar(
                timestamp=_FIRST + timedelta(minutes=5 * i),
                open=_PRICE,
                high=_PRICE + 2_000_000.0,
                low=_PRICE - 2_000_000.0,
                close=_PRICE,
                volume=1_000,
            )
            for i in range(40)
        ],
    )
    chart = _chart_with_series(qtbot, series)
    vb = chart.plot_manager.price_viewbox()
    assert vb.yscale.scalef == 1_000_000.0

    clicked: list[tuple[float, float, float, float]] = []
    drag_starts: list[tuple[float, float, float, float]] = []
    drag_moves: list[tuple[float, float, float, float]] = []
    drag_finishes: list[tuple[float, float, float, float]] = []
    chart.interactions.on_bar_clicked(lambda x, y, px, py: clicked.append((x, y, px, py)))

    def on_drag_start(x: float, y: float, px: float, py: float) -> bool:
        drag_starts.append((x, y, px, py))
        return True

    chart.interactions.on_drag_start(on_drag_start)
    chart.interactions.on_drag_move(lambda x, y, px, py: drag_moves.append((x, y, px, py)))
    chart.interactions.on_drag_finish(lambda x, y, px, py: drag_finishes.append((x, y, px, py)))

    scene_pt = cast(QPointF, vb.mapViewToScene(QPointF(20.0, vb.yscale.invxform(_PRICE))))
    viewport = chart._master.viewport()
    assert viewport is not None
    widget_pt = chart._master.mapFromScene(scene_pt)

    _mouse_click(qtbot, viewport, Qt.MouseButton.LeftButton, pos=widget_pt)
    assert len(clicked) == 1
    assert clicked[0][1] == pytest.approx(_PRICE, rel=1e-2)
    assert clicked[0][3] > 100.0

    # Exercise drag callbacks via viewbox mouseDragEvent.
    local_pt = cast(QPointF, vb.mapFromScene(scene_pt))

    class _SimpleDragEvent:
        def __init__(self, finish: bool) -> None:
            self._finish = finish

        def button(self) -> Qt.MouseButton:
            return Qt.MouseButton.LeftButton

        def modifiers(self) -> Qt.KeyboardModifier:
            return Qt.KeyboardModifier.NoModifier

        def isFinish(self) -> bool:
            return self._finish

        def pos(self) -> QPointF:
            return local_pt

        def lastPos(self) -> QPointF:
            return local_pt

        def buttonDownPos(self, _button: object = None) -> QPointF:
            return local_pt

        def scenePos(self) -> QPointF:
            return scene_pt

        def accept(self) -> None:
            pass

    vb.mouseDragEvent(_SimpleDragEvent(finish=False))
    vb.mouseDragEvent(_SimpleDragEvent(finish=True))
    assert drag_starts and drag_starts[0][1] == pytest.approx(_PRICE, rel=1e-2)
    assert drag_starts[0][3] > 100.0
    assert drag_moves and drag_moves[0][1] == pytest.approx(_PRICE, rel=1e-2)
    assert drag_finishes and drag_finishes[0][1] == pytest.approx(_PRICE, rel=1e-2)


def test_large_price_horizontal_line_tool_places_at_candle(
    render_window: MainWindow,  # noqa: F811
    qtbot: QtBot,
) -> None:
    window = render_window
    window.resize(1000, 700)
    window.show()
    qtbot.waitExposed(window)
    series = OHLCVSeries("SPY", Timeframe.MIN5, _large_series().bars)
    window._single_pane._extension_store.load_for_symbol("SPY")
    _render(window, series)
    QApplication.processEvents()

    pm = window._single_pane._chart.plot_manager
    vb = pm.price_viewbox()
    assert vb.yscale.scalef == 1_000_000.0

    candle_y = _candle_scene_y(window._single_pane._chart)
    scene_pt = vb.mapViewToScene(QPointF(20.0, vb.yscale.invxform(_PRICE)))
    viewport = window._single_pane._chart._master.viewport()
    assert viewport is not None
    widget_pt = window._single_pane._chart._master.mapFromScene(scene_pt)

    window._single_pane._extensions.on_drawing_tool_selected("horizontal_line")
    _mouse_click(qtbot, viewport, Qt.MouseButton.LeftButton, pos=widget_pt)
    QApplication.processEvents()

    hline_items = [
        items[HorizontalLineRender].item
        for key, items in pm._drawn.items()
        if key.startswith("horizontal_line_") and HorizontalLineRender in items
    ]
    tag_items = [
        items[AxisPriceLabelRender].item
        for key, items in pm._drawn.items()
        if key.startswith("horizontal_line_") and AxisPriceLabelRender in items
    ]
    assert len(hline_items) == 1
    assert len(tag_items) == 1
    hline_scene_y = float(vb.mapViewToScene(QPointF(20.0, float(hline_items[0].value()))).y())
    assert hline_scene_y == pytest.approx(candle_y, abs=2.0)
    assert float(tag_items[0].pos().y()) == pytest.approx(candle_y, abs=2.0)


@pytest.mark.parametrize("v_autozoom", [False, True], ids=["manual_y", "autozoom_y"])
def test_large_price_pinch_zoom_preserves_price_range(qtbot: QtBot, v_autozoom: bool) -> None:
    bars = [
        Bar(
            timestamp=_FIRST + timedelta(minutes=5 * i),
            open=_PRICE + i * 100_000.0,
            high=_PRICE + i * 100_000.0 + 200_000.0,
            low=_PRICE + i * 100_000.0 - 200_000.0,
            close=_PRICE + i * 100_000.0,
            volume=1_000,
        )
        for i in range(200)
    ]
    series = OHLCVSeries("BTC-JPY", Timeframe.MIN5, bars)
    chart = _chart_with_series(qtbot, series)
    vb = chart.plot_manager.price_viewbox()
    assert vb.yscale.scalef == 1_000_000.0
    vb.v_autozoom = v_autozoom

    before_rect = vb.viewRect()
    before_low = float(vb.yscale.xform(before_rect.top()))
    before_high = float(vb.yscale.xform(before_rect.bottom()))
    before_width = float(before_rect.width())

    master = chart._master
    center_local = QPointF(master.width() * 0.85, master.height() * 0.35)
    center_global = QPointF(master.mapToGlobal(center_local.toPoint()))
    device = QPointingDevice.primaryPointingDevice()

    def send_gesture(gesture_type: Qt.NativeGestureType, value: float) -> None:
        ev = QNativeGestureEvent(
            gesture_type,
            device,
            0,
            center_local,
            center_local,
            center_global,
            value,
            QPointF(0.0, 0.0),
            0,
        )
        QApplication.sendEvent(master, ev)

    send_gesture(Qt.NativeGestureType.BeginNativeGesture, 0.0)
    send_gesture(Qt.NativeGestureType.ZoomNativeGesture, 0.8)
    send_gesture(Qt.NativeGestureType.EndNativeGesture, 0.0)
    QApplication.processEvents()

    after_rect = vb.viewRect()
    after_low = float(vb.yscale.xform(after_rect.top()))
    after_high = float(vb.yscale.xform(after_rect.bottom()))
    after_width = float(after_rect.width())

    assert after_width < before_width
    if v_autozoom:
        lo, hi, count = vb.hilo(max(-0.5, float(after_rect.left())), min(204.5, float(after_rect.right())))
        assert count > 0
        expected_span = (hi - lo) / vb.v_zoom_scale
        expected_mid = (hi + lo) * 0.5
        assert after_low > before_low + 2_000_000.0
        assert after_low == pytest.approx(expected_mid - expected_span * 0.5, rel=1e-3)
        assert after_high == pytest.approx(expected_mid + expected_span * 0.5, rel=1e-3)
    else:
        assert after_low == pytest.approx(before_low, rel=1e-6)
        assert after_high == pytest.approx(before_high, rel=1e-6)
