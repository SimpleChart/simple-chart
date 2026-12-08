from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QNativeGestureEvent, QPointingDevice, QWheelEvent
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from app.controller import MainWindow
from app.watchlist import SymbolListWidget
from chart.window import ChartWidget
from data.models import Bar, OHLCVSeries, Timeframe
from test_controller_render import render_window as render_window  # noqa: F401
from test_duplicate_line_guard import _render

_FIRST = datetime(2026, 6, 1, 13, 30, tzinfo=UTC)


def _key_click(qtbot: QtBot, widget: QWidget, key: Qt.Key) -> None:
    click = cast(Callable[[QWidget, Qt.Key], None], qtbot.keyClick)
    click(widget, key)


def _series(count: int) -> OHLCVSeries:
    bars = [
        Bar(
            timestamp=_FIRST + timedelta(minutes=5 * i),
            open=100.0 + (i % 10),
            high=102.0 + (i % 10),
            low=98.0 + (i % 10),
            close=101.0 + (i % 10),
            volume=1_000 + i * 50,
        )
        for i in range(count)
    ]
    return OHLCVSeries("SPY", Timeframe.MIN5, bars)


def _trending_series(count: int) -> OHLCVSeries:
    bars = [
        Bar(
            timestamp=_FIRST + timedelta(minutes=5 * i),
            open=100.0 + i,
            high=102.0 + i,
            low=98.0 + i,
            close=101.0 + i,
            volume=1_000 + i * 50,
        )
        for i in range(count)
    ]
    return OHLCVSeries("SPY", Timeframe.MIN5, bars)


def _chart(qtbot: QtBot, count: int, *, series: OHLCVSeries | None = None) -> ChartWidget:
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
    data = _series(count) if series is None else series
    chart.plot_manager.draw_candles(data)
    chart.plot_manager.draw_volume(data)
    chart.plot_manager.refresh()
    QApplication.processEvents()
    return chart


def test_chart_keyboard_navigation_left_right_home_end(
    render_window: MainWindow,  # noqa: F811
    qtbot: QtBot,
) -> None:
    window = render_window
    window.resize(1100, 700)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    _render(window, _trending_series(250))

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vol_vb = window._single_pane._chart._volume_panel.ax.vb
    assert vb.v_autozoom
    vb.update_y_zoom(100.0, 140.0)
    QApplication.processEvents()
    initial_rect = vb.viewRect()
    initial_vol_high = float(vol_vb.viewRect().bottom())

    plot = window._single_pane._chart._master
    plot.setFocus()
    QApplication.processEvents()
    assert plot.hasFocus()

    def assert_panels_aligned(expected_left: float, expected_right: float) -> tuple[float, float, float]:
        rect = vb.viewRect()
        vol_rect = vol_vb.viewRect()
        assert float(rect.left()) == pytest.approx(expected_left, abs=1e-3)
        assert float(rect.right()) == pytest.approx(expected_right, abs=1e-3)
        assert float(vol_rect.left()) == pytest.approx(expected_left, abs=1e-3)
        assert float(vol_rect.right()) == pytest.approx(expected_right, abs=1e-3)
        assert float(vol_rect.top()) == pytest.approx(0.0, abs=1e-9)
        return float(rect.top()), float(rect.bottom()), float(vol_rect.bottom())

    _key_click(qtbot, plot, Qt.Key.Key_Left)
    left_low, left_high, left_vol_high = assert_panels_aligned(94.0, 134.0)
    assert left_low < float(initial_rect.top()) - 5.0
    assert left_high < float(initial_rect.bottom()) - 5.0
    assert left_vol_high < initial_vol_high

    _key_click(qtbot, plot, Qt.Key.Key_Right)
    right_low, right_high, right_vol_high = assert_panels_aligned(100.0, 140.0)
    assert right_low == pytest.approx(float(initial_rect.top()), abs=1e-3)
    assert right_high == pytest.approx(float(initial_rect.bottom()), abs=1e-3)
    assert right_vol_high == pytest.approx(initial_vol_high, abs=1e-3)

    _key_click(qtbot, plot, Qt.Key.Key_Home)
    home_low, home_high, home_vol_high = assert_panels_aligned(-0.5, 39.5)
    assert home_low < 98.0
    assert home_high < 145.0
    assert home_vol_high < left_vol_high

    _key_click(qtbot, plot, Qt.Key.Key_End)
    end_low, end_high, end_vol_high = assert_panels_aligned(214.5, 254.5)
    assert end_low > 305.0
    assert end_high > 350.0
    assert end_vol_high > initial_vol_high


def test_chart_keyboard_navigation_does_not_steal_keys_from_symbol_entry_watchlist_or_dialog(
    render_window: MainWindow,  # noqa: F811
    qtbot: QtBot,
) -> None:
    window = render_window
    window.resize(1100, 700)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    _render(window, _series(250))

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(100.0, 140.0)
    QApplication.processEvents()

    def assert_chart_unchanged() -> None:
        rect = vb.viewRect()
        assert float(rect.left()) == pytest.approx(100.0, abs=1e-3)
        assert float(rect.right()) == pytest.approx(140.0, abs=1e-3)

    symbol_input = window._symbol_bar.findChild(QLineEdit, "symbolInput")
    assert symbol_input is not None
    symbol_input.setText("AAPL")
    symbol_input.setCursorPosition(4)
    symbol_input.setFocus()
    QApplication.processEvents()
    assert symbol_input.hasFocus()
    _key_click(qtbot, symbol_input, Qt.Key.Key_Left)
    assert symbol_input.cursorPosition() == 3
    _key_click(qtbot, symbol_input, Qt.Key.Key_Home)
    assert symbol_input.cursorPosition() == 0
    _key_click(qtbot, symbol_input, Qt.Key.Key_End)
    assert symbol_input.cursorPosition() == 4
    _key_click(qtbot, symbol_input, Qt.Key.Key_Right)
    assert_chart_unchanged()

    watchlist = window._watchlist.findChild(SymbolListWidget)
    assert watchlist is not None
    watchlist.setFocus()
    QApplication.processEvents()
    assert watchlist.hasFocus()
    for key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End):
        _key_click(qtbot, watchlist, key)
    assert_chart_unchanged()

    dialog = QDialog(window)
    qtbot.addWidget(dialog)
    dialog_layout = QVBoxLayout(dialog)
    dialog_input = QLineEdit("TEST", dialog)
    dialog_layout.addWidget(dialog_input)
    dialog.show()
    dialog.activateWindow()
    qtbot.waitExposed(dialog)
    dialog_input.setCursorPosition(4)
    dialog_input.setFocus()
    QApplication.processEvents()
    assert dialog_input.hasFocus()
    _key_click(qtbot, dialog_input, Qt.Key.Key_Left)
    assert dialog_input.cursorPosition() == 3
    _key_click(qtbot, dialog_input, Qt.Key.Key_Home)
    assert dialog_input.cursorPosition() == 0
    _key_click(qtbot, dialog_input, Qt.Key.Key_End)
    assert dialog_input.cursorPosition() == 4
    _key_click(qtbot, dialog_input, Qt.Key.Key_Right)
    assert_chart_unchanged()
    dialog.close()


def test_closest_zoom_stops_at_twenty_bars(qtbot: QtBot) -> None:
    chart = _chart(qtbot, 100)
    vb = chart.plot_manager.price_viewbox()
    vb.update_y_zoom(50.0, 75.0)
    before = vb.viewRect()

    # Zooming in below 20 bars is rejected, including with non-integer edges.
    for left, right in ((55.0, 70.0), (50.2, 68.2), (50.2, 68.7)):
        assert vb.update_y_zoom(left, right) is None
        assert float(vb.viewRect().width()) == pytest.approx(float(before.width()), abs=1e-3)

    # Zooming in to 20 bars succeeds.
    assert vb.update_y_zoom(52.2, 72.2) is True
    assert float(vb.viewRect().width()) == pytest.approx(20.0, abs=1e-3)


def _daily_series(
    symbol: str,
    count: int,
    base_price: float,
    base_volume: int,
) -> OHLCVSeries:
    bars = [
        Bar(
            timestamp=_FIRST + timedelta(days=i),
            open=base_price + (i % 5),
            high=base_price + 2.0 + (i % 5),
            low=base_price - 2.0 + (i % 5),
            close=base_price + 1.0 + (i % 5),
            volume=base_volume + i * 50,
        )
        for i in range(count)
    ]
    return OHLCVSeries(symbol, Timeframe.DAILY, bars)


def test_short_series_fits_viewport_after_long_series_and_refuses_narrower_zoom(
    qtbot: QtBot,
) -> None:
    long_series = _daily_series("ES=F", 300, 6_800.0, 500_000)
    short_series = _daily_series("ANT", 11, 100.0, 1_000)

    chart = _chart(qtbot, 300, series=long_series)
    chart.plot_manager.clear_all()
    chart.plot_manager.draw_candles(short_series)
    chart.plot_manager.draw_volume(short_series)
    chart.plot_manager.refresh()
    QApplication.processEvents()

    vb = chart.plot_manager.price_viewbox()
    vol_vb = chart._volume_panel.ax.vb
    rect = vb.viewRect()
    vol_rect = vol_vb.viewRect()

    assert float(rect.left()) == pytest.approx(-0.5, abs=1e-3)
    assert float(rect.right()) == pytest.approx(15.5, abs=1e-3)
    assert 90.0 < float(rect.top()) <= 98.0
    assert 106.0 <= float(rect.bottom()) < 120.0

    assert float(vol_rect.left()) == pytest.approx(-0.5, abs=1e-3)
    assert float(vol_rect.right()) == pytest.approx(15.5, abs=1e-3)
    assert float(vol_rect.top()) == pytest.approx(0.0, abs=1e-9)
    assert 1_500.0 < float(vol_rect.bottom()) < 10_000.0

    assert vb.update_y_zoom(2.0, 10.0) is None
    assert float(vb.viewRect().width()) == pytest.approx(16.0, abs=1e-3)


def test_pinch_zoom_refits_price_y_and_respects_closest_zoom_limit(qtbot: QtBot) -> None:
    chart = _chart(qtbot, 200, series=_trending_series(200))
    vb = chart.plot_manager.price_viewbox()
    vol_vb = chart._volume_panel.ax.vb
    assert vb.v_autozoom

    before_rect = vb.viewRect()
    before_low = float(before_rect.top())
    before_width = float(before_rect.width())

    master = chart._master
    center_local = QPointF(master.width() * 0.85, master.height() * 0.35)
    center_global = QPointF(master.mapToGlobal(center_local.toPoint()))
    device = QPointingDevice.primaryPointingDevice()

    def send_pinch(value: float) -> None:
        for gesture_type, val in (
            (Qt.NativeGestureType.BeginNativeGesture, 0.0),
            (Qt.NativeGestureType.ZoomNativeGesture, value),
            (Qt.NativeGestureType.EndNativeGesture, 0.0),
        ):
            ev = QNativeGestureEvent(
                gesture_type,
                device,
                0,
                center_local,
                center_local,
                center_global,
                val,
                QPointF(0.0, 0.0),
                0,
            )
            QApplication.sendEvent(master, ev)
        QApplication.processEvents()

    send_pinch(0.8)

    after_rect = vb.viewRect()
    assert float(after_rect.width()) < before_width
    assert float(after_rect.top()) > before_low + 40.0
    lo, hi, count = vb.hilo(max(-0.5, float(after_rect.left())), min(204.5, float(after_rect.right())))
    assert count > 0
    expected_span = (hi - lo) / vb.v_zoom_scale
    expected_mid = (hi + lo) * 0.5
    assert float(after_rect.top()) == pytest.approx(expected_mid - expected_span * 0.5, abs=1e-3)
    assert float(after_rect.bottom()) == pytest.approx(expected_mid + expected_span * 0.5, abs=1e-3)
    assert float(vol_vb.viewRect().left()) == pytest.approx(float(after_rect.left()), abs=1e-3)
    assert float(vol_vb.viewRect().right()) == pytest.approx(float(after_rect.right()), abs=1e-3)

    vb.update_y_zoom(150.0, 175.0)
    QApplication.processEvents()
    send_pinch(0.8)
    assert float(vb.viewRect().width()) >= 20.0 - 1e-6


def test_manual_y_span_unchanged_by_key_pans_and_wheel_zoom(qtbot: QtBot) -> None:
    chart = _chart(qtbot, 250, series=_trending_series(250))
    vb = chart.plot_manager.price_viewbox()
    vb.set_range(100.0, 180.0, 160.0, 260.0)
    vb.v_autozoom = False
    QApplication.processEvents()

    before = vb.viewRect()
    expected_low = float(before.top())
    expected_high = float(before.bottom())
    expected_span = expected_high - expected_low

    plot = chart._master
    plot.setFocus()
    QApplication.processEvents()

    for _ in range(6):
        _key_click(qtbot, plot, Qt.Key.Key_Left)
    for _ in range(3):
        _key_click(qtbot, plot, Qt.Key.Key_Right)

    after_keys = vb.viewRect()
    assert float(after_keys.bottom()) - float(after_keys.top()) == pytest.approx(expected_span, abs=1e-9)
    assert float(after_keys.top()) == pytest.approx(expected_low, abs=1e-9)
    assert float(after_keys.bottom()) == pytest.approx(expected_high, abs=1e-9)

    viewport = plot.viewport()
    assert viewport is not None
    pos = QPointF(viewport.width() * 0.5, viewport.height() * 0.35)
    global_pos = QPointF(viewport.mapToGlobal(pos.toPoint()))
    width_before_wheel = float(vb.viewRect().width())
    for delta in (120, 120, -120):
        ev = QWheelEvent(
            pos,
            global_pos,
            QPoint(0, 0),
            QPoint(0, delta),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(viewport, ev)
    QApplication.processEvents()

    after_wheel = vb.viewRect()
    assert float(after_wheel.width()) != pytest.approx(width_before_wheel, abs=1e-3)
    assert float(after_wheel.bottom()) - float(after_wheel.top()) == pytest.approx(expected_span, abs=1e-9)
    assert float(after_wheel.top()) == pytest.approx(expected_low, abs=1e-9)
    assert float(after_wheel.bottom()) == pytest.approx(expected_high, abs=1e-9)


def test_volume_bars_rest_on_zero_baseline_while_price_uses_centered_padding(
    qtbot: QtBot,
) -> None:
    chart = _chart(qtbot, 40)
    price_vb = chart._price_panel.ax.vb
    volume_vb = chart._volume_panel.ax.vb

    assert volume_vb.v_zoom_baseline == 0.0
    assert price_vb.v_zoom_baseline == 0.5
    assert float(volume_vb.viewRect().top()) == pytest.approx(0.0, abs=1e-9)
    assert float(volume_vb.viewRect().bottom()) > 2_950.0
    assert float(price_vb.viewRect().top()) < 98.0
    assert float(price_vb.viewRect().bottom()) > 111.0

    chart.reset_viewport()
    assert volume_vb.v_zoom_baseline == 0.0
    assert price_vb.v_zoom_baseline == 0.5
    assert float(volume_vb.viewRect().top()) == pytest.approx(0.0, abs=1e-9)

    chart._volume_panel.ax.reset()
    assert volume_vb.v_zoom_baseline == 0.0
    chart.plot_manager.draw_volume(_series(40))
    chart.plot_manager.refresh()
    assert float(volume_vb.viewRect().top()) == pytest.approx(0.0, abs=1e-9)
