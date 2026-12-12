from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from app.chart_pane import ChartPane
from app.controller import MainWindow
from chart._items import CandlestickItem, _downsample_ohlc, classify_candles
from chart.plot_manager import _bar_timestamps_ms
from chart.viewport import _translate_by_pixels
from chart.window import ChartWidget
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.registry import ProviderRegistry
from data.timestamps import datetime_to_ms
from simplechart.api import MarkerRender, SeriesRender


def _ohlc_arrays(prices: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.array([op for op, _ in prices], dtype=float)
    closes = np.array([close for _, close in prices], dtype=float)
    highs = np.maximum(opens, closes)
    lows = np.minimum(opens, closes)
    return opens, highs, lows, closes


def _groups_map(
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    offset: int = 0,
    previous_close: float | None = None,
) -> dict[int, str]:
    bull, weak_bull, weak_bear, bear = classify_candles(
        opens, closes, previous_close=previous_close,
    )
    result: dict[int, str] = {}
    for name, mask in (("bull", bull), ("weak_bull", weak_bull), ("weak_bear", weak_bear), ("bear", bear)):
        for i in np.flatnonzero(mask).tolist():
            result[offset + i] = name
    return result


@pytest.fixture
def candle_prices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _ohlc_arrays([
        (391.0, 384.96),
        (370.51, 380.20),  # TSLA 11/25
        (395.0, 390.0),
        (389.0, 391.0),
        (392.0, 391.0),
        (384.0, 384.0),
    ])


def test_hollow_candle_groups_include_ties_and_first_loaded_bar(
    candle_prices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    opens, _, _, closes = candle_prices
    assert _groups_map(opens, closes) == {
        0: "bear",       # First loaded bar falls back to open.
        1: "weak_bear",  # Hollow red.
        2: "weak_bull",  # Filled green.
        3: "bull",       # Hollow green.
        4: "weak_bull",  # Tying the previous close is green.
        5: "weak_bear",  # Tying the open is hollow.
    }


def test_hollow_candles_use_close_before_visible_slice(
    candle_prices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    opens, _, _, closes = candle_prices
    assert _groups_map(opens[2:4], closes[2:4], offset=2, previous_close=float(closes[1])) == {
        2: "weak_bull",
        3: "bull",
    }


def test_hollow_candles_classify_from_aggregates_at_lod() -> None:
    opens, highs, lows, closes = _ohlc_arrays(
        [(30.0, 30.0)] * 2
        + [(10.0, 9.0)] * 4 + [(10.0, 11.0)]
        + [(9.0, 8.0)] * 4 + [(9.0, 10.0)]
    )
    _, b_open, _, _, b_close = _downsample_ohlc(opens, highs, lows, closes, 2, 12, stride=5)
    assert _groups_map(b_open, b_close) == {0: "bull", 1: "weak_bear"}


def test_bar_timestamps_shifts_daily_bars_to_noon_utc_for_display() -> None:
    series = OHLCVSeries(
        symbol="SPY",
        timeframe=Timeframe.DAILY,
        bars=[
            Bar(
                timestamp=datetime(2026, 5, 29, tzinfo=timezone.utc),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1_000,
            )
        ],
    )

    ts_ms = _bar_timestamps_ms(series)

    assert int(ts_ms[0]) == datetime_to_ms(datetime(2026, 5, 29, 12, 0, tzinfo=timezone.utc))


def test_bar_timestamps_preserves_intraday_bar_time() -> None:
    timestamp = datetime(2026, 5, 29, 14, 30, tzinfo=timezone.utc)
    series = OHLCVSeries(
        symbol="SPY",
        timeframe=Timeframe.MIN15,
        bars=[
            Bar(
                timestamp=timestamp,
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1_000,
            )
        ],
    )

    ts_ms = _bar_timestamps_ms(series)

    assert int(ts_ms[0]) == datetime_to_ms(timestamp)


def test_clear_all_removes_marker_items_from_price_axis(qtbot: object) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    plot_manager = widget.plot_manager

    plot_manager.update_marker(
        MarkerRender(
            key="avwap_anchor_1",
            x_index=1.0,
            y_value=100.0,
            text="A",
            color="#000000",
        )
    )

    plot_manager.clear_all()

    marker_items = [
        item
        for item in plot_manager._price_panel.ax.items
        if getattr(item, "_simplechart_marker_key", None) == "avwap_anchor_1"
    ]
    assert marker_items == []


def test_clear_all_removes_untracked_marker_items_from_price_axis(qtbot: object) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    plot_manager = widget.plot_manager

    plot_manager.update_marker(
        MarkerRender(
            key="avwap_anchor_1",
            x_index=1.0,
            y_value=100.0,
            text="A",
            color="#000000",
        )
    )
    del plot_manager._drawn["avwap_anchor_1"]

    plot_manager.clear_all()

    marker_items = [
        item
        for item in plot_manager._price_panel.ax.items
        if getattr(item, "_simplechart_marker_key", None) == "avwap_anchor_1"
    ]
    assert marker_items == []


def test_marker_fill_is_drawn_updated_and_cleared(qtbot: object) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    plot_manager = widget.plot_manager
    plain = MarkerRender(key="box", x_index=1.0, y_value=100.0, text="A", color="#000000")

    plot_manager.update_marker(plain)
    item = plot_manager._drawn["box"][MarkerRender].item
    assert item.fill.style() == Qt.BrushStyle.NoBrush

    plot_manager.update_marker(replace(plain, fill_color="#3b3e45"))
    assert plot_manager._drawn["box"][MarkerRender].item is item
    assert item.fill.style() == Qt.BrushStyle.SolidPattern
    assert item.fill.color().name() == "#3b3e45"

    plot_manager.update_marker(plain)
    assert item.fill.style() == Qt.BrushStyle.NoBrush

    plot_manager.remove_marker("box")
    plot_manager.update_marker(replace(plain, fill_color="#3b3e45"))
    created = plot_manager._drawn["box"][MarkerRender].item
    assert created.fill.color().name() == "#3b3e45"


def test_update_marker_removes_same_key_orphan_items(qtbot: object) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    plot_manager = widget.plot_manager

    plot_manager.update_marker(
        MarkerRender(
            key="avwap_anchor_1",
            x_index=1.0,
            y_value=100.0,
            text="A",
            color="#000000",
        )
    )
    del plot_manager._drawn["avwap_anchor_1"]
    plot_manager.update_marker(
        MarkerRender(
            key="avwap_anchor_1",
            x_index=2.0,
            y_value=101.0,
            text="A",
            color="#000000",
        )
    )

    marker_items = [
        item
        for item in plot_manager._price_panel.ax.items
        if getattr(item, "_simplechart_marker_key", None) == "avwap_anchor_1"
    ]
    assert len(marker_items) == 1
    assert marker_items[0].pos().x() == 2.0
    assert marker_items[0].pos().y() == 101.0
    assert plot_manager._drawn["avwap_anchor_1"][MarkerRender].item is marker_items[0]


def test_repeated_marker_updates_leave_one_scene_item_and_clean_duplicates(qtbot: QtBot) -> None:
    import pyqtgraph as pg

    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)
    plot_manager = widget.plot_manager
    price_ax = plot_manager._price_panel.ax

    plot_manager.update_marker(
        MarkerRender(
            key="avwap_anchor_1",
            x_index=1.0,
            y_value=100.0,
            text="A",
            color="#000000",
        )
    )
    stray = pg.TextItem(text="A", color="#000000")
    setattr(stray, "_simplechart_marker_key", "avwap_anchor_1")
    price_ax.addItem(stray, ignoreBounds=True)

    for step in range(2, 6):
        plot_manager.update_marker(
            MarkerRender(
                key="avwap_anchor_1",
                x_index=float(step),
                y_value=100.0 + step,
                text=f"A{step}",
                color="#000000",
            )
        )

    axis_items = [
        item
        for item in price_ax.items
        if getattr(item, "_simplechart_marker_key", None) == "avwap_anchor_1"
    ]
    scene_items = [
        item
        for item in price_ax.scene().items()
        if getattr(item, "_simplechart_marker_key", None) == "avwap_anchor_1"
    ]
    assert len(axis_items) == 1
    assert scene_items == axis_items
    assert stray.scene() is None
    assert axis_items[0].pos() == QPointF(5.0, 105.0)
    assert axis_items[0].textItem.toPlainText() == "A5"


def _minute_series(count: int, first: datetime) -> OHLCVSeries:
    bars = [
        Bar(
            timestamp=first + timedelta(minutes=5 * index),
            open=100.0 + index % 7,
            high=102.0 + index % 7,
            low=99.0 + index % 7,
            close=101.0 + index % 7,
            volume=1_000 + index,
        )
        for index in range(count)
    ]
    return OHLCVSeries(symbol="XBI", timeframe=Timeframe.MIN5, bars=bars)


def test_updating_the_previous_bar_recolors_the_next_candle(
    qtbot: QtBot,
) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)
    manager = widget.plot_manager
    series = _minute_series(3, datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc))
    manager.draw_candles(series)
    item = manager._candle_plot
    assert isinstance(item, CandlestickItem)

    def next_candle_frame() -> str:
        return item.colors[f"{item.candle_group(1)}_frame"]

    assert next_candle_frame() == manager._colors.candle_up

    revised = replace(series.bars[0], high=104.0, close=103.0)
    manager.draw_candles(replace(series, bars=[revised, *series.bars[1:]]))

    assert manager._candle_plot is item
    assert next_candle_frame() == manager._colors.candle_down


def test_preserving_viewport_shift_keeps_view_on_same_bars_after_prepend(
    qtbot: object,
) -> None:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)  # type: ignore[attr-defined]
    plot_manager = widget.plot_manager
    first = datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)
    recent = _minute_series(300, first)
    plot_manager.draw_candles(recent)
    plot_manager.draw_volume(recent)
    plot_manager.refresh()
    for axis in plot_manager._viewport_axes():
        axis.vb.set_range(250.0, 90.0, 290.0, 120.0)  # type: ignore[attr-defined]
    before = [
        axis.vb.targetRect()  # type: ignore[attr-defined]
        for axis in plot_manager._viewport_axes()
    ]

    full = _minute_series(400, first - timedelta(minutes=5 * 100))
    with plot_manager.preserving_viewport(x_shift=100.0):
        plot_manager.draw_candles(full)
        plot_manager.draw_volume(full)

    after = [
        axis.vb.targetRect()  # type: ignore[attr-defined]
        for axis in plot_manager._viewport_axes()
    ]
    for old, new in zip(before, after):
        assert new.left() == old.left() + 100.0
        assert new.right() == old.right() + 100.0


def _main_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    return window


@pytest.mark.parametrize(
    ("price", "scalef"),
    [(370.0, 1), (2_000_000.0, 1_000_000)],
    ids=["linear", "scaled"],
)
def test_price_axis_drag_rescales_progressively(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    price: float,
    scalef: int,
) -> None:
    window = _main_window(provider_registry, qtbot, tmp_path, monkeypatch)
    chart = window._single_pane._chart
    price_ax = chart._price_panel.ax
    first = datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)
    series = OHLCVSeries("XBI", Timeframe.MIN5, [
        Bar(first + timedelta(minutes=5 * i), price, price * 1.02, price * 0.98, price, 1_000)
        for i in range(40)
    ])
    window._single_pane._render(series)
    window.resize(1200, 800)
    window.show()
    qtbot.waitExposed(window)

    viewbox = price_ax.vb
    assert viewbox.yscale.scalef == scalef
    axis = price_ax.getAxis("right")
    master = chart._master
    widget = master.viewport()
    assert widget is not None
    start = master.mapFromScene(QPointF(
        axis.scenePos().x() + axis.width() / 2,
        viewbox.sceneBoundingRect().center().y(),
    ))
    assert not viewbox.sceneBoundingRect().contains(master.mapToScene(start))

    def send_mouse(
        kind: QEvent.Type, offset: int, button: Qt.MouseButton, buttons: Qt.MouseButton,
    ) -> None:
        pos = start + QPoint(0, offset)
        event = QMouseEvent(
            kind, QPointF(pos), QPointF(widget.mapToGlobal(pos)),
            button, buttons, Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(widget, event)
        # pyqtgraph throttles mouse moves to 100 Hz.
        qtbot.wait(20)

    def price_range() -> tuple[float, float]:
        rect = viewbox.viewRect()
        return float(viewbox.yscale.xform(rect.top())), float(viewbox.yscale.xform(rect.bottom()))

    initial = price_range()
    left = Qt.MouseButton.LeftButton
    none = Qt.MouseButton.NoButton
    send_mouse(QEvent.Type.MouseMove, 0, none, none)
    send_mouse(QEvent.Type.MouseButtonPress, 0, left, left)
    ranges = []
    for offset in (8, 32, 64):
        send_mouse(QEvent.Type.MouseMove, offset, none, left)
        ranges.append(price_range())
    send_mouse(QEvent.Type.MouseButtonRelease, 64, left, none)

    assert ranges[0] == pytest.approx(initial)
    assert all(price * 0.97 < low < high < price * 1.03 for low, high in ranges)
    spans = [high - low for low, high in ranges]
    assert spans[0] > spans[1] > spans[2]

    assert not viewbox.v_autozoom
    before_update = price_range()
    viewbox.v_zoom_scale = 1.0  # Remove zoom padding for an exact endpoint comparison.
    assert viewbox.update_y_zoom()
    assert price_range() == pytest.approx(before_update)


def test_wheel_zoom_out_works_immediately_after_overlay_load_without_pan(qtbot: QtBot) -> None:
    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    chart.resize(1200, 700)
    chart.show()
    qtbot.waitExposed(chart)

    first = datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)
    bars = [
        Bar(first + timedelta(minutes=5 * i), 100.0 + i * 0.05, 101.0 + i * 0.05, 99.0 + i * 0.05, 100.5 + i * 0.05, 1_000)
        for i in range(200)
    ]
    series = OHLCVSeries("SPY", Timeframe.MIN5, bars)
    pm = chart.plot_manager
    pm.draw_candles(series)
    pm.draw_volume(series)
    pm.draw_primitive(
        SeriesRender(
            key="sma_5",
            label="SMA 5",
            values=np.linspace(100.0, 110.0, len(bars)),
            color="#FFA500",
            line_width=1.0,
        )
    )
    rsi_panel = chart.ensure_extension_panel("rsi")
    pm.draw_primitive(
        SeriesRender(
            key="rsi_14",
            label="RSI 14",
            values=np.linspace(40.0, 60.0, len(bars)),
            color="#00CED1",
            line_width=1.0,
            render_target="rsi",
        )
    )
    pm.refresh()
    qtbot.wait(20)

    price_vb = chart._price_panel.ax.vb
    rsi_vb = rsi_panel.ax.vb
    assert price_vb.state["limits"]["xLimits"][0] <= -1_000_000.0
    assert rsi_vb.state["limits"]["xLimits"][0] <= -1_000_000.0

    before = price_vb.viewRect()
    wanted: list[int] = []
    chart.older_history_wanted.connect(wanted.append)

    viewport = chart._master.viewport()
    assert viewport is not None
    pos = QPointF(viewport.width() * 0.5, viewport.height() * 0.35)
    global_pos = QPointF(viewport.mapToGlobal(pos.toPoint()))
    event = QWheelEvent(
        pos,
        global_pos,
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)
    qtbot.waitUntil(lambda: len(wanted) >= 1, timeout=2000)

    after = price_vb.viewRect()
    assert after.left() < before.left() - 10.0
    assert after.right() > before.right() + 10.0
    assert wanted[-1] > len(bars)


def test_released_extension_panel_does_not_widen_price_pan(qtbot: QtBot) -> None:
    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    chart.resize(1200, 700)
    chart.show()
    qtbot.waitExposed(chart)
    manager = chart.plot_manager
    series = _minute_series(300, datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc))
    manager.draw_candles(series)
    manager.draw_volume(series)
    manager.refresh()
    price_vb = manager.price_viewbox()
    panel = chart.ensure_extension_panel("rsi")
    panel_vb = panel.ax.vb
    QApplication.processEvents()
    assert panel.ax.isVisible()
    assert panel_vb.linkedView(0) is price_vb

    chart.release_extension_panel("rsi")
    QApplication.processEvents()
    assert not panel.ax.isVisible()
    # Reproduce the wider pixel geometry seen on the hidden panel in the live chart.
    panel_vb.resize(price_vb.width() * 1.045, panel_vb.height())
    assert panel_vb.screenGeometry().width() > price_vb.screenGeometry().width()
    before = price_vb.viewRect()
    _translate_by_pixels(price_vb, 30.0, 0.0, axis=0)
    after = price_vb.viewRect()
    assert after.left() < before.left()
    assert after.width() == pytest.approx(before.width())
    assert panel_vb.linkedView(0) is None

    assert chart.ensure_extension_panel("rsi") is panel
    QApplication.processEvents()
    assert panel_vb.linkedView(0) is price_vb
    _translate_by_pixels(price_vb, -30.0, 0.0, axis=0)
    assert panel_vb.viewRange()[0] == pytest.approx(price_vb.viewRange()[0])


def test_price_axis_formats_currency_to_at_least_two_decimals(qtbot: QtBot) -> None:
    from chart.axis_format import PriceAxisItem

    _ = qtbot
    axis = PriceAxisItem(orientation="right")
    assert axis.tickStrings([5.0, 6.0, 10.0], 1.0, 1.0) == ["5.00", "6.00", "10.00"]
    assert axis.tickStrings([9.0, 9.5, 10.0], 1.0, 0.5) == ["9.00", "9.50", "10.00"]
    assert axis.tickStrings([0.500, 0.505], 1.0, 0.005) == ["0.500", "0.505"]


def test_crosshair_places_date_and_price_labels_at_reticle(qtbot: QtBot) -> None:
    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    chart.resize(800, 500)
    chart.show()
    qtbot.waitExposed(chart)

    t0 = datetime(2026, 11, 16, 15, 0, tzinfo=timezone.utc)
    bars = [
        Bar(t0 + timedelta(minutes=15 * i), 100.0 + i * 0.1, 101.0 + i * 0.1, 99.0 + i * 0.1, 100.5 + i * 0.1, 1000)
        for i in range(40)
    ]
    series = OHLCVSeries(symbol="CSCO", timeframe=Timeframe.MIN15, bars=bars)
    chart.plot_manager.draw_candles(series)
    chart.plot_manager.draw_volume(series)
    chart.plot_manager.refresh()

    crosshair = chart._price_panel.ax.crosshair
    crosshair.update(QPointF(10.0, 100.25), show_hline=True)
    assert crosshair.xtext.isVisible()
    assert crosshair.ytext.isVisible()
    assert crosshair.xtext.pos() == QPointF(10.0, 100.25)
    assert crosshair.ytext.pos() == QPointF(10.0, 100.25)
    assert "2026-11-16" in crosshair.xtext.toPlainText()
    assert crosshair.ytext.toPlainText().strip() == "100.25"

    # Non-hovered sibling mode keeps vertical hairline only and hides labels.
    crosshair.update(QPointF(10.0, 0.0), show_hline=False)
    assert crosshair.vline.isVisible()
    assert not crosshair.hline.isVisible()
    assert not crosshair.xtext.isVisible()
    assert not crosshair.ytext.isVisible()
