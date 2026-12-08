from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from typing import Any, cast

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QAction, QColor, QImage, QPainter
from PyQt6.QtWidgets import QColorDialog, QFormLayout, QLabel, QMenu, QSpinBox, QToolButton, QWidget

import app.controller as controller
from app.controller import MainWindow
from app.extension_config import ColorButton, ExtensionConfigDialog
from chart._fill_between import FillBetweenItem
from chart._items import YScale
from data.models import Bar, OHLCVSeries, Timeframe
from plugin_faults import isolated_plugin_state
from simplechart.api import (
    ChartExtension, ChartExtensionRender, DrawingSession, FillBetweenRender, SeriesRender,
    get_extension,
)
from simplechart.plugins import load_plugin_directory
from test_controller_render import _render_pass, render_window as render_window
from test_day_based_indicators_integration import _capture_plots, _daily, _price_bar
from test_duplicate_line_guard import _render
from test_live_refresh import (
    _LiveSource, _at, _live_window, _poll,
)
from test_period_model_ui import _legend_click

_BOLLINGER = "fixture_bollinger"
_DAILY_BOLLINGER = "fixture_daily_bollinger"
_MIDDLE = f"{_BOLLINGER}_middle"
_RED = "#ff0000"
_GREEN = "#00ff00"
_BLUE = "#0000ff"


@pytest.fixture
def bollinger_plugin(tmp_path: Path) -> Iterator[ChartExtension]:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    copyfile(Path(__file__).with_name("fixtures") / "shaded_bollinger.py", plugin_dir / "shaded_bollinger.py")
    with isolated_plugin_state():
        load_plugin_directory(plugin_dir)
        yield get_extension(_BOLLINGER)


def _select_bollinger(monkeypatch: pytest.MonkeyPatch, plugin: ChartExtension) -> None:
    def select(menu: QMenu, *_args: object) -> QAction:
        return next(action for action in menu.actions() if action.text() == plugin.label())

    def accept(_dialog: ExtensionConfigDialog) -> ExtensionConfigDialog.DialogCode:
        return ExtensionConfigDialog.DialogCode.Accepted

    monkeypatch.setattr(QMenu, "exec", select)
    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)


def _series(count: int, start: int = 0) -> OHLCVSeries:
    first = datetime(2026, 11, 24, 14, 30, tzinfo=UTC)
    bars = []
    for i in range(start, start + count):
        close = 100.0 + i / 2 + (i % 3)
        bars.append(Bar(first + timedelta(minutes=5 * i), close, close + 1, close - 1, close, 100))
    return OHLCVSeries("SPY", Timeframe.MIN5, bars)


def _fill_item(window: MainWindow, key: str) -> FillBetweenItem:
    item = window._single_pane._chart.plot_manager._drawn[key][FillBetweenRender].item
    assert isinstance(item, FillBetweenItem)
    return item


def _paint(item: FillBetweenItem, rect: QRectF | None = None) -> QImage:
    if rect is None:
        rect = item.boundingRect()
    image = QImage(240, 200, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(image.width() / rect.width(), image.height() / rect.height())
        painter.translate(-rect.left(), -rect.top())
        item.paint(painter, None)
    finally:
        painter.end()
    return image


def test_bollinger_plugin_add_configure_toggle_remove_and_switch_symbol(
    render_window: MainWindow, bollinger_plugin: ChartExtension, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = render_window
    _render(window, _series(80))
    _select_bollinger(monkeypatch, bollinger_plugin)
    messages: list[str] = []

    def show_message(_parent: QWidget, _title: str, message: str) -> None:
        messages.append(message)

    monkeypatch.setattr(controller, "show_information", show_message)
    legend = window._single_pane._chart.legend
    add = next(button for button in legend.findChildren(QToolButton) if button.toolTip() == "Add indicator")
    pm = window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    before = list(ax.items)
    add.click()
    fill = _fill_item(window, _MIDDLE)
    keys = [f"{_BOLLINGER}_{band}" for band in ("middle", "upper", "lower")]
    lines = [pm._drawn[key][SeriesRender].item for key in keys]
    items = [*lines, fill]
    assert set(legend._labels) == set(keys)
    assert [item for item in ax.items if item not in before] == items
    assert all(item.scene() is ax.scene() and item.isVisible() for item in items)
    _paint(fill)
    assert fill._paths[0][0].name() == "#0044aa"

    add.click()
    assert len(window._single_pane._state.extensions) == 1
    assert set(ax.items) == set(before + items)
    assert len(messages) == 1 and "already on this chart" in messages[0]

    window._single_pane._extensions.on_extension_toggled(_MIDDLE)
    assert all(not item.isVisible() for item in items)
    window._single_pane._extensions.on_extension_toggled(_MIDDLE)
    assert all(item.isVisible() for item in items)

    def pick_color(*_args: object) -> QColor:
        return QColor("#b02040")

    def configure(dialog: ExtensionConfigDialog) -> ExtensionConfigDialog.DialogCode:
        field = dialog.findChild(ColorButton)
        assert field is not None
        field.click()
        return ExtensionConfigDialog.DialogCode.Accepted

    with monkeypatch.context() as config:
        config.setattr(QColorDialog, "getColor", pick_color)
        config.setattr(ExtensionConfigDialog, "exec", configure)
        window._single_pane._extensions.on_extension_configure(_MIDDLE)
    assert _fill_item(window, _MIDDLE) is fill
    assert set(ax.items) == set(before + items)
    _paint(fill)
    assert fill._paths[0][0].name() == "#b02040"

    window._single_pane._extensions.on_extension_remove(_MIDDLE)
    assert all(item not in ax.items and item.scene() is None for item in items)
    assert set(ax.items) == set(before) and legend._labels == {}

    add.click()
    readded = [item for item in ax.items if item not in before]
    assert len(readded) == 4
    window._on_symbol_changed("QQQ")
    window._single_pane._chart_load_timer.stop()
    assert all(item not in ax.items and item.scene() is None for item in readded)
    assert pm.active_series_keys() == [] and legend._labels == {}


def test_bollinger_period_units_share_the_add_menu_and_keep_independent_shading(
    render_window: MainWindow, bollinger_plugin: ChartExtension, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = render_window
    daily_plugin = get_extension(_DAILY_BOLLINGER)
    plots = _capture_plots(window, monkeypatch)
    days = [date(2025, 1, day) for day in (6, 7, 8, 9, 10, 13, 14)]
    closes = [100.0, 94.0, 111.0, 105.0, 108.0, 104.0, 115.0]
    daily = [_daily(day, close) for day, close in zip(days, closes, strict=True)]
    _render(window, OHLCVSeries("SPY", Timeframe.DAILY, daily))
    window._cache.put_bars("yfinance", "SPY", Timeframe.DAILY, daily)
    add = window._single_pane._chart.legend.findChild(QToolButton, "addIndicatorButton")
    assert add is not None
    for plugin in (daily_plugin, bollinger_plugin):
        _select_bollinger(monkeypatch, plugin)
        add.click()

    daily_key = f"{_DAILY_BOLLINGER}_middle"
    daily_plots = {band: plots[f"{_DAILY_BOLLINGER}_{band}"] for band in ("middle", "upper", "lower")}
    for band, values in daily_plots.items():
        np.testing.assert_array_equal(values, plots[f"{_BOLLINGER}_{band}"])
        assert np.isnan(values[:4]).all()
    first_mean, first_width = np.mean(closes[:5]), 2 * np.std(closes[:5])
    assert [values[4] for values in daily_plots.values()] == [
        first_mean, first_mean + first_width, first_mean - first_width,
    ]

    bars: list[Bar] = []
    for day, close in zip(days, closes, strict=True):
        opening = datetime(day.year, day.month, day.day, 14, 30, tzinfo=UTC)
        bars.extend(_price_bar(opening + timedelta(minutes=30 * i), close + i - 12) for i in range(13))
    _render(window, OHLCVSeries("SPY", Timeframe.MIN30, bars))
    for band, values in daily_plots.items():
        np.testing.assert_array_equal(plots[f"{_DAILY_BOLLINGER}_{band}"][12::13], values)
        assert plots[f"{_DAILY_BOLLINGER}_{band}"][-1] != plots[f"{_BOLLINGER}_{band}"][-1]

    drawn = window._single_pane._chart.plot_manager._drawn
    for plugin, key, other, setting in (
        (daily_plugin, daily_key, _MIDDLE, "Days"),
        (bollinger_plugin, _MIDDLE, daily_key, "Bars"),
    ):
        def configure(dialog: ExtensionConfigDialog) -> ExtensionConfigDialog.DialogCode:
            form = dialog.findChild(QFormLayout)
            field = dialog.findChild(QSpinBox)
            assert form is not None and field is not None and field.value() == 5
            label = form.labelForField(field)
            assert isinstance(label, QLabel) and label.text() == setting
            field.setValue(6)
            return ExtensionConfigDialog.DialogCode.Accepted

        other_fill = _fill_item(window, other)
        before, other_before = plots[key], plots[other]
        monkeypatch.setattr(ExtensionConfigDialog, "exec", configure)
        _legend_click(window, monkeypatch, key, "Configure...")
        assert plots[key][-1] != before[-1]
        np.testing.assert_array_equal(plots[other], other_before)
        assert _fill_item(window, other) is other_fill
        own_fill = _fill_item(window, key)
        assert own_fill._fill is not None
        np.testing.assert_array_equal(own_fill._fill.first, plots[f"{plugin.name()}_upper"])
        np.testing.assert_array_equal(own_fill._fill.second, plots[f"{plugin.name()}_lower"])
        _legend_click(window, monkeypatch, key)
        assert not own_fill.isVisible() and other_fill.isVisible()
        assert not drawn[key][SeriesRender].item.isVisible() and drawn[other][SeriesRender].item.isVisible()
        _legend_click(window, monkeypatch, key, "Remove")
        assert all(f"{plugin.name()}_{band}" not in drawn for band in daily_plots)
        assert own_fill.scene() is None and _fill_item(window, other) is other_fill
        _select_bollinger(monkeypatch, plugin)
        add.click()
        assert _fill_item(window, key).isVisible()


def test_per_bar_colors_crossings_gaps_and_no_same_color_seam(render_window: MainWindow) -> None:
    window = render_window
    _render(window, _series(12))
    first = np.array([2, 8, 8, 8, np.nan, 8, 8, 8, 8, 8, 8, 8])
    second = np.full(12, 5.0)
    second[9] = np.nan
    colors = [_BLUE, _RED, _GREEN, _GREEN, _RED, _RED, _RED, None, _RED, _RED, _RED, _BLUE]
    fill = FillBetweenRender("own", first, second, colors, 0.5)
    window._single_pane._extensions.draw_extension_render(_render_pass(ChartExtensionRender(fills=[fill]), fill.key))
    item = _fill_item(window, fill.key)
    rect = QRectF(0, 0, 12, 10)
    ax = window._single_pane._chart.plot_manager._price_panel.ax
    ax.vb.setRange(rect, padding=0)
    image = _paint(item, rect)

    def pixel(x: float, y: float) -> QColor:
        return image.pixelColor(round(20 * x), round(20 * y))

    assert pixel(0.25, 4.5) == pixel(0.75, 5.5) == QColor(255, 0, 0, 128)
    assert pixel(0.25, 5.5).alpha() == pixel(0.75, 4.5).alpha() == 0
    assert pixel(1.5, 6) == pixel(2, 6) == pixel(2.5, 6) == QColor(0, 255, 0, 128)
    for x in (3.5, 4.5, 6.5, 8.5, 9.5):
        assert pixel(x, 6).alpha() == 0
    assert pixel(5.5, 6) == pixel(7.5, 6) == QColor(255, 0, 0, 128)
    assert pixel(10.5, 6) == QColor(0, 0, 255, 128)
    assert window._single_pane._chart.legend._labels == {}
    assert item.shape().isEmpty() and item.acceptedMouseButtons() == Qt.MouseButton.NoButton

    fill.opacity = 0.25
    window._single_pane._extensions.draw_extension_render(_render_pass(ChartExtensionRender(fills=[fill]), fill.key))
    assert _fill_item(window, fill.key) is item
    image = _paint(item, rect)
    assert pixel(2, 6) == QColor(0, 255, 0, 64)


def test_fill_stacking_ranges_and_render_visibility(render_window: MainWindow, qtbot: QtBot) -> None:
    window = render_window
    _render(window, _series(12))
    window.resize(1000, 700)
    window.show()
    pm = window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    line = SeriesRender("shared", np.full(12, 103.0), "Line", _RED, 1.0)
    fill = FillBetweenRender(line.key, np.full(12, 1.0e6), line.values, _BLUE, 0.4)
    window._single_pane._extensions.draw_extension_render(_render_pass(ChartExtensionRender(series=[line]), line.key))
    pm.refresh(preserve_view=True)
    ax.vb.refresh_all_y_zoom()
    view = ax.vb.viewRange()

    complete = _render_pass(ChartExtensionRender(series=[line], fills=[fill]), line.key)
    window._single_pane._extensions.draw_extension_render(complete)
    pm.refresh(preserve_view=True)
    ax.vb.refresh_all_y_zoom()
    item = _fill_item(window, line.key)
    assert ax.vb.viewRange() == view
    assert item in ax.items and item not in ax.vb.addedItems
    if ax.crosshair.vline not in ax.items:
        ax.crosshair.show()
    front = [pm._candle_plot, pm._last_price_line, pm._drawn[line.key][SeriesRender].item,
             ax.crosshair.vline, ax.crosshair.hline]
    assert item.zValue() == -1
    assert all(cast(Any, other).zValue() > item.zValue() for other in front)
    assert all(cast(Any, other).parentItem() is item.parentItem() for other in front)

    qtbot.waitUntil(lambda: bool(item._paths))  # the real scene paints it

    fill.visible = False
    window._single_pane._extensions.draw_extension_render(complete)
    assert not item.isVisible()
    pm.set_visible(line.key, False)
    pm.set_visible(line.key, True)
    assert not item.isVisible()


def test_panel_fill_uses_target_transform_and_missing_target_raises(render_window: MainWindow) -> None:
    pm = render_window._single_pane._chart.plot_manager
    target = "fill_panel"
    fill = FillBetweenRender("panel", np.full(2, 1000.0), np.full(2, 10.0), _BLUE, 1.0, target)
    with pytest.raises(KeyError, match=target):
        pm.draw_primitive(fill)

    render_window._single_pane._extensions.draw_extension_render(_render_pass(
        ChartExtensionRender(fills=[fill]), fill.key, target=target,
    ))
    ax = render_window._single_pane._chart.ensure_extension_panel(target).ax
    ax.vb.set_yscale(YScale(10.0))
    ax.vb.setRange(QRectF(0, -1, 1, 110), padding=0)
    item = _fill_item(render_window, fill.key)
    _paint(item)
    path = item._paths[0][1]
    assert path.boundingRect() == QRectF(0, 1, 1, 99)
    assert item in ax.items and item not in pm._price_panel.ax.items
    assert np.all(fill.first == 1000.0) and np.all(fill.second == 10.0)

    pm.remove_extension(fill.key)
    assert item not in ax.items and item.scene() is None


def test_own_and_shared_keys_clean_up_when_stale_and_on_preview_cancel(render_window: MainWindow) -> None:
    window = render_window
    pm = window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    base = list(ax.items)
    line = SeriesRender("shared", np.array([100.0, 101.0]), "Line", _RED, 1.0)
    own = FillBetweenRender("own", line.values + 1, line.values, _BLUE, 0.4)
    shared = FillBetweenRender(line.key, line.values + 2, line.values, _GREEN, 0.4)
    complete = _render_pass(ChartExtensionRender(series=[line], fills=[own, shared]), line.key, own.key)
    window._single_pane._extensions.draw_extension_render(complete)
    own_item, shared_item = _fill_item(window, own.key), _fill_item(window, line.key)
    line_item = pm._drawn[line.key][SeriesRender].item

    retained = _render_pass(ChartExtensionRender(series=[line], fills=[shared]), line.key)
    window._single_pane._extensions.draw_extension_render(retained)
    window._single_pane._extensions.remove_stale_renders([retained])
    assert own_item not in ax.items and own_item.scene() is None
    assert shared_item in ax.items and line_item in ax.items
    window._single_pane._extensions.remove_stale_renders([])
    assert shared_item.scene() is None and line_item.scene() is None and ax.items == base

    window._single_pane._extensions.drawing_session = DrawingSession("vertical_line", "preview", {}, {})
    window._single_pane._extensions.draw_preview_render(complete)
    old_preview = _fill_item(window, own.key)
    preview = _fill_item(window, line.key)
    preview_line = pm._drawn[line.key][SeriesRender].item
    window._single_pane._extensions.draw_preview_render(retained)
    assert old_preview not in ax.items and old_preview.scene() is None
    assert preview in ax.items and preview_line in ax.items
    window._single_pane._extensions.on_cancel_shortcut()
    assert window._single_pane._extensions.drawing_session is None
    assert preview.scene() is None and preview_line.scene() is None and ax.items == base


def test_history_merge_keeps_fill_aligned_after_prepend(
    render_window: MainWindow, bollinger_plugin: ChartExtension, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = render_window
    _render(window, _series(80))
    _select_bollinger(monkeypatch, bollinger_plugin)
    window._single_pane._extensions.on_add_extension()
    item = _fill_item(window, _MIDDLE)
    pm = window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    ax.vb.set_range(20.0, 100.0, 60.0, 140.0)
    before = ax.vb.viewRect()
    _paint(item)
    path_before = item._paths[0][1]
    assert path_before.boundingRect().left() == 19.0
    assert path_before.boundingRect().right() == 61.0
    sample = QPointF(49.5, 125.5)
    assert path_before.contains(sample)

    window._single_pane._apply_history_merge(_series(95, start=-15))
    assert _fill_item(window, _MIDDLE) is item
    assert ax.vb.viewRect() == before.translated(15.0, 0.0)
    _paint(item)
    path_after = item._paths[0][1]
    assert path_after == path_before.translated(15.0, 0.0)


@pytest.mark.live_polling
def test_live_poll_repaints_last_bar_color_on_same_fill_item(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bollinger_plugin: ChartExtension,
) -> None:
    render = type(bollinger_plugin).render

    def per_bar_render(
        plugin: ChartExtension, series: OHLCVSeries, params: dict[str, Any],
    ) -> ChartExtensionRender:
        result = render(plugin, series, params)
        (fill,) = result.fills
        # Keep the boundaries fixed across revisions of the forming bar.
        fill.first[-1] = fill.first[-2]
        fill.second[-1] = fill.second[-2]
        colors = np.full(len(fill.first), _RED, dtype=object)
        if series.bars[-1].close > 542:
            colors[-1] = _BLUE
        fill.color = colors
        return result

    monkeypatch.setattr(type(bollinger_plugin), "render", per_bar_render)
    window, _ = _live_window(qtbot, tmp_path, monkeypatch, _LiveSource())
    window.show()
    _select_bollinger(monkeypatch, bollinger_plugin)
    window._single_pane._extensions.on_add_extension()
    first_bars = _poll(qtbot, window, _at(10, 41), monkeypatch)
    item = _fill_item(window, _MIDDLE)
    qtbot.waitUntil(lambda: bool(item._paths))
    x = len(first_bars) - 1.5
    (before_color, before_path), = item._paths
    assert before_color.name() == _RED and before_color.alphaF() == pytest.approx(0.3, abs=1e-5)
    assert before_path.boundingRect().right() == len(first_bars) - 1
    assert item._fill is not None
    before_fill = item._fill

    last_bars = _poll(qtbot, window, _at(10, 43), monkeypatch)
    assert [bar.timestamp for bar in first_bars] == [bar.timestamp for bar in last_bars]
    assert _fill_item(window, _MIDDLE) is item
    qtbot.waitUntil(lambda: len(item._paths) == 2)
    assert item._fill is not None
    np.testing.assert_array_equal(item._fill.first, before_fill.first)
    np.testing.assert_array_equal(item._fill.second, before_fill.second)
    (red, red_path), (blue, blue_path) = item._paths
    assert (red.name(), blue.name()) == (_RED, _BLUE)
    assert blue.alphaF() == pytest.approx(0.3, abs=1e-5)
    assert red_path.boundingRect().right() == len(last_bars) - 2
    assert blue_path.boundingRect().right() == len(last_bars) - 1
    assert blue_path.contains(QPointF(x, blue_path.boundingRect().center().y()))
