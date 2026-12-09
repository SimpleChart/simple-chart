from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QAction
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QComboBox, QDialog, QFormLayout, QLabel, QMenu, QSpinBox, QToolButton, QWidget
from pytestqt.qtbot import QtBot

from app import controller
from app.controller import MainWindow
from data import history_policy
from app.extension_config import ExtensionConfigDialog
from data.history_policy import INITIAL_VISIBLE_BARS
from data.models import Bar, OHLCVSeries, Timeframe
from indicators.sma import BarsSMAIndicator
from simplechart.api import HorizontalSegmentRender, SeriesRender
from simplechart.extensions import _registry
from test_basis_change import (
    _AdjustedSource, _SYMBOL, _settled, _show, _window,
)
from test_day_based_indicators_integration import _capture_plots, _price_bar
from test_duplicate_line_guard import messages as duplicate_messages  # noqa: F401 (fixture)

_DAILY = "Daily Simple Moving Average"
_REGULAR = "Simple Moving Average"
_EMA = "Daily Exponential Moving Average"
_RSI = "Daily Relative Strength Index (RSI)"
_PIVOTS = "Daily Pivot Points"
_DAILY_20 = "sma_20"
_REGULAR_20 = "sma_bars_20"
_WEEKLY_NOTICE = f"{_PIVOTS} is not drawn on weekly charts."
_CORRECTION_NOTICE = "1 bar correction needs review in Settings > Data Quality."


class _UppercaseLabel(BarsSMAIndicator):
    def name(self) -> str:
        return "z_menu_probe"

    def label(self) -> str:
        return "Alpha Probe"


class _LowercaseLabel(BarsSMAIndicator):
    def name(self) -> str:
        return "a_menu_probe"

    def label(self) -> str:
        return "alpha Probe"


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    defaults = controller.INITIAL_EXTENSIONS
    monkeypatch.setattr(history_policy, "DEFAULT_LOOKBACK_DAYS", 65)
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _AdjustedSource(None))
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", defaults)
    return window


def _select(menu: QMenu, text: str) -> QAction:
    return next(action for action in menu.actions() if action.text() == text)


def _accept(
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    edit: Callable[[ExtensionConfigDialog], None] | None = None,
) -> None:
    def accept(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        assert dialog.windowTitle() == f"Configure: {label}"
        if edit is not None:
            edit(dialog)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)


def _add(window: MainWindow, monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    def select(menu: QMenu, _pos: QPoint) -> QAction:
        return _select(menu, label)

    monkeypatch.setattr(QMenu, "exec", select)
    button = window._single_pane._chart.legend.findChild(QToolButton, "addIndicatorButton")
    assert button is not None
    button.click()


def _legend_click(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, key: str, action: str = "",
) -> None:
    def select(menu: QMenu, _pos: QPoint) -> QAction:
        return _select(menu, action)

    if action:
        monkeypatch.setattr(QMenu, "exec", select)
    mouse_click = cast(Callable[[QWidget, Qt.MouseButton], None], QTest.mouseClick)
    mouse_click(
        window._single_pane._chart.legend._labels[key],
        Qt.MouseButton.RightButton if action else Qt.MouseButton.LeftButton,
    )


def _period(value: int, setting: str, *, default: int | None = None) -> Callable[[ExtensionConfigDialog], None]:
    def edit(dialog: ExtensionConfigDialog) -> None:
        form = dialog.findChild(QFormLayout)
        field = dialog.findChild(QSpinBox)
        assert form is not None and field is not None
        label = form.labelForField(field)
        assert isinstance(label, QLabel) and label.text() == setting
        if default is not None:
            assert field.value() == default
        if setting == "Bars":
            params = dialog.result_params()
            assert set(params) == {"bars", "color", "line_width", "line_style"}
            assert (params["color"], params["line_width"], params["line_style"].value) == (
                "#14B8A6", 1.0, "solid",
            )
        field.setValue(value)

    return edit


def _switch(window: MainWindow, qtbot: QtBot, timeframe: Timeframe) -> list[Bar]:
    window._symbol_bar._tf_buttons[timeframe].click()
    bars = _settled(qtbot, window)
    assert window._single_pane._current_series is not None and window._single_pane._current_series.timeframe == timeframe
    return bars


def test_daily_and_regular_sma_share_the_add_menu_chart_and_legend(
    window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, duplicate_messages: list[str],  # noqa: F811
) -> None:
    plotted = _capture_plots(window, monkeypatch)
    _show(qtbot, window, Timeframe.DAILY)
    legend = window._single_pane._chart.legend
    drawn = window._single_pane._chart.plot_manager._drawn
    assert {key: item.text() for key, item in legend._labels.items()} == {
        "five_day_moving_average": "5-Day Moving Average", _DAILY_20: "Daily SMA 20", "sma_50": "Daily SMA 50",
        "five_day_marker": "5-Day Marker",
    }
    _legend_click(window, monkeypatch, _DAILY_20, "Remove")

    # Register the tie in reverse internal-name order, with the first display label lowercase.
    monkeypatch.setitem(_registry._registry, "z_menu_probe", _UppercaseLabel)
    monkeypatch.setitem(_registry._registry, "a_menu_probe", _LowercaseLabel)

    def inspect(menu: QMenu, _pos: QPoint) -> None:
        labels = [action.text() for action in menu.actions()]
        assert labels == sorted(labels, key=str.casefold)
        assert [label for label in labels if label.casefold() == "alpha probe"] == [
            "alpha Probe", "Alpha Probe",
        ]
        assert {_DAILY, _REGULAR, _EMA, _RSI, _PIVOTS} <= set(labels)

    button = legend.findChild(QToolButton, "addIndicatorButton")
    assert button is not None
    monkeypatch.setattr(QMenu, "exec", inspect)
    button.click()

    for label, key, title in ((_EMA, "ema_20", "Daily EMA 20"), (_RSI, "rsi_14", "Daily RSI 14")):
        _accept(monkeypatch, label)
        _add(window, monkeypatch, label)
        assert legend.extension_text(key) == title
        if label == _RSI:
            for ref in ("overbought", "oversold"):
                ref_key = f"rsi_14_ref_{ref}"
                assert ref_key in drawn and legend.extension_text(ref_key) is None
        _legend_click(window, monkeypatch, key, "Remove")

    for label, setting, default in ((_DAILY, "Days", 50), (_REGULAR, "Bars", 20)):
        _accept(monkeypatch, label, _period(20, setting, default=default))
        _add(window, monkeypatch, label)
        _add(window, monkeypatch, label)
    assert duplicate_messages == [
        f"{label} is already on this chart. Use Configure on it to change its settings."
        for label in ("Daily SMA 20", "SMA 20")
    ]
    assert legend.extension_text(_DAILY_20) == "Daily SMA 20"
    assert legend.extension_text(_REGULAR_20) == "SMA 20"
    np.testing.assert_array_equal(plotted[_DAILY_20].view(np.uint64), plotted[_REGULAR_20].view(np.uint64))

    for label, setting, key, edited, other in (
        (_DAILY, "Days", _DAILY_20, "sma_21", _REGULAR_20),
        (_REGULAR, "Bars", _REGULAR_20, "sma_bars_21", _DAILY_20),
    ):
        other_item = drawn[other][SeriesRender].item
        _accept(monkeypatch, label, _period(21, setting, default=20))
        _legend_click(window, monkeypatch, key, "Configure...")
        assert edited in drawn and key not in drawn and legend.extension_text(key) is None
        assert drawn[other][SeriesRender].item is other_item
        _legend_click(window, monkeypatch, edited)
        assert not drawn[edited][SeriesRender].item.isVisible() and other_item.isVisible()
        assert not legend._labels[edited]._visible and legend._labels[other]._visible
        _legend_click(window, monkeypatch, edited)
        _accept(monkeypatch, label, _period(20, setting, default=21))
        _legend_click(window, monkeypatch, edited, "Configure...")
        assert key in drawn and edited not in drawn and legend.extension_text(edited) is None
    assert len(duplicate_messages) == 2

    bars = _switch(window, qtbot, Timeframe.MIN30)
    assert {_DAILY_20, _REGULAR_20} <= set(legend._labels)
    assert np.isfinite(plotted[_DAILY_20][-1]) and np.isfinite(plotted[_REGULAR_20][-1])
    assert plotted[_DAILY_20][-1] != plotted[_REGULAR_20][-1]
    displayed, request = window._single_pane._current_series, window._single_pane._load_state.current_request
    assert displayed is not None and request is not None
    refreshed = replace(displayed, bars=[*bars[:-1], _price_bar(bars[-1].timestamp, bars[-1].close + 10)])
    before = {key: plotted[key][-1] for key in (_DAILY_20, _REGULAR_20)}
    window._single_pane._on_live_refresh_done(request, displayed, refreshed)
    assert window._single_pane._current_series is refreshed
    for key in before:
        assert key in legend._labels and key in drawn
        assert plotted[key][-1] == pytest.approx(before[key] + 0.5)

    for label, setting, key, other in (
        (_DAILY, "Days", _DAILY_20, _REGULAR_20),
        (_REGULAR, "Bars", _REGULAR_20, _DAILY_20),
    ):
        _legend_click(window, monkeypatch, key, "Remove")
        assert key not in legend._labels and key not in drawn
        assert other in legend._labels and other in drawn
        _accept(monkeypatch, label, _period(20, setting))
        _add(window, monkeypatch, label)
        assert key in legend._labels and key in drawn
    assert len(duplicate_messages) == 2


def test_regular_sma_uses_chart_closes_and_bar_lookback(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [])
    plotted = _capture_plots(window, monkeypatch)
    start = datetime(2025, 1, 6, 14, 30, tzinfo=UTC)
    window._single_pane._state.symbol = _SYMBOL
    _accept(monkeypatch, _REGULAR, _period(20, "Bars", default=20))
    window._single_pane._on_fetch_done(OHLCVSeries(_SYMBOL, Timeframe.DAILY, [_price_bar(start, 100)]))
    _add(window, monkeypatch, _REGULAR)
    for timeframe in (
        Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.MIN39, Timeframe.MIN65,
        Timeframe.DAILY, Timeframe.WEEKLY,
    ):
        step = timedelta(weeks=1) if timeframe == Timeframe.WEEKLY else timedelta(minutes=timeframe.minutes or 1440)
        closes = [100.0 + (i * i % 37) / 8 for i in range(49)]
        bars = [_price_bar(start + step * i, close) for i, close in enumerate(closes)]
        window._single_pane._state.timeframe = timeframe
        window._single_pane._on_fetch_done(OHLCVSeries(_SYMBOL, timeframe, bars))
        expected = [np.nan] * 19 + [sum(closes[end - 20:end]) / 20 for end in range(20, len(closes) + 1)]
        np.testing.assert_allclose(plotted[_REGULAR_20], expected, rtol=0, atol=1e-12, err_msg=timeframe.value)

    timeframe, period = Timeframe.MIN5, 95
    window._single_pane._state.timeframe = timeframe
    _accept(monkeypatch, _REGULAR, _period(period, "Bars"))
    _add(window, monkeypatch, _REGULAR)
    route = window._route_for_symbol(_SYMBOL)
    request = window._single_pane._make_chart_load_request(_SYMBOL, timeframe, route.connection)
    assert request.lookback_bars == period
    bars = [_price_bar(start + timedelta(minutes=5 * i), 100 + i % 17) for i in range(INITIAL_VISIBLE_BARS + period)]
    almost = OHLCVSeries(_SYMBOL, timeframe, bars[1:])
    window._single_pane._on_fetch_done(almost, history_complete=False)
    long_key = f"sma_bars_{period}"
    assert window._single_pane._chart.plot_manager.active_series_keys() == [_REGULAR_20]
    assert window._single_pane._chart.legend.extension_text(long_key) is None
    assert window._single_pane._extension_runtime.pending_history_start_ms == int(
        (almost.bars[0].timestamp - timedelta(days=2)).timestamp() * 1000,
    )
    window._single_pane._apply_history_merge(replace(almost, bars=bars), history_complete=False)
    assert set(window._single_pane._chart.plot_manager.active_series_keys()) == {_REGULAR_20, long_key}
    assert window._single_pane._extension_runtime.pending_history_start_ms is None
    assert window._single_pane._chart.legend.extension_text(long_key) == f"SMA {period}"
    assert plotted[long_key][-1] == pytest.approx(sum(bar.close for bar in bars[-period:]) / period)


def test_daily_pivots_restore_configured_hidden_levels_after_weekly(
    window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, duplicate_messages: list[str],  # noqa: F811
) -> None:
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [])
    daily = _show(qtbot, window, Timeframe.DAILY)
    _accept(monkeypatch, _PIVOTS)
    _add(window, monkeypatch, _PIVOTS)
    legend = window._single_pane._chart.legend
    manager = window._single_pane._chart.plot_manager
    assert legend.extension_text("pivot_points") == _PIVOTS

    def configure(dialog: ExtensionConfigDialog) -> None:
        periods = dialog.findChild(QSpinBox)
        method = dialog.findChild(QComboBox)
        assert periods is not None and method is not None
        periods.setValue(2)
        method.setCurrentText("fibonacci")

    _accept(monkeypatch, _PIVOTS, configure)
    _legend_click(window, monkeypatch, "pivot_points", "Configure...")
    pivots = window._single_pane._state.get_extension("pivot_points")
    assert pivots is not None
    params = pivots.params.copy()
    assert params["periods"] == 2 and params["method"].value == "fibonacci"

    def levels() -> dict[str, float]:
        return {
            key: manager._drawn[key][kind].item.getData()[1][0]
            for key, kind in manager.drawn_renders() if kind == HorizontalSegmentRender
        }

    expected = levels()
    previous = daily[-2]
    assert len(expected) == 14
    assert expected[f"pivot_points_ref_fibonacci_{daily[-1].timestamp.date()}_p"] == (
        previous.high + previous.low + previous.close
    ) / 3

    correction = True

    def count_conflicts(_namespace: str, _symbol: str, timeframe: Timeframe, _start: int, _end: int) -> int:
        return int(correction and timeframe == Timeframe.WEEKLY)

    monkeypatch.setattr(window._cache, "count_bar_correction_conflicts", count_conflicts)
    status = window.statusBar().findChild(QLabel, "marketStatusMessage")
    assert status is not None
    _legend_click(window, monkeypatch, "pivot_points")
    _switch(window, qtbot, Timeframe.WEEKLY)
    assert not manager.drawn_renders() and not legend._labels
    assert status.text() == f"{_WEEKLY_NOTICE} {_CORRECTION_NOTICE}"

    weekly = window._single_pane._current_series
    assert weekly is not None
    correction = False
    window._single_pane._apply_history_merge(weekly)
    assert status.text() == _WEEKLY_NOTICE
    correction = True
    window._single_pane._on_fetch_done(weekly, history_complete=False)
    assert status.text() == f"{_WEEKLY_NOTICE} Loading older history..."
    correction = False
    window._single_pane._apply_history_merge(weekly)
    assert status.text() == _WEEKLY_NOTICE
    _add(window, monkeypatch, _PIVOTS)
    assert duplicate_messages == [f"{_PIVOTS} is already on this chart. Use Configure on it to change its settings."]
    assert window._single_pane._state.get_extension("pivot_points") is pivots and not legend._labels

    _switch(window, qtbot, Timeframe.DAILY)
    assert status.text() == "" and pivots.params == params
    assert levels() == expected and legend.extension_text("pivot_points") == _PIVOTS
    assert not pivots.visible
    assert all(
        not item.item.isVisible()
        for items in manager._drawn.values() for item in items.values()
        if item.extension_name == "pivot_points"
    )
    _legend_click(window, monkeypatch, "pivot_points")
    assert pivots.visible and manager._drawn["pivot_points"][HorizontalSegmentRender].item.isVisible()
    _switch(window, qtbot, Timeframe.WEEKLY)
    assert status.text() == _WEEKLY_NOTICE and not manager.drawn_renders() and not legend._labels
    _switch(window, qtbot, Timeframe.MIN30)
    assert levels() == expected and status.text() == ""
    assert manager._drawn["pivot_points"][HorizontalSegmentRender].item.isVisible()
    _legend_click(window, monkeypatch, "pivot_points", "Remove")
    _switch(window, qtbot, Timeframe.WEEKLY)
    assert status.text() == "" and not manager.drawn_renders() and not legend._labels
