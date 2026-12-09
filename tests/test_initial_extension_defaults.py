from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QDialog, QSpinBox
from pytestqt.qtbot import QtBot

from app import controller, extension_runtime
from app.controller import MainWindow
from app.extension_config import ExtensionConfigDialog
from chart.window import ChartWidget
from data import history_policy
from data.bar_sync import history_chunks
from data.models import OHLCVSeries, Timeframe
from data.trading_hours import US_EQUITY
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry
from simplechart.api import (
    ChartExtension, ChoiceParam, FillBetweenRender, SeriesRender, get_extension, register_extension,
)
from simplechart.extensions import _period, _registry
from simplechart.extensions._guard import is_disabled
from test_basis_change import (
    _AdjustedSource, _at, _FixedDateTime, _settled,
)
from test_day_based_indicators_integration import _capture_plots
from test_period_model_ui import _add, _legend_click

_NOW = _at(date(2025, 11, 26), 17)
_DAILY_START = datetime(2025, 7, 1, tzinfo=UTC)


@pytest.fixture
def open_chart(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    provider_registry: ProviderRegistry, isolated_credentials: None,
) -> Iterator[tuple[Callable[[], MainWindow], _AdjustedSource]]:
    source = _AdjustedSource(timedelta(days=40), page_span=timedelta(days=35))

    def create_provider(_connection: ProviderConnection, _store: object) -> DataProvider:
        return source

    monkeypatch.setattr(ProviderRegistry, "create_provider", staticmethod(create_provider))
    monkeypatch.setattr(_FixedDateTime, "frozen", _NOW)
    monkeypatch.setattr(controller, "datetime", _FixedDateTime)
    monkeypatch.setattr(extension_runtime, "datetime", _FixedDateTime)
    monkeypatch.setattr(_period, "datetime", _FixedDateTime)
    monkeypatch.setattr(history_policy, "DAILY_HISTORY_START", _DAILY_START)
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    saved_registry = _registry.snapshot()
    windows: list[MainWindow] = []

    def open_window() -> MainWindow:
        window = MainWindow(str(tmp_path / "chart.db"), provider_registry=provider_registry)
        qtbot.addWidget(window)
        windows.append(window)
        return window

    try:
        yield open_window, source
    finally:
        for window in windows:
            window.close()
            qtbot.waitUntil(lambda: window._close_finalized)
        _registry.restore(saved_registry)


def _smoothing_dialog(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, key_or_label: str, expected: bool,
    *, change: bool = False, add: bool = False, days: int | None = None,
) -> None:
    seen: list[bool] = []

    def edit(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox is not None
        seen.append(checkbox.isChecked())
        if days is not None:
            period = dialog.findChild(QSpinBox)
            assert period is not None
            period.setValue(days)
        if change:
            checkbox.setChecked(not expected)
        return QDialog.DialogCode.Accepted if change or add else QDialog.DialogCode.Rejected

    monkeypatch.setattr(ExtensionConfigDialog, "exec", edit)
    if add:
        _add(window, monkeypatch, key_or_label)
    else:
        _legend_click(window, monkeypatch, key_or_label, "Configure...")
    assert seen == [expected]


def _compute(window: MainWindow, name: str, days: int, smooth: bool) -> np.ndarray:
    series = window._single_pane._current_series
    assert series is not None
    daily, start = window._single_pane._extension_runtime._daily_bars_for(series)
    params = {"days": days, "smooth_intraday": smooth, "_daily_bars": daily, "_daily_reference_start": start}
    return get_extension(name).compute(series, params)[f"{name}_{days}"]


def test_new_chart_opens_with_unshaded_amber_five_day_moving_average_first(
    open_chart: tuple[Callable[[], MainWindow], _AdjustedSource], qtbot: QtBot,
) -> None:
    open_window, _ = open_chart
    window = open_window()
    _settled(qtbot, window)
    chart = window._single_pane._chart
    key = "five_day_moving_average"
    assert [(name, label.text()) for name, label in chart.legend._labels.items()][:3] == [
        (key, "5-Day Moving Average"), ("sma_20", "Daily SMA 20"), ("sma_50", "Daily SMA 50"),
    ]
    assert "sma_5" not in chart.legend._labels
    drawn = chart.plot_manager._drawn[key]
    pen = drawn[SeriesRender].item.opts["pen"]
    assert (pen.color().name(), pen.style(), pen.widthF()) == ("#ffa500", Qt.PenStyle.SolidLine, 1.0)
    assert FillBetweenRender not in drawn


def test_daily_average_defaults_and_per_line_config_survive_chart_loads(
    open_chart: tuple[Callable[[], MainWindow], _AdjustedSource],
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_window, source = open_chart
    window = open_window()
    plots = _capture_plots(window, monkeypatch)
    request = window._single_pane._load_state.current_request
    assert request is not None and request.lookback_bars == 50
    assert [
        state.params["smooth_intraday"] for state in window._single_pane._state.extensions if state.name == "sma"
    ] == [True, True]

    window._on_timeframe_changed(Timeframe.MIN30)
    _settled(qtbot, window)
    request = window._single_pane._load_state.current_request
    assert request is not None and request.lookback_bars == 65
    fetches = {(start, end) for tf, start, end in source.calls if tf == Timeframe.MIN30}
    end = max(end for _, end in fetches)
    floor = history_policy.history_start(Timeframe.MIN30, window._selected_route.aggregator, end, US_EQUITY)
    recent_start = history_policy.recent_history_start(Timeframe.MIN30, floor, end, 65, hours=US_EQUITY)
    page_span = source.history_page_span(Timeframe.MIN30)
    assert page_span is not None and set(history_chunks(recent_start, end, page_span)) <= fetches

    for days in (20, 50):
        key = f"sma_{days}"
        assert key in window._single_pane._chart.plot_manager.active_series_keys()
        np.testing.assert_array_equal(plots[key], _compute(window, "sma", days, True))
        assert np.any(np.abs(plots[key] - _compute(window, "sma", days, False)) > 0)
        _smoothing_dialog(window, monkeypatch, key, True)

    _smoothing_dialog(window, monkeypatch, get_extension("sma").label(), True, add=True, days=10)
    np.testing.assert_array_equal(plots["sma_10"], _compute(window, "sma", 10, True))
    assert np.any(np.abs(plots["sma_10"] - _compute(window, "sma", 10, False)) > 0)

    _smoothing_dialog(window, monkeypatch, get_extension("ema").label(), False, add=True)
    np.testing.assert_array_equal(plots["ema_20"], _compute(window, "ema", 20, False))
    assert np.any(np.abs(plots["ema_20"] - _compute(window, "ema", 20, True)) > 0)
    _smoothing_dialog(window, monkeypatch, "ema_20", False)

    before = plots.copy()
    _smoothing_dialog(window, monkeypatch, "sma_20", True, change=True)
    assert set(window._single_pane._chart.plot_manager._active_keys(SeriesRender)) == before.keys()
    np.testing.assert_array_equal(plots["sma_20"], _compute(window, "sma", 20, False))
    for key in before.keys() - {"sma_20"}:
        np.testing.assert_array_equal(plots[key], before[key])

    for timeframe in (Timeframe.DAILY, Timeframe.WEEKLY):
        window._on_timeframe_changed(timeframe)
        _settled(qtbot, window)
        for key in ("sma_20", "ema_20"):
            before_bits = plots[key].view(np.uint64)
            assert np.isfinite(plots[key]).any()
            _smoothing_dialog(window, monkeypatch, key, False, change=True)
            np.testing.assert_array_equal(plots[key].view(np.uint64), before_bits)
            _smoothing_dialog(window, monkeypatch, key, True, change=True)

    window._on_timeframe_changed(Timeframe.MIN30)
    _settled(qtbot, window)
    np.testing.assert_array_equal(plots["sma_20"], _compute(window, "sma", 20, False))
    _smoothing_dialog(window, monkeypatch, "sma_20", False)

    original_symbol = window._single_pane._state.symbol
    assert original_symbol is not None
    window._on_symbol_changed("QQQ" if original_symbol != "QQQ" else "SPY")
    _settled(qtbot, window)
    for days in (20, 50):
        np.testing.assert_array_equal(plots[f"sma_{days}"], _compute(window, "sma", days, True))
    _smoothing_dialog(window, monkeypatch, "sma_20", True)

    window._on_symbol_changed(original_symbol)
    _settled(qtbot, window)
    np.testing.assert_array_equal(plots["sma_20"], _compute(window, "sma", 20, False))
    _smoothing_dialog(window, monkeypatch, "sma_20", False)


def test_initial_probe_uses_same_defaults_in_fetch_render_and_configure(
    open_chart: tuple[Callable[[], MainWindow], _AdjustedSource],
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = ["solid", "dash"]
    default_style = ChoiceParam("solid", options)
    override_style = ChoiceParam("dash", options)

    class Probe(ChartExtension):
        def name(self) -> str:
            return "initial_defaults_probe"

        def label(self) -> str:
            return "Initial Defaults Probe"

        def default_params(self) -> dict[str, Any]:
            return {"level": 17, "offset": 1, "line_style": default_style}

        def lookback_periods(self, params: dict[str, Any]) -> int:
            return int(params["level"])

        def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
            offset = int(params["offset"])
            return {f"{self.name()}_{offset}": np.full(len(series.bars), params["level"] + offset, dtype=float)}

    register_extension(Probe)
    name = Probe().name()

    class InvalidDefaults(Probe):
        def name(self) -> str:
            return "initial_invalid_defaults"

    invalid_name = InvalidDefaults().name()
    register_extension(InvalidDefaults)

    def invalid_defaults(self: InvalidDefaults) -> dict[str, Any]:
        return {**Probe.default_params(self), 0: True}  # type: ignore[dict-item]

    monkeypatch.setattr(InvalidDefaults, "default_params", invalid_defaults)
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [
        (name, {"offset": 2}), (name, {"offset": 3, "line_style": override_style}),
        (invalid_name, {"offset": 4}), ("initial_unregistered", {}),
    ])
    open_window, _source = open_chart
    window = open_window()
    assert is_disabled(invalid_name)
    startup = [state for state in window._single_pane._state.extensions if state.name == name]
    assert [state.params["level"] for state in startup] == [17, 17]
    request = window._single_pane._load_state.current_request
    assert request is not None and request.lookback_bars == 17
    plots = _capture_plots(window, monkeypatch)
    _settled(qtbot, window)
    assert set(plots) == {f"{name}_2", f"{name}_3"}
    first_symbol = [state for state in window._single_pane._state.extensions if state.name == name]
    dialog_params: list[dict[str, Any]] = []

    def inspect(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        dialog_params.append(dialog.result_params())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ExtensionConfigDialog, "exec", inspect)
    for offset, style in ((2, "solid"), (3, "dash")):
        key = f"{name}_{offset}"
        assert key in window._single_pane._chart.plot_manager.active_series_keys()
        _legend_click(window, monkeypatch, key, "Configure...")
        (params,) = dialog_params
        dialog_params.clear()
        assert params["line_style"].value == style
        assert params["offset"] == offset
        assert params["level"] == 17
        np.testing.assert_array_equal(plots[key], params["level"] + params["offset"])

    first_symbol[0].params["line_style"].options.append("dot")
    assert first_symbol[1].params["line_style"].options == ["solid", "dash"]
    first_symbol[1].params["line_style"].options.append("dot")
    assert options == ["solid", "dash"]
    assert [state.params["line_style"].options for state in startup] == [["solid", "dash"]] * 2
    window._on_symbol_changed("QQQ" if window._single_pane._state.symbol != "QQQ" else "SPY")
    _settled(qtbot, window)
    arriving = [state for state in window._single_pane._state.extensions if state.name == name]
    assert [state.params["line_style"].options for state in arriving] == [["solid", "dash"]] * 2
