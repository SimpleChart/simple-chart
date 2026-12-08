from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PyQt6.QtGui import QAction, QColor
from PyQt6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QMenu, QSpinBox, QWidget,
)

import app.controller as controller
from app.controller import MainWindow
from app.extension_config import ColorButton, ExtensionConfigDialog
from data.models import Timeframe
from simplechart.api import (
    ChartExtension, ChartExtensionRender, ChoiceParam, FloatParam, OHLCVSeries, SeriesRender,
    get_extension,
)
from simplechart.extensions import _registry
from test_basis_change import (
    _AdjustedSource,
    _SYMBOL,
    _window,
)
from test_day_based_indicators_integration import _daily


@pytest.fixture
def window(qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    return _window(qtbot, tmp_path / "chart.db", monkeypatch, _AdjustedSource(None))


@pytest.fixture
def messages(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    shown: list[str] = []

    def show_message(_parent: QWidget | None, _title: str, message: str) -> None:
        shown.append(message)

    monkeypatch.setattr(controller, "show_information", show_message)
    return shown


def _select_add_menu_item(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    def select(menu: QMenu, *_args: object) -> QAction:
        return next(action for action in menu.actions() if action.text() == label)

    monkeypatch.setattr(QMenu, "exec", select)


def _render(window: MainWindow, series: OHLCVSeries) -> None:
    window._single_pane._state.symbol = series.symbol
    window._single_pane._state.timeframe = series.timeframe
    window._single_pane._load_state.replace_displayed_series(series)
    window._single_pane._render(series)


def _render_daily(window: MainWindow) -> None:
    _render(window, OHLCVSeries(_SYMBOL, Timeframe.DAILY, [
        _daily(date(2025, 11, 25), 10), _daily(date(2025, 11, 26), 20),
    ]))


@pytest.mark.parametrize("name", ["sma", "ema"])
def test_main_window_rejects_duplicate_add_even_with_smoothing_enabled(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str], name: str,
) -> None:
    _render_daily(window)
    _select_add_menu_item(monkeypatch, get_extension(name).label())

    def accept(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        assert list(dialog.result_params())[-2:] == ["line_style", "smooth_intraday"]
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox is not None
        checkbox.setChecked(bool(window._single_pane._state.extensions))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    window._single_pane._extensions.on_add_extension()
    (existing,) = window._single_pane._state.extensions
    key = f"{name}_{existing.params['days']}"
    label = f"Daily {name.upper()} {existing.params['days']}"
    legend_entry = window._single_pane._chart.legend._labels[key]
    drawn = window._single_pane._chart.plot_manager._drawn
    plot = drawn[key][SeriesRender].item
    params = existing.params.copy()

    window._single_pane._extensions.on_add_extension()

    assert window._single_pane._state.extensions == [existing]
    assert existing.params == params
    assert window._single_pane._chart.legend._labels == {key: legend_entry}
    assert {
        key: items[SeriesRender].item for key, items in drawn.items() if SeriesRender in items
    } == {key: plot}
    assert messages == [
        f"{label} is already on this chart. Use Configure on it to change its settings.",
    ]


def test_main_window_rejects_configure_collision_and_accepts_color_and_days_edits(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str],
) -> None:
    _render_daily(window)
    _select_add_menu_item(monkeypatch, get_extension("sma").label())
    days = 50

    def change_days(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        field = dialog.findChild(QSpinBox)
        assert field is not None
        field.setValue(days)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", change_days)
    window._single_pane._extensions.on_add_extension()
    days = 200
    window._single_pane._extensions.on_add_extension()
    first, second = window._single_pane._state.extensions
    first_params, second_params = first.params.copy(), second.params.copy()
    labels = window._single_pane._chart.legend._labels.copy()

    window._single_pane._extensions.on_extension_configure("sma_50")

    assert window._single_pane._state.extensions == [first, second]
    assert first.params == first_params and second.params == second_params
    assert window._single_pane._chart.legend._labels == labels
    assert len(messages) == 1 and messages[0].startswith("Daily SMA 200 is already on this chart.")

    def pick_color(*_args: object) -> QColor:
        return QColor("#123456")

    def change_color(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        field = dialog.findChild(ColorButton)
        assert field is not None
        field.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QColorDialog, "getColor", pick_color)
    monkeypatch.setattr(ExtensionConfigDialog, "exec", change_color)
    window._single_pane._extensions.on_extension_configure("sma_50")

    assert first.params == first_params | {"color": "#123456"}
    assert second.params == second_params
    assert window._single_pane._chart.legend._labels == labels
    assert len(messages) == 1

    days = 75
    monkeypatch.setattr(ExtensionConfigDialog, "exec", change_days)
    window._single_pane._extensions.on_extension_configure("sma_50")

    assert first.params == first_params | {"color": "#123456", "days": 75}
    assert second.params == second_params
    assert set(window._single_pane._chart.legend._labels) == {"sma_75", "sma_200"}
    assert len(messages) == 1


class BoundedIndicator(ChartExtension):
    def name(self) -> str:
        return "bounded_fixture"

    def label(self) -> str:
        return "Bounded Fixture"

    def default_params(self) -> dict[str, Any]:
        return {
            "method": ChoiceParam("first", ["first", "second"]),
            "opacity": FloatParam(50.0, minimum=0.0, maximum=100.0, step=0.125, decimals=3),
        }

    def identity_params(self) -> tuple[str, ...]:
        return ("method", "opacity")

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        values = np.full(len(series.bars), 10.0)
        method = params["method"]
        opacity = params["opacity"]
        key = (
            f"{self.name()}_{method.value if isinstance(method, ChoiceParam) else method}_"
            f"{float(opacity.value if isinstance(opacity, FloatParam) else opacity)}"
        )
        return {f"{key}_ref_guide": values, key: values}

    def render(self, series: OHLCVSeries, params: dict[str, Any]) -> ChartExtensionRender:
        render = super().render(series, params)
        for line in render.series:
            if not line.reference:
                line.label = "Bounded Line"
        return render


@pytest.fixture
def bounded_indicator(monkeypatch: pytest.MonkeyPatch) -> BoundedIndicator:
    fixture = BoundedIndicator()
    monkeypatch.setitem(_registry._registry, fixture.name(), BoundedIndicator)
    monkeypatch.setitem(_registry._labels, fixture.name(), fixture.label())
    return fixture


@pytest.mark.parametrize("drawn", [False, True])
def test_main_window_checks_declared_identity_without_compute_render_or_chart_data(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str],
    bounded_indicator: BoundedIndicator, drawn: bool,
) -> None:
    if drawn:
        _render_daily(window)
    else:
        assert window._single_pane._current_series is None
    _select_add_menu_item(monkeypatch, bounded_indicator.label())

    def accept(_dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    window._single_pane._extensions.on_add_extension()
    (existing,) = window._single_pane._state.extensions
    # Use the same values in the opposite wrapped/plain form from the dialog.
    existing.params = {"method": "first", "opacity": FloatParam(50.0, maximum=200.0)}
    params = existing.params.copy()
    labels = window._single_pane._chart.legend._labels.copy()
    assert bool(labels) == drawn

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("duplicate detection must not access bars, compute, or render")

    monkeypatch.setattr(window._cache, "get_bars", fail)
    monkeypatch.setattr(BoundedIndicator, "compute", fail)
    monkeypatch.setattr(BoundedIndicator, "render", fail)
    window._single_pane._extensions.on_add_extension()

    assert window._single_pane._state.extensions == [existing]
    assert existing.params == params
    assert window._single_pane._chart.legend._labels == labels
    label = "Bounded Line" if drawn else bounded_indicator.label()
    assert messages == [f"{label} is already on this chart. Use Configure on it to change its settings."]


@pytest.mark.parametrize("drawn", [False, True])
def test_main_window_rejects_second_pivot_points_with_different_method(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str], drawn: bool,
) -> None:
    if drawn:
        _render_daily(window)
    _select_add_menu_item(monkeypatch, "Daily Pivot Points")
    method = "standard"

    def accept(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        field = dialog.findChild(QComboBox)
        assert field is not None
        field.setCurrentText(method)
        assert field.currentText() == method
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    window._single_pane._extensions.on_add_extension()
    (existing,) = window._single_pane._state.extensions
    assert ("pivot_points" in window._single_pane._chart.legend._labels) == drawn
    method = "fibonacci"
    window._single_pane._extensions.on_add_extension()

    assert window._single_pane._state.extensions == [existing]
    assert existing.params["method"].value == "standard"
    assert messages == [
        "Daily Pivot Points is already on this chart. Use Configure on it to change its settings.",
    ]


@pytest.mark.parametrize("drawn", [False, True])
def test_main_window_rejects_same_days_when_hidden_or_before_chart_loads(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str], drawn: bool,
) -> None:
    if drawn:
        _render_daily(window)
    _select_add_menu_item(monkeypatch, get_extension("sma").label())

    def accept(_dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    window._single_pane._extensions.on_add_extension()
    (existing,) = window._single_pane._state.extensions
    if drawn:
        window._single_pane._extensions.on_extension_toggled("sma_50")
        assert not existing.visible
    else:
        assert window._single_pane._current_series is None
        assert existing.series_keys == []

    window._single_pane._extensions.on_add_extension()

    assert window._single_pane._state.extensions == [existing]
    label = "Daily SMA 50" if drawn else get_extension("sma").label()
    assert messages == [f"{label} is already on this chart. Use Configure on it to change its settings."]


def test_main_window_reopens_bounded_float_with_limits_and_plain_saved_values(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, bounded_indicator: BoundedIndicator,
) -> None:
    _render_daily(window)
    _select_add_menu_item(monkeypatch, bounded_indicator.label())
    previous, selected = 50.0, 42.125

    def accept(dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        field = dialog.findChild(QDoubleSpinBox)
        assert field is not None
        assert (field.minimum(), field.maximum()) == (0.0, 100.0)
        assert (field.singleStep(), field.decimals()) == (0.125, 3)
        assert field.value() == previous
        field.setValue(selected)
        assert field.value() == selected
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    window._single_pane._extensions.on_add_extension()
    (existing,) = window._single_pane._state.extensions
    assert type(existing.params["opacity"]) is float and existing.params["opacity"] == selected

    for endpoint in (0.0, 100.0):
        previous, selected = selected, endpoint
        (key,) = window._single_pane._chart.legend._labels
        window._single_pane._extensions.on_extension_configure(key)
        assert type(existing.params["opacity"]) is float and existing.params["opacity"] == endpoint


def test_main_window_allows_add_with_no_series(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, messages: list[str],
) -> None:
    _select_add_menu_item(monkeypatch, get_extension("sma").label())

    def accept(_dialog: ExtensionConfigDialog) -> QDialog.DialogCode:
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ExtensionConfigDialog, "exec", accept)
    assert window._single_pane._current_series is None
    window._single_pane._extensions.on_add_extension()

    (added,) = window._single_pane._state.extensions
    assert added.name == "sma"
    assert messages == []
