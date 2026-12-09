from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QFormLayout, QLabel
from pytestqt.qtbot import QtBot

import test_live_refresh as live
from app.controller import MainWindow
from app.extension_config import ExtensionConfigDialog
from providers.yahoo import PROVIDER as YAHOO
from simplechart.api import (
    Bar, ChartExtension, ChoiceParam, FillBetweenRender, LINE_STYLE_OPTIONS, OHLCVSeries,
    SeriesRender, Timeframe, get_extension,
)
from test_basis_change import _settled, _show
from test_controller_render import render_window as render_window
from test_day_based_indicators_integration import _capture_plots
from test_duplicate_line_guard import _render, window as window
from test_fill_between import _fill_item, _paint
from test_period_model_ui import _accept, _add, _legend_click, _period, _switch

_KEY = "five_day_moving_average"
_LABEL = "5-Day Moving Average"
_GREEN = "#5CC058"
_YELLOW = "#FFF54E"
_RED = "#FC3E5F"
_ET = ZoneInfo("America/New_York")


def _shading_on(dialog: ExtensionConfigDialog) -> None:
    checkbox = dialog.findChild(QCheckBox)
    assert checkbox is not None
    checkbox.setChecked(True)


@pytest.fixture
def indicator() -> ChartExtension:
    return get_extension(_KEY)


def _bar(timestamp: datetime, close: float) -> Bar:
    return Bar(timestamp, close, close, close, close, 0)


def _series(closes: Sequence[float], timeframe: Timeframe = Timeframe.MIN65) -> OHLCVSeries:
    first = datetime(2026, 9, 16, 13, 30, tzinfo=UTC)
    step = timedelta(minutes=timeframe.minutes or 1440)
    return OHLCVSeries("XBI", timeframe, [
        _bar(first + i * step, close) for i, close in enumerate(closes)
    ])


@pytest.mark.parametrize(("symbol", "timeframe", "period"), [
    ("XBI", Timeframe.MIN5, 390),
    ("XBI", Timeframe.MIN15, 130),
    ("XBI", Timeframe.MIN30, 65),
    ("XBI", Timeframe.MIN39, 50),
    ("XBI", Timeframe.MIN65, 30),
    ("ES=F", Timeframe.MIN15, 460),
    ("BTC-USD", Timeframe.MIN15, 480),
])
def test_window_uses_timeframe_and_declared_hours(
    indicator: ChartExtension, symbol: str, timeframe: Timeframe, period: int,
) -> None:
    series = replace(
        _series(range(1, 482), timeframe), symbol=symbol, hours=YAHOO.trading_hours(symbol),
    )
    line = indicator.compute(series, indicator.default_params())[_KEY]
    assert np.isnan(line[:period - 1]).all()
    assert line[period - 1] == (1 + period) / 2


@pytest.mark.parametrize(("count", "expected_values", "expected_colors"), [
    (0, [], []),
    (29, [np.nan] * 29, [None] * 29),
    (30, [np.nan] * 29 + [15.5], [None] * 30),
    (32, [np.nan] * 29 + [15.5, 16.5, 17.5], [None] * 30 + [_GREEN, _GREEN]),
])
def test_mean_and_warmup(
    indicator: ChartExtension, count: int, expected_values: list[float], expected_colors: list[str | None],
) -> None:
    params = indicator.default_params() | {"show_shading": True}
    series = _series(range(1, count + 1))
    values = indicator.compute(series, params)
    assert list(values) == [_KEY]
    np.testing.assert_array_equal(values[_KEY], expected_values)

    render = indicator.render(series, params)
    (line,) = render.series
    (fill,) = render.fills
    assert line.key == fill.key == _KEY
    np.testing.assert_array_equal(line.values, expected_values)
    np.testing.assert_array_equal(fill.color, expected_colors)


@pytest.mark.parametrize(("outgoing", "close", "color"), [
    (90.0, 105.0, _GREEN),  # above and rising
    (110.0, 95.0, _RED),  # below and falling
    (110.0, 105.0, _YELLOW),  # above and falling
    (90.0, 95.0, _YELLOW),  # below and rising
    (105.0, 105.0, _YELLOW),  # above and flat
    (90.18, 90.18, _YELLOW),  # below and flat, with rounding in the means
    (90.0, 100.0, _YELLOW),  # on the line and rising
    (90.0, 100.0 + 0.9e-8, _YELLOW),  # inside the relative tolerance
    (90.0, 100.0 + 1.1e-8, _GREEN),  # outside the relative tolerance
])
def test_shading_color_by_position_and_direction(
    indicator: ChartExtension, outgoing: float, close: float, color: str,
) -> None:
    series = _series([outgoing, *[100.0] * 29, close])
    (fill,) = indicator.render(series, indicator.default_params() | {"show_shading": True}).fills
    np.testing.assert_array_equal(fill.color, [None] * 30 + [color])


def test_shading_direction_can_flip_on_one_bar(indicator: ChartExtension) -> None:
    # The last mean falls from the preceding bar but remains above the mean two bars back.
    series = _series([90.0, 98.0, *[100.0] * 28, 130.0, 90.0])
    (fill,) = indicator.render(series, indicator.default_params() | {"show_shading": True}).fills
    np.testing.assert_array_equal(fill.color, [None] * 30 + [_GREEN, _RED])


def test_shading_requires_two_finite_line_values(indicator: ChartExtension) -> None:
    series = _series([np.nan, *[100.0] * 29, 105.0, 106.0, np.nan])
    (fill,) = indicator.render(series, indicator.default_params() | {"show_shading": True}).fills
    np.testing.assert_array_equal(fill.color, [None] * 31 + [_GREEN, None])


def test_half_day_does_not_shorten_the_bar_window(indicator: ChartExtension) -> None:
    sessions = [
        (date(2026, 11, 25), 6), (date(2026, 11, 27), 4), (date(2026, 11, 30), 6),
        (date(2026, 12, 1), 6), (date(2026, 12, 2), 6), (date(2026, 12, 3), 3),
    ]
    stamps = [
        (datetime.combine(day, time(9, 30), _ET) + timedelta(minutes=65 * i)).astimezone(UTC)
        for day, count in sessions for i in range(count)
    ]
    bars = [_bar(stamp, close) for stamp, close in zip(
        stamps, [50.0, *[100.0] * 28, 130.0, 140.0], strict=True,
    )]
    params = indicator.default_params() | {"show_shading": True}
    render = indicator.render(OHLCVSeries("XBI", Timeframe.MIN65, bars), params)
    (line,) = render.series
    (fill,) = render.fills
    np.testing.assert_array_equal(line.values, [np.nan] * 29 + [2980 / 30, 3070 / 30])
    np.testing.assert_array_equal(fill.color, [None] * 30 + [_GREEN])


def test_xbi_65m_golden_colors(indicator: ChartExtension) -> None:
    # Yahoo XBI 65m closes, September 16–24, 2026.
    rows = [
        (1789565400000, 154.7100067138672),
        (1789569300000, 155.1649932861328),
        (1789573200000, 155.22000122070312),
        (1789577100000, 154.98500061035156),
        (1789581000000, 154.2899932861328),
        (1789584900000, 154.1699981689453),
        (1789651800000, 159.72000122070312),
        (1789655700000, 159.33999633789062),
        (1789659600000, 158.17999267578125),
        (1789663500000, 157.5800018310547),
        (1789667400000, 158.1199951171875),
        (1789671300000, 158.25999450683594),
        (1789738200000, 156.9499969482422),
        (1789742100000, 157.15499877929688),
        (1789746000000, 156.39999389648438),
        (1789749900000, 156.52000427246094),
        (1789753800000, 156.67999267578125),
        (1789757700000, 156.61000061035156),
        (1789997400000, 159.08999633789062),
        (1790001300000, 158.41000366210938),
        (1790005200000, 157.8699951171875),
        (1790009100000, 157.94000244140625),
        (1790013000000, 158.0399932861328),
        (1790016900000, 158.22000122070312),
        (1790083800000, 160.10000610351562),
        (1790087700000, 161.75999450683594),
        (1790091600000, 161.3699951171875),
        (1790095500000, 161.47000122070312),
        (1790099400000, 162.22000122070312),
        (1790103300000, 161.9199981689453),
        (1790170200000, 158.97500610351562),
        (1790174100000, 156.08999633789062),
        (1790178000000, 155.1699981689453),
        (1790181900000, 155.2899932861328),
        (1790185800000, 155.51290893554688),
        (1790189700000, 155.25),
        (1790256600000, 155.50999450683594),
        (1790260500000, 152.6699981689453),
        (1790264400000, 154.5449981689453),
        (1790268300000, 154.1699981689453),
        (1790272200000, 156.61000061035156),
        (1790276100000, 155.97000122070312),
    ]
    bars = [_bar(datetime.fromtimestamp(ms / 1000, UTC), close) for ms, close in rows]
    params = indicator.default_params() | {"show_shading": True}
    (fill,) = indicator.render(OHLCVSeries("XBI", Timeframe.MIN65, bars), params).fills
    colors_by_day: dict[date, list[str]] = {}
    for bar, color in zip(bars, fill.color, strict=True):
        if color is not None:
            colors_by_day.setdefault(bar.timestamp.astimezone(_ET).date(), []).append(color)
    assert colors_by_day == {
        date(2026, 9, 23): [_GREEN, _YELLOW, _RED, _YELLOW, _YELLOW, _YELLOW],
        date(2026, 9, 24): [_RED] * 6,
    }


def test_daily_line_matches_five_displayed_closes_and_daily_sma(
    render_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    series = _series([110, 97, 108, 101, 106, 125, 104, 98], Timeframe.DAILY)
    _render(render_window, series)
    plots = _capture_plots(render_window, monkeypatch)
    _accept(monkeypatch, _LABEL)
    _add(render_window, monkeypatch, _LABEL)
    sma_label = "Daily Simple Moving Average"
    _accept(monkeypatch, sma_label, _period(5, "Days"))
    _add(render_window, monkeypatch, sma_label)

    closes = [bar.close for bar in series.bars]
    expected = [np.nan] * 4 + [sum(closes[i - 4:i + 1]) / 5 for i in range(4, len(closes))]
    np.testing.assert_array_equal(plots[_KEY], expected)
    np.testing.assert_allclose(plots[_KEY], plots["sma_5"], rtol=1e-9, atol=0)


def test_daily_shading_starts_on_sixth_bar(indicator: ChartExtension) -> None:
    series = _series(range(100, 108), Timeframe.DAILY)
    params = indicator.default_params() | {"show_shading": True}
    (fill,) = indicator.render(series, params).fills
    np.testing.assert_array_equal(fill.color, [None] * 5 + [_GREEN] * 3)


def test_weekly_line_is_all_nan_without_fill_even_with_shading(indicator: ChartExtension) -> None:
    series = _series(range(100, 132), Timeframe.WEEKLY)
    params = indicator.default_params() | {"show_shading": True}
    render = indicator.render(series, params)
    (line,) = render.series
    np.testing.assert_array_equal(line.values, [np.nan] * len(series.bars))
    assert render.fills == []


def test_switching_from_daily_to_weekly_removes_shading(
    window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _show(qtbot, window, Timeframe.DAILY)
    _accept(monkeypatch, _LABEL, _shading_on)
    _add(window, monkeypatch, _LABEL)
    fill = _fill_item(window, _KEY)
    assert fill.scene() is not None

    _switch(window, qtbot, Timeframe.WEEKLY)

    assert fill.scene() is None
    drawn = window._single_pane._chart.plot_manager.drawn_renders()
    assert (_KEY, FillBetweenRender) not in drawn


def test_render_settings(indicator: ChartExtension) -> None:
    series = _series([90.0, 110.0, 90.0, *[100.0] * 27, 125.0, 75.0, 95.0])
    params = indicator.default_params() | {
        "color": "#123456", "line_width": 3.5, "line_style": ChoiceParam("dash", LINE_STYLE_OPTIONS),
        "up_color": "#234567", "mixed_color": "#345678", "down_color": "#456789", "show_shading": True,
    }
    render = indicator.render(series, params)
    (line,) = render.series
    (fill,) = render.fills
    assert (line.color, line.line_width, line.line_style) == ("#123456", 3.5, "dash")
    assert fill.opacity == 0.30
    np.testing.assert_array_equal(fill.color, [None] * 30 + ["#234567", "#456789", "#345678"])

    saved = indicator.render(series, params | {"shading_opacity": 30.0})
    assert saved.fills[0].opacity == 0.30
    unshaded = indicator.render(series, params | {"show_shading": False})
    assert unshaded.fills == []
    np.testing.assert_array_equal(unshaded.series[0].values, line.values)


def test_first_visible_bar_matches_full_history(indicator: ChartExtension) -> None:
    params = indicator.default_params() | {"show_shading": True}
    assert indicator.history_lookback_days(params) == 5
    full = _series(range(100, 450))
    short = replace(full, bars=full.bars[-(200 + 30):])
    full_render = indicator.render(full, params)
    short_render = indicator.render(short, params)
    assert short_render.series[0].values[-200] == full_render.series[0].values[-200] == 235.5
    full_colors = np.asarray(full_render.fills[0].color)
    short_colors = np.asarray(short_render.fills[0].color)
    assert short_colors[-200] == full_colors[-200] == _GREEN


def test_add_indicator_draws_line_and_shading(
    render_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _render(render_window, _series(range(100, 140)))
    _accept(monkeypatch, _LABEL, _shading_on)
    _add(render_window, monkeypatch, _LABEL)

    chart = render_window._single_pane._chart
    line = chart.plot_manager._drawn[_KEY][SeriesRender].item
    fill = _fill_item(render_window, _KEY)
    assert {key: label.text() for key, label in chart.legend._labels.items()} == {_KEY: _LABEL}
    assert line.scene() is fill.scene() is chart.plot_manager._price_panel.ax.scene()
    assert line.isVisible() and fill.isVisible()
    _paint(fill)
    (shading,) = fill._paths
    assert shading[0].name() == _GREEN.lower()


@pytest.mark.live_polling
def test_live_refresh_changes_forming_bar_shading(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = live._live_window(qtbot, tmp_path, monkeypatch, live._LiveSource())
    _accept(monkeypatch, _LABEL, _shading_on)
    _add(window, monkeypatch, _LABEL)

    def forming_close(end: datetime) -> float:
        return 50.0 if end.minute == 41 else 550.0

    monkeypatch.setattr(live, "_forming_close", forming_close)
    before = live._poll(qtbot, window, live._at(10, 41), monkeypatch)
    fill = _fill_item(window, _KEY)
    _paint(fill)
    assert [color.name() for color, path in fill._paths if path.boundingRect().right() == len(before) - 1] == [
        _RED.lower(),
    ]

    after = live._poll(qtbot, window, live._at(10, 43), monkeypatch)
    assert before[:-1] == after[:-1] and before[-1].timestamp == after[-1].timestamp
    assert (before[-1].close, after[-1].close) == (50.0, 550.0)
    fill = _fill_item(window, _KEY)
    _paint(fill)
    assert [color.name() for color, path in fill._paths if path.boundingRect().right() == len(after) - 1] == [
        _GREEN.lower(),
    ]


@pytest.mark.live_polling
def test_daily_poll_updates_forming_bar_average_and_shading(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, shown = live._live_window(qtbot, tmp_path, monkeypatch, live._LiveSource(), Timeframe.DAILY)
    assert shown[-1].timestamp == datetime.combine(live._MONDAY, time(0), tzinfo=live.ET)
    plots = _capture_plots(window, monkeypatch)
    _accept(monkeypatch, _LABEL, _shading_on)
    _add(window, monkeypatch, _LABEL)
    before = plots[_KEY][-1]
    fill = _fill_item(window, _KEY)
    _paint(fill)
    assert [color.name() for color, path in fill._paths if path.boundingRect().right() == len(shown) - 1] == [
        _GREEN.lower(),
    ]

    monkeypatch.setattr(live, "_forming_close", lambda _end: 50.0)
    bars = live._poll(qtbot, window, live._at(11, 7), monkeypatch)

    assert bars[:-1] == shown[:-1] and bars[-1].timestamp == shown[-1].timestamp
    assert bars[-1].close == 50.0
    assert plots[_KEY][-1] - before == pytest.approx((bars[-1].close - shown[-1].close) / 5)
    fill = _fill_item(window, _KEY)
    _paint(fill)
    assert [color.name() for color, path in fill._paths if path.boundingRect().right() == len(bars) - 1] == [
        _RED.lower(),
    ]


def test_configure_enables_and_removes_shading_across_visibility_toggles(
    render_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _render(render_window, _series(range(100, 140)))
    _accept(monkeypatch, _LABEL)
    _add(render_window, monkeypatch, _LABEL)
    drawn = render_window._single_pane._chart.plot_manager._drawn
    assert FillBetweenRender not in drawn[_KEY]

    def toggle_shading(dialog: ExtensionConfigDialog) -> None:
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox is not None
        checkbox.click()

    _accept(monkeypatch, _LABEL, toggle_shading)
    _legend_click(render_window, monkeypatch, _KEY, "Configure...")
    fill = _fill_item(render_window, _KEY)
    _paint(fill)
    assert fill.scene() is not None and fill._paths

    _legend_click(render_window, monkeypatch, _KEY, "Configure...")
    assert fill.scene() is None
    line = drawn[_KEY][SeriesRender].item
    _legend_click(render_window, monkeypatch, _KEY)
    assert not line.isVisible() and FillBetweenRender not in drawn[_KEY]
    _legend_click(render_window, monkeypatch, _KEY)
    assert line.isVisible() and FillBetweenRender not in drawn[_KEY]

    def check_saved(dialog: ExtensionConfigDialog) -> None:
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox is not None and not checkbox.isChecked()

    _accept(monkeypatch, _LABEL, check_saved)
    _legend_click(render_window, monkeypatch, _KEY, "Configure...")
    assert FillBetweenRender not in drawn[_KEY]


def test_symbol_round_trip_restores_settings_and_visibility_then_remove_clears_scene(
    window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _show(qtbot, window, Timeframe.MIN30)
    chart = window._single_pane._chart

    def set_opacity(dialog: ExtensionConfigDialog) -> None:
        _shading_on(dialog)
        form = dialog.findChild(QFormLayout)
        assert form is not None
        for field in dialog.findChildren(QDoubleSpinBox):
            label = form.labelForField(field)
            if isinstance(label, QLabel) and label.text() == "Shading Opacity":
                field.setValue(65.0)
                return
        pytest.fail("Shading Opacity field is missing")

    _accept(monkeypatch, _LABEL, set_opacity)
    _add(window, monkeypatch, _LABEL)
    _legend_click(window, monkeypatch, _KEY)

    window._on_symbol_changed("QQQ")
    _settled(qtbot, window)
    assert _KEY not in chart.legend._labels
    window._on_symbol_changed("XBI")
    _settled(qtbot, window)

    line = chart.plot_manager._drawn[_KEY][SeriesRender].item
    fill = _fill_item(window, _KEY)
    assert not line.isVisible() and not fill.isVisible()
    _legend_click(window, monkeypatch, _KEY)
    assert line.isVisible() and fill.isVisible()
    _paint(fill)
    assert fill._paths and fill._paths[0][0].alphaF() == pytest.approx(0.65, abs=1e-5)
    _legend_click(window, monkeypatch, _KEY, "Remove")
    assert line.scene() is None and fill.scene() is None
    assert _KEY not in chart.legend._labels


def test_daily_sma_5_coexists_with_independent_settings_and_removal(
    window: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _show(qtbot, window, Timeframe.MIN30)
    plots = _capture_plots(window, monkeypatch)
    sma_label = "Daily Simple Moving Average"
    _accept(monkeypatch, sma_label, _period(5, "Days"))
    _add(window, monkeypatch, sma_label)
    _accept(monkeypatch, _LABEL, _shading_on)
    _add(window, monkeypatch, _LABEL)

    chart = window._single_pane._chart
    assert chart.legend._labels["sma_5"].text() == "Daily SMA 5"
    assert chart.legend._labels[_KEY].text() == _LABEL
    drawn = chart.plot_manager._drawn
    sma = drawn["sma_5"][SeriesRender].item
    trend = drawn[_KEY][SeriesRender].item
    fill = _fill_item(window, _KEY)
    sma_before, trend_before = plots["sma_5"], plots[_KEY]
    assert np.isfinite(sma_before[-1]) and np.isfinite(trend_before[-1])
    _accept(monkeypatch, sma_label, _period(6, "Days", default=5))
    _legend_click(window, monkeypatch, "sma_5", "Configure...")
    assert sma.scene() is None and chart.legend._labels["sma_6"].text() == "Daily SMA 6"
    assert np.isfinite(plots["sma_6"][-1]) and plots["sma_6"][-1] != sma_before[-1]
    np.testing.assert_array_equal(plots[_KEY], trend_before)
    assert drawn[_KEY][SeriesRender].item is trend and _fill_item(window, _KEY) is fill

    sma = drawn["sma_6"][SeriesRender].item
    _legend_click(window, monkeypatch, "sma_6", "Remove")
    assert sma.scene() is None and "sma_6" not in chart.legend._labels
    assert _KEY in chart.legend._labels
    assert trend.isVisible() and fill.isVisible()
