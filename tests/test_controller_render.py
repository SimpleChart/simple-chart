from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

import app.controller as controller_module
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.extension_presenter import DEFAULT_INITIAL_EXTENSIONS, ExtensionPresenter, initial_extension_states
from app.extension_runtime import ChartExtensionRenderPass
from app.state import ChartExtensionState
from chart._items import CandlestickItem
from chart.panel import Panel, PanelType
from chart.plot_manager import PlotManager
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.base import DataProvider
from data.provider.registry import ProviderRegistry
from simplechart.api import (
    AxisPriceLabelRender,
    ChartExtensionRender,
    DrawingSession,
    HorizontalLineRender,
    HorizontalSegmentRender,
    MarkerRender,
    PolylineRender,
    RENDER_CHART,
    SeriesRender,
    VerticalLineRender,
)
from test_basis_change import _NOW, _settled, _window
from test_period_model_ui import _RSI, _accept, _add, _legend_click, _period


def test_main_window_renders_hollow_red_candle(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_registry: ProviderRegistry,
    isolated_credentials: None,
) -> None:
    def skip_startup_request(_target: object, *args: object, **kwargs: object) -> None:
        pass

    monkeypatch.setattr(ChartPane, "_load", skip_startup_request)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", skip_startup_request)
    monkeypatch.setattr(MainWindow, "_refresh_level1", skip_startup_request)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)

    window._single_pane._render(OHLCVSeries("TSLA", Timeframe.DAILY, [
        Bar(datetime(2026, 11, 24, tzinfo=timezone.utc), 380.0, 386.0, 378.0, 384.96, 1_000),
        Bar(datetime(2026, 11, 25, tzinfo=timezone.utc), 370.51, 382.0, 369.0, 380.20, 1_000),
        Bar(datetime(2026, 11, 27, tzinfo=timezone.utc), 386.0, 388.0, 381.0, 383.0, 1_000),
    ]))

    manager = window._single_pane._chart.plot_manager
    item = manager._candle_plot
    assert isinstance(item, CandlestickItem)
    assert item.candle_group(1) == "weak_bear"
    assert (item.colors["weak_bear_frame"], item.colors["weak_bear_body"]) == (
        manager._colors.candle_down,
        manager._colors.hollow_body,
    )
    assert item.candle_group(2) == "weak_bull"
    assert (item.colors["weak_bull_frame"], item.colors["weak_bull_body"]) == (
        manager._colors.candle_up,
        manager._colors.candle_up,
    )


def test_controller_adds_vertical_line_render_to_legend() -> None:
    plot_manager = _RecordingPlotManager()
    legend = _RecordingLegend()
    controller = _ControllerStub(plot_manager, legend)
    line = VerticalLineRender(
        key="example_vertical_line",
        x_index=3.0,
        label="Example Vertical Line",
        color="#800080",
        line_width=1.0,
        line_style="dash",
    )

    draw_render = cast(Any, ExtensionPresenter._draw_render_content)
    draw_render(
        controller,
        ChartExtensionRender(vertical_lines=[line]),
        ChartExtensionState(name="example", params={}),
    )

    assert plot_manager.lines == [line]
    assert legend.added == [("example_vertical_line", "Example Vertical Line", "#800080")]
    assert legend.colors == [("example_vertical_line", "#800080")]
    assert legend.visibility == [("example_vertical_line", True)]


def test_controller_skips_vertical_line_legend_during_preview() -> None:
    plot_manager = _RecordingPlotManager()
    legend = _RecordingLegend()
    controller = _ControllerStub(plot_manager, legend)
    line = VerticalLineRender(
        key="example_vertical_line",
        x_index=3.0,
        label="Example Vertical Line",
        color="#800080",
        line_width=1.0,
        line_style="dash",
    )

    draw_render = cast(Any, ExtensionPresenter._draw_render_content)
    draw_render(
        controller,
        ChartExtensionRender(vertical_lines=[line]),
        ChartExtensionState(name="example", params={}),
        drag=True,
    )

    assert plot_manager.lines == [line]
    assert legend.added == []
    assert legend.colors == []
    assert legend.visibility == []


class _ControllerStub:
    _draw_render_primitives = ExtensionPresenter._draw_render_primitives

    def __init__(
        self,
        plot_manager: "_RecordingPlotManager",
        legend: "_RecordingLegend",
    ) -> None:
        self._attached_chart = _ChartStub(plot_manager, legend)


class _ChartStub:

    def __init__(
        self,
        plot_manager: "_RecordingPlotManager",
        legend: "_RecordingLegend",
    ) -> None:
        self.plot_manager = plot_manager
        self.legend = legend


class _RecordingPlotManager(PlotManager):

    def __init__(self) -> None:
        super().__init__(
            Panel(SimpleNamespace(items=[]), PanelType.PRICE),
            Panel(None, PanelType.VOLUME),
            [],
        )
        self.lines: list[VerticalLineRender] = []

    def update_vertical_line(self, line: VerticalLineRender) -> None:
        self.lines.append(line)


class _RecordingLegend:

    def __init__(self) -> None:
        self.added: list[tuple[str, str, str]] = []
        self.colors: list[tuple[str, str]] = []
        self.visibility: list[tuple[str, bool]] = []

    def add_extension(self, key: str, label: str, color: str) -> None:
        self.added.append((key, label, color))

    def update_color(self, key: str, color: str) -> None:
        self.colors.append((key, color))

    def set_extension_visible(self, key: str, visible: bool) -> None:
        self.visibility.append((key, visible))


@pytest.fixture
def render_window(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_registry: ProviderRegistry,
    isolated_credentials: None,
) -> MainWindow:
    def skip_request(_target: object, *args: object, **kwargs: object) -> None:
        pass

    def skip_earnings(_window: MainWindow, _symbol: str) -> None:
        pass

    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", skip_request)
    monkeypatch.setattr(MainWindow, "_refresh_level1", skip_request)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", skip_earnings)
    with monkeypatch.context() as startup:
        startup.setattr(ChartPane, "_load", skip_request)
        window = MainWindow(str(tmp_path / "render.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    series = OHLCVSeries("SPY", Timeframe.DAILY, [
        Bar(datetime(2026, 11, 24, tzinfo=timezone.utc), 100.0, 102.0, 98.0, 101.0, 1_000),
        Bar(datetime(2026, 11, 25, tzinfo=timezone.utc), 101.0, 103.0, 99.0, 102.0, 1_000),
    ])
    window._single_pane._state.extensions.clear()
    window._single_pane._load_state.replace_displayed_series(series)
    window._single_pane._render(series)
    return window


def _render_pass(
    render: ChartExtensionRender, *keys: str, target: str = RENDER_CHART,
) -> ChartExtensionRenderPass:
    return ChartExtensionRenderPass(
        ChartExtensionState(name="example", params={}, series_keys=list(keys)), render, target,
    )


def test_stale_render_drops_tag_and_marker_and_keeps_the_shared_line(
    render_window: MainWindow,
) -> None:
    pm = render_window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    line = SeriesRender("shared", np.array([101.0, 102.0]), "Line", "#ff0000", 1.0)
    marker = MarkerRender("shared", 1.0, 102.0, "M", "#ff0000")
    tag = AxisPriceLabelRender("shared", 102.0, "102", "#ff0000", "#ffffff")
    full = _render_pass(
        ChartExtensionRender(series=[line], axis_price_labels=[tag], markers=[marker]),
        "shared", "shared",
    )
    render_window._single_pane._extensions.draw_extension_render(full)
    drawn = pm._drawn["shared"]
    line_item = drawn[SeriesRender].item
    marker_item = drawn[MarkerRender].item
    tag_item = drawn[AxisPriceLabelRender].item
    scene = ax.scene()
    assert line_item in ax.items and marker_item in ax.items and tag_item.scene() is scene

    remaining = _render_pass(ChartExtensionRender(series=[line]), "shared")
    render_window._single_pane._extensions.draw_extension_render(remaining)
    render_window._single_pane._extensions.remove_stale_renders([remaining])

    assert line_item in ax.items
    assert marker_item not in ax.items and marker_item.scene() is None
    assert tag_item.scene() is None
    assert pm.active_series_keys() == ["shared"]
    assert "shared" in render_window._single_pane._chart.legend._labels

    markers_only = _render_pass(ChartExtensionRender(markers=[marker]))
    render_window._single_pane._extensions.draw_extension_render(markers_only)
    new_marker = drawn[MarkerRender].item
    assert new_marker in ax.items
    render_window._single_pane._extensions.remove_stale_renders([markers_only])

    assert line_item not in ax.items and line_item.scene() is None
    assert new_marker in ax.items and new_marker.scene() is scene
    assert "shared" not in render_window._single_pane._chart.legend._labels


def test_hide_and_show_keep_the_drawn_handles(render_window: MainWindow) -> None:
    pm = render_window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    render = ChartExtensionRender(
        series=[SeriesRender("shared", np.array([101.0, 102.0]), "Line", "#ff0000", 1.0)],
        markers=[MarkerRender("shared", 1.0, 102.0, "M", "#ff0000")],
    )
    render_window._single_pane._extensions.draw_extension_render(_render_pass(render, "shared"))
    line = pm._drawn["shared"][SeriesRender].item
    marker = pm._drawn["shared"][MarkerRender].item
    pm.set_visible("shared", False)
    assert line in ax.items and marker in ax.items
    assert not line.isVisible() and not marker.isVisible()

    pm.set_visible("shared", True)
    assert line.isVisible() and marker.isVisible()
    render_window._single_pane._extensions.draw_extension_render(_render_pass(render, "shared"))
    assert pm._drawn["shared"][SeriesRender].item is line
    assert pm._drawn["shared"][MarkerRender].item is marker
    assert line.isVisible() and marker.isVisible()


def test_preview_staleness_and_cancel_remove_items_from_the_scene(
    render_window: MainWindow,
) -> None:
    pm = render_window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    line = VerticalLineRender("old", 0.0, "Line", "#ff0000", 1.0)
    marker = MarkerRender("old", 0.0, 101.0, "M", "#ff0000")
    next_line = PolylineRender("new", ((0.0, 100.0), (1.0, 102.0)), "Path", "#ff0000", 1.0)
    render_window._single_pane._extensions.drawing_session = DrawingSession("vertical_line", "preview", {}, {})
    before = list(ax.items)
    render_window._single_pane._extensions.draw_preview_render(
        _render_pass(ChartExtensionRender(vertical_lines=[line], markers=[marker])),
    )
    old_items = [item for item in ax.items if item not in before]
    assert len(old_items) == 2
    assert all(item.scene() is ax.scene() for item in old_items)
    marker_item = pm._drawn["old"][MarkerRender].item

    render_window._single_pane._extensions.draw_preview_render(_render_pass(ChartExtensionRender(vertical_lines=[line])))
    assert marker_item not in ax.items and marker_item.scene() is None
    old_items = [item for item in ax.items if item not in before]
    assert len(old_items) == 1
    render_window._single_pane._extensions.draw_preview_render(_render_pass(ChartExtensionRender(polylines=[next_line])))
    assert all(item not in ax.items and item.scene() is None for item in old_items)
    remaining = [item for item in ax.items if item not in before]
    assert len(remaining) == 1

    render_window._single_pane._extensions.on_cancel_shortcut()
    assert render_window._single_pane._extensions.drawing_session is None
    assert remaining[0].scene() is None
    assert ax.items == before


def test_symbol_change_clears_all_drawn_items(render_window: MainWindow) -> None:
    pm = render_window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    render_window._single_pane._extensions.draw_extension_render(_render_pass(
        ChartExtensionRender(
            series=[SeriesRender("series", np.array([101.0, 102.0]), "Line", "#ff0000", 1.0)],
            segments=[HorizontalSegmentRender("segment", 0.0, 1.0, 101.0, "Segment", "#ff0000", 1.0)],
            vertical_lines=[VerticalLineRender("vertical", 0.0, "Vertical", "#ff0000", 1.0)],
            horizontal_lines=[HorizontalLineRender("horizontal", 101.0, "Horizontal", "#ff0000", 1.0)],
            polylines=[PolylineRender(
                "path", ((0.0, 100.0), (1.0, 102.0)), "Path", "#ff0000", 1.0, render_target="panel",
            )],
            axis_price_labels=[AxisPriceLabelRender("horizontal", 101.0, "101", "#ff0000", "#ffffff")],
            markers=[MarkerRender("series", 1.0, 102.0, "M", "#ff0000")],
        ),
        "series", "segment", "vertical", "horizontal", "path", "horizontal", target="panel",
    ))
    panel_ax = render_window._single_pane._chart.ensure_extension_panel("panel").ax
    assert pm.active_series_keys() == ["series", "segment", "vertical", "horizontal", "path", "horizontal"]
    assert pm.active_marker_keys() == ["series"]
    price_items: list[Any] = [pm._candle_plot, pm._last_price_line]
    price_items.extend(
        handle.item for group in pm._drawn.values() for handle in group.values() if handle.owner is ax
    )
    volume_ax = pm._volume_panel.ax
    assert all(item in ax.items for item in price_items)
    volume_item = cast(Any, pm._volume_plot)
    assert volume_item in volume_ax.items
    panel_item = pm._drawn["path"][PolylineRender].item
    assert panel_item in panel_ax.items
    tag = pm._drawn["horizontal"][AxisPriceLabelRender].item
    last_price_tag = pm._last_price_label
    assert tag.scene() is ax.scene()
    assert last_price_tag is not None

    render_window._on_symbol_changed("QQQ")
    render_window._single_pane._chart_load_timer.stop()

    assert pm.active_series_keys() == [] and pm.active_marker_keys() == []
    assert [item for item in price_items if item in ax.items or item.scene() is not None] == []
    assert volume_item not in volume_ax.items and volume_item.scene() is None
    assert panel_item not in panel_ax.items and panel_item.scene() is None
    assert tag.scene() is None
    assert cast(Any, last_price_tag.text_item).scene() is None
    assert pm._candle_plot is None and pm._volume_plot is None
    assert pm._last_price_line is None and pm._last_price_label is None
    assert render_window._single_pane._chart.legend._labels == {}


class _SizedSymbolProvider(DataProvider):
    def __init__(self, intraday_counts: dict[str, int]) -> None:
        self._intraday_counts = intraday_counts

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.DAILY]

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.DAILY:
            last_day = _NOW.date()
            bars = [
                Bar(
                    datetime.combine(last_day - timedelta(days=offset), time.min, tzinfo=timezone.utc),
                    100.0 + offset % 5,
                    102.0 + offset % 5,
                    99.0 + offset % 5,
                    101.0 + offset % 5,
                    10_000,
                )
                for offset in range(60, -1, -1)
            ]
            return [bar for bar in bars if start <= bar.timestamp <= end]

        count = self._intraday_counts[symbol]
        first = _NOW - timedelta(minutes=5 * count)
        bars = [
            Bar(
                first + timedelta(minutes=5 * index),
                100.0 + index % 7,
                102.0 + index % 7,
                99.0 + index % 7,
                101.0 + index % 7,
                1_000 + index,
            )
            for index in range(count)
        ]
        return [bar for bar in bars if start <= bar.timestamp <= end]


def test_symbol_switch_from_long_to_short_with_rsi_panel_resets_view_and_bar_count(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _SizedSymbolProvider({"LONG": 3000, "SHORT": 500})
    window = _window(qtbot, tmp_path / "switch.db", monkeypatch, provider)
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [("rsi", {})])

    window._single_pane._state.extensions = initial_extension_states(controller_module.INITIAL_EXTENSIONS)
    window._single_pane._state.timeframe = Timeframe.MIN5
    window._on_symbol_changed("LONG")
    long_bars = _settled(qtbot, window)
    assert len(long_bars) == 3000

    rsi_slots = [slot for slot in window._single_pane._chart._extension_slots if slot.name == "rsi"]
    assert len(rsi_slots) == 1
    assert rsi_slots[0].panel.ax.vb.bar_count == 3000

    window._on_symbol_changed("SHORT")
    short_bars = _settled(qtbot, window)
    assert len(short_bars) == 500

    rsi_slots = [slot for slot in window._single_pane._chart._extension_slots if slot.name == "rsi"]
    assert len(rsi_slots) == 1
    rsi_ax = rsi_slots[0].panel.ax
    assert rsi_ax.isVisible()
    assert rsi_ax.vb.bar_count == len(short_bars)

    price_rect = window._single_pane._chart.plot_manager.price_viewbox().viewRect()
    assert price_rect.left() < len(short_bars)
    assert price_rect.right() > 0.0
    assert price_rect.right() <= len(short_bars) + 10.0


def test_symbol_switch_carries_rsi_settings_and_restores_symbol_overlays(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "carry.db", monkeypatch, _SizedSymbolProvider({}))
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", DEFAULT_INITIAL_EXTENSIONS)
    pane = window._single_pane
    default_keys = {"five_day_moving_average", "sma_20", "sma_50"}

    window._on_symbol_changed("SPY")
    _settled(qtbot, window)
    assert default_keys <= pane._chart.legend._labels.keys()
    _accept(monkeypatch, _RSI)
    _add(window, monkeypatch, _RSI)
    _accept(monkeypatch, _RSI, _period(7, "Days"))
    _legend_click(window, monkeypatch, "rsi_14", "Configure...")
    _accept(monkeypatch, "Daily Simple Moving Average", _period(25, "Days"))
    _legend_click(window, monkeypatch, "sma_20", "Configure...")
    rsi = pane._state.get_extension("rsi")
    assert rsi is not None and rsi.params["days"] == 7
    _legend_click(window, monkeypatch, "rsi_7")
    assert not rsi.visible
    rsi.series_visibility["rsi_7_ref_overbought"] = True
    params = rsi.params.copy()

    window._on_symbol_changed("QQQ")
    _settled(qtbot, window)
    carried = pane._state.get_extension("rsi")
    assert carried is not None and carried.params == params
    assert not carried.visible
    assert carried.series_visibility == {"rsi_7_ref_overbought": True}
    assert carried is not rsi and carried.params is not rsi.params
    assert carried.series_visibility is not rsi.series_visibility
    assert default_keys | {"rsi_7"} <= pane._chart.legend._labels.keys()
    assert "sma_25" not in pane._chart.legend._labels

    window._on_symbol_changed("SPY")
    _settled(qtbot, window)
    restored = pane._state.get_extension("rsi")
    assert restored is not None and restored.params == params
    assert not restored.visible
    assert restored.series_visibility == carried.series_visibility
    assert {"rsi_7", "sma_25"} <= pane._chart.legend._labels.keys()
    assert "sma_20" not in pane._chart.legend._labels


def test_first_visit_requests_carried_rsi_lookback(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "lookback.db", monkeypatch, _SizedSymbolProvider({}))
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", DEFAULT_INITIAL_EXTENSIONS)
    window._on_symbol_changed("SPY")
    _settled(qtbot, window)
    _accept(monkeypatch, _RSI)
    _add(window, monkeypatch, _RSI)

    pane = window._single_pane
    hours = window._route_for_symbol("QQQ").aggregator.trading_hours("QQQ")
    assert pane._extensions.lookback_bars_for("QQQ", Timeframe.DAILY, hours) == 14 * 8
    window._on_symbol_changed("QQQ")
    request = pane._load_state.current_request
    assert request is not None and request.lookback_bars == 14 * 8
    _settled(qtbot, window)


def test_removing_rsi_on_one_symbol_removes_it_from_a_visited_symbol(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "remove.db", monkeypatch, _SizedSymbolProvider({}))
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [("rsi", {})])
    pane = window._single_pane
    pane._state.extensions = initial_extension_states(controller_module.INITIAL_EXTENSIONS)

    window._on_symbol_changed("SPY")
    _settled(qtbot, window)
    assert "rsi_14" in pane._chart.legend._labels
    window._on_symbol_changed("QQQ")
    _settled(qtbot, window)
    _legend_click(window, monkeypatch, "rsi_14", "Remove")
    assert pane._state.get_extension("rsi") is None

    window._on_symbol_changed("SPY")
    _settled(qtbot, window)
    assert pane._state.get_extension("rsi") is None
    assert all(slot.name != "rsi" for slot in pane._chart._extension_slots)


def test_main_window_switching_from_long_series_to_short_series_refits_viewport(
    render_window: MainWindow,
) -> None:
    first_day = datetime(2025, 1, 2, tzinfo=timezone.utc)
    long_series = OHLCVSeries(
        "ES=F",
        Timeframe.DAILY,
        [
            Bar(
                first_day + timedelta(days=i),
                6_800.0 + (i % 5),
                6_810.0 + (i % 5),
                6_790.0 + (i % 5),
                6_805.0 + (i % 5),
                500_000 + i * 100,
            )
            for i in range(300)
        ],
    )
    short_series = OHLCVSeries(
        "ANT",
        Timeframe.DAILY,
        [
            Bar(
                first_day + timedelta(days=i),
                100.0 + (i % 5),
                105.0 + (i % 5),
                95.0 + (i % 5),
                102.0 + (i % 5),
                1_000 + i * 50,
            )
            for i in range(11)
        ],
    )

    render_window._single_pane._state.symbol = long_series.symbol
    render_window._single_pane._state.timeframe = long_series.timeframe
    render_window._single_pane._load_state.replace_displayed_series(long_series)
    render_window._single_pane._draw_initial_series(
        long_series, history_complete=True, source_status="connected",
    )

    vb = render_window._single_pane._chart.plot_manager.price_viewbox()
    long_rect = vb.viewRect()
    assert float(long_rect.top()) > 6_000.0

    render_window._single_pane._chart.clear_all()
    render_window._single_pane._state.symbol = short_series.symbol
    render_window._single_pane._state.timeframe = short_series.timeframe
    render_window._single_pane._load_state.replace_displayed_series(short_series)
    render_window._single_pane._draw_initial_series(
        short_series, history_complete=True, source_status="connected",
    )

    rect = vb.viewRect()
    assert float(rect.left()) <= 0.0
    assert float(rect.right()) >= 10.0
    assert float(rect.right()) <= 16.0
    assert 50.0 < float(rect.top()) <= 95.0
    assert 109.0 <= float(rect.bottom()) < 200.0
