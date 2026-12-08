from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pyqtgraph as pg
import pytest
from pytestqt.qtbot import QtBot
from PyQt6.QtCore import QPointF, QRectF
from PyQt6.QtWidgets import QApplication

import app.controller as controller
from app.controller import MainWindow
from app.state import ChartExtensionState
from plugin_faults import (
    fault_plugin_source, isolated_extension_case, isolated_plugin_state, plugin_module, write_plugin,
)
from simplechart.api import (
    AxisPriceLabelRender,
    ChartExtensionRender,
    FillBetweenRender,
    HorizontalLineRender,
    HorizontalSegmentRender,
    MarkerRender,
    OHLCVSeries,
    PolylineRender,
    SeriesRender,
    VerticalLineRender,
)
from simplechart.extensions._guard import is_disabled
from simplechart.plugins import load_plugin_directory
from test_controller_render import _render_pass, render_window as render_window
from test_duplicate_line_guard import _render
from test_fill_between import _series
from test_interaction_across_loads import _DragEvent
from test_live_refresh import (
    _LiveSource, _at,
    _live_window, _poll,
)
from test_output_safety import _run_probe
from test_plugin_isolation_window import _dialog_text, _notice_dialogs

_FAULT = "bad_drawing"
_HEALTHY = "healthy_drawing"
_COLOR = "#ff0000"
_BAD_COLOR = "not-a-drawing-color"


def _load_plugins(path: Path) -> tuple[ModuleType, ModuleType]:
    write_plugin(path, "draw_fault", fault_plugin_source(
        name=_FAULT, label="Faulty drawing", add_mode="toolbar", hits=True,
    ))
    write_plugin(path, "draw_healthy", fault_plugin_source(name=_HEALTHY, label="Healthy drawing"))
    load_plugin_directory(path)
    return plugin_module("draw_fault"), plugin_module("draw_healthy")


@pytest.fixture
def plugins(tmp_path: Path) -> Iterator[tuple[ModuleType, ModuleType]]:
    with isolated_plugin_state():
        yield _load_plugins(tmp_path / "plugins")


def _set_extensions(window: MainWindow, *names: str) -> None:
    window._single_pane._state.extensions = [ChartExtensionState(name, {}) for name in names]


@pytest.fixture
def drawing_window(render_window: MainWindow) -> MainWindow:
    _render(render_window, _series(20))
    return render_window


def _exercise_view(window: MainWindow) -> None:
    window.resize(960, 660)
    window.show()
    pm = window._single_pane._chart.plot_manager
    ax = pm._price_panel.ax
    vb = ax.vb
    vb.setRange(QRectF(0, 98, 4, 9), padding=0)
    pm.refresh(preserve_view=True)
    vb.refresh_all_y_zoom()
    ax.crosshair.update(QPointF(1, 102))
    QApplication.processEvents()
    assert not window.grab().isNull()


def _assert_clean(window: MainWindow, items: list[Any]) -> None:
    plot = window._single_pane._chart.plot_manager
    axes = [plot._price_panel.ax, plot._volume_panel.ax] + [
        slot.panel.ax for slot in window._single_pane._chart._extension_slots
    ]
    assert is_disabled(_FAULT) and not is_disabled(_HEALTHY)
    assert all(not key.startswith(_FAULT) for key, _ in plot.drawn_renders())
    assert all(not key.startswith(_FAULT) for key in window._single_pane._chart.legend._labels)
    for item in items:
        assert all(item not in ax.items and item not in ax.scene().items() for ax in axes)
        assert item.scene() is None


@pytest.mark.parametrize("entry", ["first", "later", "panel", "drag", "preview-start", "preview-move"])
def test_bad_drawing_clears_partial_output_and_keeps_other_extensions(
    entry: str, drawing_window: MainWindow, plugins: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch, qtbot: QtBot, caplog: pytest.LogCaptureFixture,
) -> None:
    window = drawing_window
    fault, healthy = plugins
    plot = window._single_pane._chart.plot_manager
    original_render = fault._render
    failed_render = False

    def render(series: OHLCVSeries, suffix: str = "") -> ChartExtensionRender:
        result = original_render(series, suffix)
        key = fault.KEY + suffix
        values = result.series[0].values
        values[:] = 50_000
        result.axis_price_labels.append(AxisPriceLabelRender(
            key + "_tag", 100.0, "Tag", _COLOR, _COLOR, fault.TARGET,
        ))
        result.fills.append(FillBetweenRender(key, values, values + 1, _COLOR, 0.5, fault.TARGET))
        if failed_render:
            result.fills.append(FillBetweenRender(
                key + "_bad", values, values + 1, _BAD_COLOR, 0.5, fault.TARGET,
            ))
        return cast(ChartExtensionRender, result)

    tracked: list[Any] = []
    remember = plot._remember_item

    def remember_item(
        key: str, kind: type[Any], item: Any, owner: Any, remove: Any = None, **kwargs: Any,
    ) -> None:
        if key.startswith(_FAULT):
            tracked.append(item)
        remember(key, kind, item, owner, remove, **kwargs)

    monkeypatch.setattr(plot, "_remember_item", remember_item)
    monkeypatch.setattr(fault, "_render", render)
    if entry == "panel":
        monkeypatch.setattr(fault, "TARGET", "fault_panel")

    _set_extensions(window, _FAULT)
    if entry != "first":
        window._single_pane._reload_extensions(draw_bars=False)
        assert fault.KEY in window._single_pane._chart.legend._labels

    if entry in {"drag", "preview-start", "preview-move"}:
        _set_extensions(window, _FAULT, _HEALTHY)
        window._single_pane._reload_extensions(draw_bars=False)
        healthy_item = plot._drawn[healthy.KEY][SeriesRender].item
        if entry == "drag":
            _exercise_view(window)
            interactions = window._single_pane._chart.interactions
            vb = plot._price_panel.ax.vb
            vb.mouseDragEvent(_DragEvent(vb, finish=False))
            assert interactions._drag_active
            failed_render = True
            vb.mouseDragEvent(_DragEvent(vb, finish=False))
            assert not interactions._drag_active
        else:
            window._single_pane._extensions.on_drawing_tool_selected(_FAULT)
            failed_render = entry == "preview-start"
            window._single_pane._extensions.on_bar_clicked(1.0, 100.0, 1.0, 1.0)
            if entry == "preview-move":
                assert window._single_pane._extensions.drawing_session is not None
                assert window._single_pane._extensions.preview_keys
                failed_render = True
                window._single_pane._extensions.on_mouse_move(1.5, 100.0, 1.0, 1.0)
                window._single_pane._extensions.flush_drawing_preview()
        assert plot._drawn[healthy.KEY][SeriesRender].item is healthy_item
    else:
        # The healthy extension has no previous output to conceal a skipped draw.
        _set_extensions(window, _FAULT, _HEALTHY)
        failed_render = True
        window._single_pane._reload_extensions(draw_bars=False)
        assert healthy.CALLS.count("render") == 1

    assert tracked
    _assert_clean(window, tracked)
    assert window._single_pane._extensions.drawing_session is None and not window._single_pane._extensions.preview_keys
    assert window._single_pane._extensions.active_drawing_tool is None
    assert not window._single_pane._extension_runtime.drag_active
    assert "fault_panel" not in {slot.name for slot in window._single_pane._chart._extension_slots}
    assert healthy.KEY in window._single_pane._chart.legend._labels
    assert healthy.KEY in plot.active_series_keys()
    assert _BAD_COLOR not in caplog.text
    _exercise_view(window)
    _, hi, _ = plot._price_panel.ax.vb.hilo(0.0, 20.0)
    assert hi < 1_000
    qtbot.waitUntil(lambda: bool(_notice_dialogs(window)))
    assert [_dialog_text(dialog) for dialog in _notice_dialogs(window)] == [
        "'Faulty drawing' failed and was turned off. Details were logged.",
    ]


def test_panel_limit_keeps_existing_host_warning(
    render_window: MainWindow, plugins: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault, healthy = plugins
    window = render_window
    for target in ("one", "two", "three"):
        window._single_pane._chart.ensure_extension_panel(target)
    monkeypatch.setattr(fault, "TARGET", "four")
    reports: list[str] = []

    def warn(_window: MainWindow, title: str, _message: str) -> None:
        reports.append(title)

    monkeypatch.setattr(controller, "show_warning", warn)
    _set_extensions(window, _FAULT, _HEALTHY)
    window._single_pane._reload_extensions(draw_bars=False)
    assert reports == ["Panel Limit Reached"]
    assert not is_disabled(_FAULT)
    assert healthy.KEY in window._single_pane._chart.legend._labels


def test_bad_replacement_of_vertical_line_removes_its_existing_legend(
    drawing_window: MainWindow, plugins: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = drawing_window
    fault, healthy = plugins
    line = VerticalLineRender(fault.KEY, 1.0, "Vertical", _COLOR, 1.0)

    def render(_series: OHLCVSeries) -> ChartExtensionRender:
        return ChartExtensionRender(vertical_lines=[line])

    monkeypatch.setattr(fault, "_render", render)
    _set_extensions(window, _FAULT)
    window._single_pane._reload_extensions(draw_bars=False)
    plot = window._single_pane._chart.plot_manager
    item = plot._drawn[fault.KEY][VerticalLineRender].item
    assert fault.KEY in window._single_pane._chart.legend._labels
    line.color = _BAD_COLOR
    _set_extensions(window, _FAULT, _HEALTHY)
    window._single_pane._reload_extensions(draw_bars=False)
    _assert_clean(window, [item])
    assert healthy.KEY in window._single_pane._chart.legend._labels


def test_panel_series_range_is_checked_in_its_own_dtype(
    drawing_window: MainWindow, plugins: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault, healthy = plugins
    monkeypatch.setattr(fault, "TARGET", "fault_panel")
    original_render = fault._render

    def render(series: OHLCVSeries) -> ChartExtensionRender:
        result = original_render(series)
        result.series[0].values = np.resize(
            np.array([-3e38, 3e38], dtype=np.float32), len(series.bars),
        )
        return cast(ChartExtensionRender, result)

    monkeypatch.setattr(fault, "_render", render)
    _set_extensions(drawing_window, _FAULT, _HEALTHY)
    drawing_window._single_pane._reload_extensions(draw_bars=False)
    _assert_clean(drawing_window, [])
    assert "fault_panel" not in {slot.name for slot in drawing_window._single_pane._chart._extension_slots}
    _exercise_view(drawing_window)


@pytest.mark.live_polling
def test_live_refresh_isolates_a_new_render_failure(
    plugins: tuple[ModuleType, ModuleType], qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault, healthy = plugins
    render = fault._render

    def forming_render(series: OHLCVSeries, suffix: str = "") -> ChartExtensionRender:
        result = render(series, suffix)
        if series.bars[-1].close > 542:
            result.series[0].values = result.series[0].values[:-1]
        return cast(ChartExtensionRender, result)

    monkeypatch.setattr(fault, "_render", forming_render)
    window, _ = _live_window(qtbot, tmp_path, monkeypatch, _LiveSource())
    _set_extensions(window, _FAULT, _HEALTHY)
    window._single_pane._reload_extensions(draw_bars=False)
    _poll(qtbot, window, _at(10, 41), monkeypatch)
    plot = window._single_pane._chart.plot_manager
    items = [plot._drawn[key][kind].item for key, kind in plot.drawn_renders(frozenset({_FAULT}))]
    assert items and not is_disabled(_FAULT)
    latest = _poll(qtbot, window, _at(10, 43), monkeypatch)
    assert latest[-1].close == 543
    _assert_clean(window, items)
    assert healthy.KEY in plot.active_series_keys()
    _exercise_view(window)


def _primitives(key: str, count: int) -> dict[str, Any]:
    values = np.full(count, 101.0)
    return {
        "series": SeriesRender(key, values, "Series", _COLOR, 1.0),
        "segments": HorizontalSegmentRender(key, 0, 1, 101, "Segment", _COLOR, 1.0),
        "vertical_lines": VerticalLineRender(key, 0.5, "Vertical", _COLOR, 1.0),
        "horizontal_lines": HorizontalLineRender(key, 101, "Horizontal", _COLOR, 1.0),
        "polylines": PolylineRender(key, ((0, 101), (1, 102)), "Path", _COLOR, 1.0),
        "axis_price_labels": AxisPriceLabelRender(key, 101, "Tag", _COLOR, _COLOR),
        "markers": MarkerRender(key, 0.5, 101, "Marker", _COLOR),
        "fills": FillBetweenRender(key, values.copy(), values + 1, _COLOR, 0.5),
    }


_LINES = ("series", "segments", "vertical_lines", "horizontal_lines", "polylines")
_PRIMITIVES = (*_LINES, "axis_price_labels", "markers", "fills")
_BAD_FIELDS = [
    *((kind, "key", 2) for kind in _PRIMITIVES),
    *((kind, "color", _BAD_COLOR) for kind in (*_LINES, "markers", "fills")),
    *((kind, "line_width", "wide") for kind in _LINES),
    *((kind, "line_style", []) for kind in _LINES),
    *((kind, "render_target", "missing") for kind in (*_LINES, "axis_price_labels", "fills")),
    *((kind, "visible", "yes") for kind in _PRIMITIVES),
    *((kind, "label", 123) for kind in ("series", "segments", "vertical_lines", "polylines")),
    ("series", "values", np.ones(1)),
    ("series", "values", np.ones((2, 1))),
    ("series", "values", np.array(["bad", "2"])),
    ("series", "values", np.array([1 + 2j, 3 + 4j])),
    ("series", "values", np.array([100, np.inf])),
    ("series", "values", np.array([100, -np.inf], dtype=np.float32)),
    ("series", "values", np.array([-1.7e308, 1.7e308])),
    ("segments", "x_start", "left"),
    ("segments", "x_end", "right"),
    ("segments", "y_value", "high"),
    ("vertical_lines", "x_index", "middle"),
    ("horizontal_lines", "y_value", "middle"),
    ("polylines", "points", ((0, 100), (1,))),
    ("polylines", "points", ((0, 100), ("right", 101))),
    ("polylines", "points", ((0, 100), (1, "high"))),
    ("axis_price_labels", "y_value", "high"),
    ("axis_price_labels", "text", 100),
    ("axis_price_labels", "text_color", _BAD_COLOR),
    ("axis_price_labels", "fill_color", _BAD_COLOR),
    ("markers", "x_index", "middle"),
    ("markers", "y_value", "high"),
    ("markers", "text", 100),
    ("markers", "anchor", (0.5,)),
    ("markers", "fill_color", _BAD_COLOR),
    ("markers", "font_size", 1 << 32),
    ("markers", "z", "front"),
    ("fills", "first", np.ones(1)),
    ("fills", "first", np.ones((2, 1))),
    ("fills", "first", np.array(["1", "bad"])),
    ("fills", "second", np.ones(1)),
    ("fills", "second", np.array(["1", "bad"], dtype=object)),
    ("fills", "color", [_COLOR]),
    ("fills", "color", [_COLOR, _BAD_COLOR]),
    ("fills", "color", np.array([[_COLOR], [_COLOR]])),
    ("fills", "opacity", float("nan")),
    ("fills", "opacity", float("inf")),
    ("fills", "opacity", 30),
    ("fills", "opacity", -0.1),
]


@pytest.mark.parametrize("kind", _PRIMITIVES)
def test_bad_primitive_cannot_escape_draw_paint_view_change_or_refresh(
    kind: str, drawing_window: MainWindow,
    plugins: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = drawing_window
    fault, healthy = plugins

    def check_field(field: str, value: object) -> None:
        def malformed(series: OHLCVSeries) -> ChartExtensionRender:
            count = len(series.bars)
            primitive = _primitives(fault.KEY, count)[kind]
            bad_value = value
            if isinstance(value, np.ndarray) and len(value) > 1:
                bad_value = np.resize(value, (count, *value.shape[1:]))
            if kind == "fills" and field == "color" and isinstance(value, list) and len(value) > 1:
                bad_value = [_COLOR] * (count - len(value)) + value
            setattr(primitive, field, bad_value)
            kwargs: dict[str, Any] = {kind: [primitive]}
            return ChartExtensionRender(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(fault, "_render", malformed)
            _set_extensions(window, _FAULT, _HEALTHY)
            window._single_pane._reload_extensions(draw_bars=False)
            _assert_clean(window, [])
            assert healthy.KEY in window._single_pane._chart.legend._labels
            _exercise_view(window)

    for index, (primitive, field, value) in enumerate(_BAD_FIELDS):
        if primitive != kind:
            continue
        with isolated_extension_case(
            f"committed draw, paint, view change and refresh, {kind}.{field}={value!r} (case {index})"
        ):
            assert window._single_pane._chart.plot_manager.drawn_renders() == []
            assert window._single_pane._chart.legend._labels == {}
            check_field(field, value)
            assert not window._single_pane._extensions._cleanup_scheduled
            for dialog in _notice_dialogs(window):
                dialog.close()
            _set_extensions(window)
            window._single_pane._reload_extensions(draw_bars=False)


@pytest.mark.parametrize("mode", ["committed", "preview"])
def test_shared_key_drops_only_the_omitted_type(
    mode: str, render_window: MainWindow,
) -> None:
    window = render_window
    plot = window._single_pane._chart.plot_manager
    draw = window._single_pane._extensions.draw_extension_render if mode == "committed" else window._single_pane._extensions.draw_preview_render

    for kind in _PRIMITIVES:
        with isolated_extension_case(f"{mode} draw cleanup, omitted primitive {kind}"):
            assert plot.drawn_renders() == []
            assert window._single_pane._chart.legend._labels == {}
            primitives = _primitives("shared", 2)
            drop = primitives[kind]
            sibling_kind = "vertical_lines" if kind == "series" else "series"
            sibling = primitives[sibling_kind]
            full_kwargs: dict[str, Any] = {kind: [drop], sibling_kind: [sibling]}
            retained_kwargs: dict[str, Any] = {sibling_kind: [sibling]}
            full = _render_pass(ChartExtensionRender(**full_kwargs))
            retained = _render_pass(ChartExtensionRender(**retained_kwargs))

            draw(full)
            dropped_item = plot._drawn["shared"][type(drop)].item
            assert dropped_item.scene() is not None
            draw(retained)
            if mode == "committed":
                window._single_pane._extensions.remove_stale_renders([retained])
            assert dropped_item.scene() is None
            assert set(plot._drawn["shared"]) == {type(sibling)}
            assert plot._drawn["shared"][type(sibling)].item.scene() is not None
            assert ("shared" in window._single_pane._chart.legend._labels) == (mode == "committed")
            if mode == "preview":
                window._single_pane._extensions.clear_preview_render()
                assert plot.drawn_renders() == []
            else:
                window._single_pane._extensions.remove_stale_renders([])


def test_legend_removed_with_last_owner_even_when_non_legend_siblings_stay(
    render_window: MainWindow,
) -> None:
    window = render_window
    plot = window._single_pane._chart.plot_manager
    primitives = _primitives("shared", 2)
    line, segment = primitives["series"], primitives["segments"]
    tag, fill = primitives["axis_price_labels"], primitives["fills"]

    initial = _render_pass(ChartExtensionRender(series=[line], segments=[segment],
                                               axis_price_labels=[tag], fills=[fill]))
    window._single_pane._extensions.draw_extension_render(initial)
    remaining = _render_pass(ChartExtensionRender(segments=[segment], axis_price_labels=[tag], fills=[fill]))
    window._single_pane._extensions.draw_extension_render(remaining)
    window._single_pane._extensions.remove_stale_renders([remaining])
    assert "shared" in window._single_pane._chart.legend._labels

    segment.reference = True
    window._single_pane._extensions.draw_extension_render(remaining)
    window._single_pane._extensions.remove_stale_renders([remaining])
    assert "shared" not in window._single_pane._chart.legend._labels
    assert set(plot._drawn["shared"]) == {HorizontalSegmentRender, AxisPriceLabelRender, FillBetweenRender}


def test_stale_cleanup_preserves_chart_event_marker_and_scrubs_orphan(
    render_window: MainWindow,
) -> None:
    window = render_window
    series = window._single_pane._current_series
    assert series is not None
    plot = window._single_pane._chart.plot_manager
    ax = plot._price_panel.ax
    window._earnings._symbol = series.symbol
    window._earnings._visibility = (True, False)
    window._earnings._on_history(((series.bars[0].timestamp.date(),), ()))
    (key,) = plot.active_marker_keys()
    event_item = plot._drawn[key][MarkerRender].item
    orphan = pg.TextItem("orphan")
    setattr(orphan, "_simplechart_marker_key", "stale-extension-marker")
    ax.addItem(orphan)

    line = SeriesRender(key, np.full(len(series.bars), 101.0), "Series", _COLOR, 1.0)
    window._single_pane._extensions.draw_extension_render(_render_pass(ChartExtensionRender(series=[line]), key))
    line_item = plot._drawn[key][SeriesRender].item
    window._single_pane._extensions.remove_stale_renders([])
    assert line_item.scene() is None and orphan.scene() is None
    assert event_item in ax.items and event_item.scene() is ax.scene()
    assert plot._drawn[key][MarkerRender].item is event_item
    assert plot._drawn[key][MarkerRender].extension_name is None
    assert key not in window._single_pane._chart.legend._labels


def test_nan_and_infinity_in_supported_drawing_fields_stay_legal(
    render_window: MainWindow, plugins: tuple[ModuleType, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    fault, _ = plugins

    def nonfinite(series: OHLCVSeries) -> ChartExtensionRender:
        primitives = _primitives(fault.KEY, len(series.bars))
        primitives["series"].values[0] = np.nan
        primitives["fills"].first[:2] = [np.nan, -np.inf]
        primitives["segments"].y_value = np.inf
        primitives["polylines"].points = ((0, np.nan), (1, np.inf), (2, 101))
        primitives["vertical_lines"].x_index = np.inf
        primitives["horizontal_lines"].y_value = -np.inf
        primitives["markers"].y_value = np.inf
        primitives["axis_price_labels"].y_value = np.inf
        kwargs: dict[str, Any] = {kind: [item] for kind, item in primitives.items()}
        return ChartExtensionRender(**kwargs)

    monkeypatch.setattr(fault, "_render", nonfinite)
    _set_extensions(render_window, _FAULT)
    _render(render_window, _series(20))
    _exercise_view(render_window)
    assert not is_disabled(_FAULT)
    assert len(render_window._single_pane._chart.plot_manager.drawn_renders()) == len(_PRIMITIVES)


def test_process_survives_repaint_with_output_safety_installed(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, """
        from pathlib import Path
        from unittest.mock import patch

        from PyQt6.QtWidgets import QApplication
        from app.chart_pane import ChartPane
        from app.controller import MainWindow
        from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
        from provider_support import startup_registry
        from simplechart.api import ChartExtensionRender, FillBetweenRender, OHLCVSeries
        from simplechart.extensions._guard import is_disabled
        from test_extension_drawing import _FAULT, _HEALTHY, _exercise_view, _load_plugins, _set_extensions
        from test_duplicate_line_guard import _render
        from test_fill_between import _series

        def noop(*args: object, **kwargs: object) -> None:
            pass

        registry = startup_registry()
        app = QApplication([])
        with (
            patch.object(ChartPane, "_load", noop),
            patch.multiple(MainWindow, _select_earnings_symbol=noop,
                           _refresh_live_bars=noop, _refresh_level1=noop,
                           _refresh_watchlist_snapshots=noop),
            patch("app.controller.PROJECT_THEMES_DIR", Path("project-themes")),
            patch("app.controller.USER_THEMES_DIR", Path("user-themes")),
            patch("app.controller.initialize_keyring_credential_store",
                  return_value=CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test")),
        ):
            fault, healthy = _load_plugins(Path("plugins"))
            render = fault._render
            render_healthy = healthy._render

            def bad_fill(series: OHLCVSeries) -> ChartExtensionRender:
                result = render(series)
                line = result.series[0]
                result.fills.append(FillBetweenRender(
                    line.key, line.values, line.values + 1, "invalid-color", 0.5,
                ))
                return result

            def good_fill(series: OHLCVSeries) -> ChartExtensionRender:
                result = render_healthy(series)
                line = result.series[0]
                result.fills.append(FillBetweenRender(
                    line.key, line.values, line.values + 1, "#ff0000", 0.5,
                ))
                return result

            fault._render = bad_fill
            healthy._render = good_fill
            window = MainWindow("probe.db", provider_registry=registry)
            _set_extensions(window, _FAULT, _HEALTHY)
            _render(window, _series(20))
            _exercise_view(window)
            assert is_disabled(_FAULT) and not is_disabled(_HEALTHY)
            assert healthy.KEY in window._single_pane._chart.legend._labels
            plot = window._single_pane._chart.plot_manager
            assert plot._drawn[healthy.KEY][FillBetweenRender].item._paths
            window.close()
            print("paint survived", flush=True)
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "paint survived"
