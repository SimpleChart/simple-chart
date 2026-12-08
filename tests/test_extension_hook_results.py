from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock
import sys

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot

from app.controller import MainWindow
from app.extension_config import ExtensionConfigDialog
from app.extension_presenter import drawing_tool_entries
from app.state import ChartExtensionState
from chart.legend import DrawingToolPalette
from data.models import Timeframe
from plugin_faults import fault_plugin_source, isolated_extension_case, plugin_module, write_plugin
from provider_support import startup_registry
from realistic_errors import SECRET, assert_secret_absent
from simplechart.api import (
    AxisPolicy,
    ChartExtension,
    ChartExtensionAction,
    ChartExtensionConfig,
    ChartExtensionMutation,
    ChartExtensionRender,
    ChoiceParam,
    DragSession,
    DrawingSession,
    DrawingToolResult,
    FloatParam,
    HitTestResult,
    SeriesRender,
    ToolIconLine,
    ToolIconSpec,
    all_extensions,
)
from simplechart.extensions._base import _RenderPrimitive
from simplechart.extensions._guard import is_disabled, take_notices
from simplechart.plugins import load_plugin_directory
from test_output_safety import _run_probe
from test_plugin_isolation_window import (
    _FAULT,
    _FAULT_KEY,
    _FAULT_LABEL,
    _FAULT_NOTICE,
    _HEALTHY,
    _HEALTHY_KEY,
    _HEALTHY_LABEL,
    _Scene,
    _assert_cleared,
    _config_dialog_answers,
    _configure,
    _context_menu,
    _dialog_text,
    _drag_cancel,
    _drag_finish,
    _drag_move,
    _drag_start,
    _draw_advance,
    _draw_cancel,
    _draw_commit,
    _draw_preview,
    _draw_start,
    _fault_context_action,
    _healthy_context_action,
    _menu_picks,
    _notice_dialogs,
    _reload,
    _remove,
    _series,
    _toggle,
    _window,
)


def _add(scene: _Scene) -> None:
    _menu_picks(scene.monkeypatch, _FAULT_LABEL)
    _config_dialog_answers(scene.monkeypatch, ExtensionConfigDialog.DialogCode.Accepted)
    scene.window._single_pane._extensions.on_add_extension()


def _toolbar(scene: _Scene) -> None:
    # Build the real palette with the same entries MainWindow supplies at startup.
    palette = DrawingToolPalette(drawing_tool_entries(), lambda name: None, scene.window)
    palette.deleteLater()


def _switch(scene: _Scene) -> None:
    scene.window._single_pane._state.symbol = "QQQ"
    scene.window._single_pane._on_fetch_done(_series("QQQ", 40))


class _LateRender(ChartExtensionRender):
    reads = 0

    def iter_primitives(self) -> Iterator[_RenderPrimitive]:
        self.reads += 1
        if self.reads == 3:
            raise RuntimeError(SECRET)
        yield from super().iter_primitives()


class _BadLegendColor(str):
    def __format__(self, format_spec: str) -> str:
        raise RuntimeError(SECRET)


class _IdentityKey:
    def __hash__(self) -> int:
        return hash("color")

    def __eq__(self, other: object) -> bool:
        return other == "color"


@dataclass(frozen=True)
class _ResultCase:
    key: str
    hook: str
    trigger: Callable[[_Scene], None]
    result: object


_BAD_TRUTH = np.array([True, False])
_BAD_MUTATION = ChartExtensionMutation(_FAULT, "noop", [])  # type: ignore[arg-type]
_BAD_CONFIG = {"color": "#x", "extra": "keep this field"}

_CASES = [
    _ResultCase("constructor_result", "__new__", _switch, object()),
    _ResultCase("label_type", "label", _add, 4),
    _ResultCase("label_empty", "label", _add, ""),
    _ResultCase("label_config", "label", _configure, 4),
    _ResultCase("defaults_type", "default_params", _add, [1, 2]),
    _ResultCase("defaults_keys", "default_params", _add, {1: "number"}),
    _ResultCase("defaults_context_type", "default_params", _context_menu, []),
    _ResultCase("defaults_context_keys", "default_params", _context_menu, {1: "number"}),
    _ResultCase("defaults_color", "default_params", _add, _BAD_CONFIG),
    _ResultCase("defaults_float", "default_params", _add, {"step": FloatParam(1, minimum="x")}),  # type: ignore[arg-type]
    _ResultCase("defaults_choice", "default_params", _add, {"style": ChoiceParam("x", [1])}),  # type: ignore[list-item]
    _ResultCase("defaults_huge_int", "default_params", _add, {"length": 10**100}),
    _ResultCase("identity_type", "identity_params", _add, ["color"]),
    _ResultCase("identity_keys", "identity_params", _add, (_IdentityKey(),)),
    _ResultCase("identity_unhashable_key", "identity_params", _add, ([],)),
    _ResultCase("identity_typo", "identity_params", _add, ("missing",)),
    _ResultCase("identity_comparison", "identity_params", _add, ("color",)),
    _ResultCase("actions_outer", "context_actions", _context_menu, 4),
    _ResultCase("actions_items", "context_actions", _context_menu, [object()]),
    _ResultCase("action_name", "context_actions", _fault_context_action,
                [ChartExtensionAction(_BAD_TRUTH, "act", _FAULT_LABEL + " action")]),  # type: ignore[arg-type]
    _ResultCase("action_key", "context_actions", _fault_context_action,
                [ChartExtensionAction(_FAULT, _BAD_TRUTH, _FAULT_LABEL + " action")]),  # type: ignore[arg-type]
    _ResultCase("action_label", "context_actions", _context_menu,
                [ChartExtensionAction(_FAULT, "act", _BAD_TRUTH)]),  # type: ignore[arg-type]
    _ResultCase("action_label_spoof", "context_actions", _context_menu,
                [ChartExtensionAction(_FAULT, "act", Mock(spec=str))]),
    _ResultCase("action_mutation", "apply_action", _fault_context_action, object()),
    _ResultCase("hit_outer", "hit_test", _drag_start, object()),
    _ResultCase("hit_priority", "hit_test", _drag_start,
                HitTestResult(_FAULT, _FAULT_KEY, priority=np.array([1, 2]))),  # type: ignore[arg-type]
    _ResultCase("hit_unordered", "hit_test", _drag_start,
                HitTestResult(_FAULT, _FAULT_KEY, priority=float("nan"))),
    _ResultCase("hit_decimal", "hit_test", _drag_start,
                HitTestResult(_FAULT, _FAULT_KEY, priority=Decimal(10))),  # type: ignore[arg-type]
    _ResultCase("hit_fraction", "hit_test", _drag_start,
                HitTestResult(_FAULT, _FAULT_KEY, priority=Fraction(10))),  # type: ignore[arg-type]
    _ResultCase("hit_timedelta", "hit_test", _drag_start,
                HitTestResult(_FAULT, _FAULT_KEY, priority=np.timedelta64(1))),  # type: ignore[arg-type]
    _ResultCase("hit_handle", "hit_test", _context_menu,
                HitTestResult(_FAULT, np.array([_HEALTHY_KEY, _FAULT_KEY]))),  # type: ignore[arg-type]
    _ResultCase("hit_name", "hit_test", _drag_start,
                HitTestResult(_BAD_TRUTH, _FAULT_KEY)),  # type: ignore[arg-type]
    _ResultCase("drag_session", "begin_drag", _drag_start, []),
    _ResultCase("drag_render", "drag_to", _drag_move, 0),
    _ResultCase("drag_finish_mutation", "finish_drag", _drag_finish,
                ChartExtensionMutation(_BAD_TRUTH, "noop", {})),  # type: ignore[arg-type]
    _ResultCase("drag_cancel_mutation", "cancel_drag", _drag_cancel,
                ChartExtensionMutation(_FAULT, _BAD_TRUTH, {})),  # type: ignore[arg-type]
    _ResultCase("draw_start_result", "start_drawing", _draw_start, 4),
    _ResultCase("draw_session", "start_drawing", _draw_advance,
                DrawingToolResult(session=object())),  # type: ignore[arg-type]
    _ResultCase("draw_session_fields", "start_drawing", _draw_start,
                DrawingToolResult(session=DrawingSession(_FAULT, "draw", {}, []))),  # type: ignore[arg-type]
    _ResultCase("draw_advance_result", "advance_drawing", _draw_advance, None),
    _ResultCase("draw_commit_result", "commit_drawing", _draw_commit, []),
    _ResultCase("draw_result_render", "commit_drawing", _draw_commit,
                DrawingToolResult(
                    render=object(),  # type: ignore[arg-type]
                    mutation=ChartExtensionMutation(_FAULT, "noop", {}),
                    done=True,
                )),
    _ResultCase("draw_result_mutation", "advance_drawing", _draw_advance,
                DrawingToolResult(mutation=_BAD_MUTATION)),
    _ResultCase("draw_done", "advance_drawing", _draw_advance,
                DrawingToolResult(done=_BAD_TRUTH)),  # type: ignore[arg-type]
    _ResultCase("draw_cancel", "start_drawing", _draw_start,
                DrawingToolResult(cancel=_BAD_TRUTH)),  # type: ignore[arg-type]
    _ResultCase("draw_deactivate", "commit_drawing", _draw_commit,
                DrawingToolResult(done=True, deactivate_tool=_BAD_TRUTH)),  # type: ignore[arg-type]
    _ResultCase("draw_clear", "start_drawing", _draw_start,
                DrawingToolResult(done=True, clear_transient=_BAD_TRUTH)),  # type: ignore[arg-type]
    _ResultCase("draw_preview_render", "preview_drawing", _draw_preview, {}),
    _ResultCase("draw_cancel_mutation", "cancel_drawing", _draw_cancel, _BAD_MUTATION),
    _ResultCase("configure_outer", "config_for_series", _configure, []),
    _ResultCase("configure_label", "config_for_series", _configure,
                ChartExtensionConfig(_BAD_TRUTH, {})),  # type: ignore[arg-type]
    _ResultCase("configure_keys", "config_for_series", _configure,
                ChartExtensionConfig("Settings", {1: 2})),  # type: ignore[dict-item]
    _ResultCase("configure_color", "config_for_series", _configure,
                ChartExtensionConfig("Settings", _BAD_CONFIG)),
    _ResultCase("configure_merged", "default_params", _configure,
                {"color": FloatParam(1)}),
    _ResultCase("configure_mutation", "apply_config_to_series", _configure, _BAD_MUTATION),
    _ResultCase("remove_mutation", "remove_series", _remove, _BAD_MUTATION),
    _ResultCase("toggle_truth", "toggles_series_independently", _toggle, _BAD_TRUTH),
    _ResultCase("icon_outer", "toolbar_icon", _toolbar, {}),
    _ResultCase("icon_color", "toolbar_icon", _toolbar, ToolIconSpec((), color=object())),  # type: ignore[arg-type]
    _ResultCase("icon_width", "toolbar_icon", _toolbar, ToolIconSpec((), line_width="wide")),  # type: ignore[arg-type]
    _ResultCase("icon_lines", "toolbar_icon", _toolbar, ToolIconSpec(None)),  # type: ignore[arg-type]
    _ResultCase("icon_line_coords", "toolbar_icon", _toolbar,
                ToolIconSpec((ToolIconLine(0, 1, 2, 10**100),))),
    _ResultCase("mode_comparison", "add_mode", _add, np.array(["dialog", "toolbar"])),
    _ResultCase("target_comparison", "render_target", _reload, _BAD_TRUTH),
    _ResultCase("render_outer", "render", _reload, 1),
    _ResultCase("render_notice", "render", _reload, ChartExtensionRender(notice=7)),  # type: ignore[arg-type]
    _ResultCase("render_timestamp", "render", _reload,
                ChartExtensionRender(pending_history_start_ms=10**100)),
    _ResultCase("render_legend_color", "render", _reload, ChartExtensionRender(series=[
        SeriesRender(_FAULT_KEY, np.full(40, 100.0), _FAULT_LABEL, _BadLegendColor("#ff0000"), 1.0),
    ])),
    _ResultCase("render_late_iteration", "render", _reload, _LateRender()),
    _ResultCase("symbol_truth", "preserve_ui_state_per_symbol", _switch, _BAD_TRUTH),
]


def _session_scene(patch: MonkeyPatch, path: Path) -> _Scene:
    def unexpected_information(*args: object) -> None:
        raise AssertionError("Unexpected information dialog")

    patch.setattr("app.controller.show_information", unexpected_information)
    patch.setattr(MainWindow, "_refresh_live_bars", lambda window: None)
    plugins = path / "runtime_plugins"
    for stem, name, label in (("a_fault", _FAULT, _FAULT_LABEL), ("b_healthy", _HEALTHY, _HEALTHY_LABEL)):
        write_plugin(plugins, stem, fault_plugin_source(name=name, label=label, hits=True))
    load_plugin_directory(plugins)
    window = _window(startup_registry(), Mock(spec=QtBot), path, patch)
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5
    window._single_pane._on_fetch_done(_series("XBI", 40))
    return _Scene(window, plugin_module("a_fault"), plugin_module("b_healthy"), patch)


def _prepare(scene: _Scene, case: _ResultCase, patch: MonkeyPatch) -> None:
    window = scene.window
    if window._single_pane._state.symbol != "XBI":
        window._single_pane._state.symbol = "XBI"
        window._single_pane._on_fetch_done(_series("XBI", 40))
    window._single_pane._state.extensions = [
        ChartExtensionState(_FAULT, {"color": "#ff0000"}),
        ChartExtensionState(_HEALTHY, {"color": "#00ff00"}),
    ]
    _reload(scene)
    assert _FAULT_KEY in window._single_pane._chart.plot_manager.active_series_keys()
    if case.key in {"hit_handle", "hit_priority", "hit_unordered"}:
        patch.setattr(scene.fault, "ADD_MODE", "toolbar")
    if case.hook == "toolbar_icon" or case.trigger in {
        _draw_start, _draw_advance, _draw_preview, _draw_commit, _draw_cancel,
    }:
        patch.setattr(scene.fault, "ADD_MODE", "toolbar")
    state = window._single_pane._state.extensions[0]
    if case.key == "identity_comparison":
        state.params["color"] = np.array(["#ff0000", "#00ff00"])
    if case.key == "configure_merged":
        state.params["color"] = 10**1000
    if case.key.startswith("defaults_context"):
        window._single_pane._state.extensions.remove(state)

    def return_result(_self: ChartExtension, *args: object, **kwargs: object) -> object:
        scene.fault.CALLS.append(case.hook)
        return case.result

    patch.setattr(
        scene.fault.FaultExtension, case.hook, return_result, raising=case.hook != "__new__",
    )


def _drive(app: QApplication, action: Callable[[], None]) -> None:
    QTimer.singleShot(0, action)
    app.processEvents()
    app.processEvents()


def _verify_case(app: QApplication, scene: _Scene, case: _ResultCase, patch: MonkeyPatch) -> None:
    _prepare(scene, case, patch)
    window = scene.window
    calls = scene.fault.CALLS.count(case.hook)
    healthy_mutations = scene.healthy.STORE_CALLS.count("apply")
    healthy_actions = scene.healthy.CALLS.count("apply_action")
    healthy_records = window._cache.get_extension_records(scene.healthy.FaultStore.store_key, "XBI")
    if case.key.startswith("foreign_"):
        assert healthy_records, case.key
        stored_params = window._single_pane._extension_store.params_for(_HEALTHY, {})
        records_key = scene.healthy.FaultStore.params_key
        healthy_drawings = [dict(record) for record in stored_params[records_key]]
        assert healthy_drawings, case.key
    before_dialogs = set(window.findChildren(ExtensionConfigDialog))
    _drive(app, lambda: case.trigger(scene))
    assert scene.fault.CALLS.count(case.hook) > calls, case.key
    assert scene.healthy.STORE_CALLS.count("apply") == healthy_mutations, case.key
    assert scene.healthy.CALLS.count("apply_action") == healthy_actions, case.key
    assert window._cache.get_extension_records(scene.healthy.FaultStore.store_key, "XBI") == healthy_records, case.key
    if case.key.startswith("foreign_"):
        assert window._single_pane._extension_store.params_for(_HEALTHY, {})[records_key] == healthy_drawings, case.key
    assert is_disabled(_FAULT), case.key
    assert not is_disabled(_HEALTHY), case.key
    if case.key == "foreign_hit":
        assert window._single_pane._extension_runtime.drag_active, case.key
    if window._single_pane._extension_runtime.drag_active:
        assert window._single_pane._extension_runtime._drag_state is window._single_pane._state.get_extension(_HEALTHY)
        _drive(app, window._single_pane._extensions.on_drag_cancel)
    _assert_cleared(scene)
    if case.key in {
        "defaults_color", "defaults_float", "defaults_choice", "defaults_huge_int", "configure_color",
    }:
        assert set(window.findChildren(ExtensionConfigDialog)) == before_dialogs, case.key
    assert [_dialog_text(dialog) for dialog in _notice_dialogs(window)] == [_FAULT_NOTICE], case.key

    calls_after = scene.fault.CALLS[:]
    store_calls_after = scene.fault.STORE_CALLS[:]
    if window._single_pane._state.get_extension(_HEALTHY) is None:
        window._single_pane._state.extensions.append(ChartExtensionState(_HEALTHY, {}))
    _drive(app, lambda: case.trigger(scene))
    if window._single_pane._extension_runtime.drag_active:
        assert window._single_pane._extension_runtime._drag_state is window._single_pane._state.get_extension(_HEALTHY)
        _drive(app, window._single_pane._extensions.on_drag_cancel)
    healthy_actions = scene.healthy.CALLS.count("apply_action")
    _drive(app, lambda: _healthy_context_action(scene))
    assert scene.healthy.CALLS.count("apply_action") == healthy_actions + 1, case.key
    assert _HEALTHY_KEY in window._single_pane._chart.plot_manager.active_series_keys(), case.key
    assert scene.fault.CALLS == calls_after, case.key
    assert scene.fault.STORE_CALLS == store_calls_after, case.key
    notices = _notice_dialogs(window)
    assert [_dialog_text(dialog) for dialog in notices] == [_FAULT_NOTICE], case.key
    notices[0].close()
    app.processEvents()


def _valid_results(app: QApplication, scene: _Scene, patch: MonkeyPatch) -> None:
    window = scene.window
    window._single_pane._state.extensions = [ChartExtensionState(_FAULT, {}), ChartExtensionState(_HEALTHY, {})]
    _reload(scene)

    class _Names(StrEnum):
        FAULT = _FAULT

    class SpecialHit(HitTestResult):
        pass

    for fault_priority, healthy_priority in (
        (np.int64(11), np.float32(10)),
        (np.bool_(True), False),
        (float("inf"), np.float64(12)),
        (2**53, 2**53 + 1),
    ):
        patch.setattr(scene.fault.FaultExtension, "hit_test", lambda *args: SpecialHit(
            _FAULT, _FAULT_KEY, priority=fault_priority,
        ))
        patch.setattr(scene.healthy.FaultExtension, "hit_test", lambda *args: HitTestResult(
            _HEALTHY, _HEALTHY_KEY, priority=healthy_priority,
        ))
        _drive(app, lambda: _drag_start(scene))
        assert window._single_pane._extension_runtime._drag_state is window._single_pane._state.get_extension(_FAULT)
        _drive(app, window._single_pane._extensions.on_drag_cancel)

    patch.setattr(scene.fault.FaultExtension, "context_actions", lambda *args: iter([
        ChartExtensionAction(_Names.FAULT, "act", _FAULT_LABEL + " action"),
    ]))
    calls = scene.fault.CALLS.count("apply_action")
    _drive(app, lambda: _fault_context_action(scene))
    assert scene.fault.CALLS.count("apply_action") == calls + 1

    patch.setattr(scene.fault.FaultExtension, "add_mode", lambda *args: "dialog")
    offered = _menu_picks(patch, None)
    _drive(app, window._single_pane._extensions.on_add_extension)
    assert _FAULT_LABEL in offered
    patch.setattr(scene.fault.FaultExtension, "toggles_series_independently", lambda *args: np.bool_(True))
    _drive(app, lambda: _toggle(scene))
    assert window._single_pane._state.extensions[0].series_visibility == {_FAULT_KEY: False}

    patch.setattr(scene.fault.FaultExtension, "add_mode", lambda *args: "toolbar")
    line = ToolIconLine(np.int64(2), 1, 3, 4)  # type: ignore[arg-type]
    patch.setattr(scene.fault.FaultExtension, "toolbar_icon", lambda *args: ToolIconSpec(
        iter([line]),  # type: ignore[arg-type]
    ))
    entries = drawing_tool_entries()
    assert (_FAULT, _FAULT_LABEL, ToolIconSpec((line,))) in entries
    _drive(app, lambda: _toolbar(scene))
    assert not _notice_dialogs(window)


def _foreign_results(app: QApplication, scene: _Scene, patch: MonkeyPatch, selected: str) -> None:
    window = scene.window
    if window._single_pane._state.symbol != "XBI":
        window._single_pane._state.symbol = "XBI"
        window._single_pane._on_fetch_done(_series("XBI", 40))
    store = scene.healthy.FaultStore
    patch.setattr(store, "extension_name", _HEALTHY)
    patch.setattr(store, "session_axis", AxisPolicy.FIXED_ON)
    window._single_pane._extension_store.apply(ChartExtensionMutation(_HEALTHY, "add", {"record": {"price": 100}}))
    record, = window._cache.get_extension_records(store.store_key, "XBI")
    delete = ChartExtensionMutation(_HEALTHY, "delete", {"record": dict(record.payload, id=record.record_id)})
    cases = (
        _ResultCase("foreign_delete", "apply_action", _fault_context_action, delete),
        _ResultCase("foreign_action", "context_actions", _fault_context_action,
                    [ChartExtensionAction(_HEALTHY, "act", _FAULT_LABEL + " action")]),
        _ResultCase("foreign_hit", "hit_test", _drag_start,
                    HitTestResult(_HEALTHY, _HEALTHY_KEY, priority=100)),
        _ResultCase("foreign_drag", "begin_drag", _drag_start,
                    DragSession(_HEALTHY, _HEALTHY_KEY, {}, {})),
        _ResultCase("foreign_drawing_session", "start_drawing", _draw_start,
                    DrawingToolResult(session=DrawingSession(_HEALTHY, "draw", {}, {}))),
        _ResultCase("foreign_drawing_mutation", "start_drawing", _draw_start,
                    DrawingToolResult(mutation=delete, done=True)),
    )
    for case in cases:
        if not selected or selected == case.key:
            with isolated_extension_case(case.key), patch.context() as local:
                print(f"Checking {case.key}", file=sys.stderr, flush=True)
                _verify_case(app, scene, case, local)


def run_result_cases(path: Path, selected: str = "") -> None:
    assert sys.excepthook.__module__ == "simplechart.output_safety"
    app = QApplication([])
    with MonkeyPatch.context() as patch:
        scene = _session_scene(patch, path)
        try:
            for case in _CASES:
                if selected and selected != case.key:
                    continue
                with isolated_extension_case(case.key), patch.context() as local:
                    print(f"Checking {case.key}", file=sys.stderr, flush=True)
                    _verify_case(app, scene, case, local)
            if not selected or selected == "valid":
                print("Checking valid", file=sys.stderr, flush=True)
                with patch.context() as local:
                    _valid_results(app, scene, local)
            if not selected or selected.startswith("foreign_"):
                _foreign_results(app, scene, patch, selected)
        finally:
            scene.window.close()
    print("hook results survived")


def test_junk_hook_results_through_the_main_window(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, """
        from pathlib import Path
        from test_extension_hook_results import run_result_cases

        run_result_cases(Path.cwd())
    """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "hook results survived"
    assert_secret_absent(result.stderr)


def test_registration_checks_before_recording_and_loader_continues(tmp_path: Path) -> None:
    valid = fault_plugin_source(name="p5_earlier", label="Earlier", with_store=False)
    failures = {
        "name_empty": ("name", "' '[:0]"),
        "name_type": ("name", "1"),
        "label_empty": ("label", "''"),
        "label_type": ("label", "[]"),
        "default_type": ("default_params", "[]"),
        "default_keys": ("default_params", "{1: 2}"),
        "identity_type": ("identity_params", "['color']"),
        "identity_key": ("identity_params", "('',)"),
        "identity_nonstring": ("identity_params", "(1,)"),
    }
    probe_source = """
        from pathlib import Path
        from test_extension_hook_results import verify_failed_registration

        verify_failed_registration(Path.cwd(), {valid!r}, {failures!r})
    """
    result = _run_probe(tmp_path, probe_source.format(valid=valid, failures=failures))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "registration isolated"
    assert_secret_absent(result.stderr)


def verify_failed_registration(path: Path, valid: str, failures: dict[str, tuple[str, str]]) -> None:
    path = path / "plugins"
    write_plugin(path, "a_earlier", valid + dedent("""
        class FailedReplacement(FaultExtension):
            def identity_params(self) -> tuple[str, ...]:
                return ("unknown",)

        try:
            register_extension(FailedReplacement)
        except ValueError:
            pass
        else:
            raise AssertionError("A replacement with invalid declarations was accepted")
    """))
    for file, (hook, result) in failures.items():
        source = fault_plugin_source(name=f"p5_invalid_{file}", label="Invalid", with_store=False).replace(
            "register_extension(FaultExtension)",
            f"FaultExtension.{hook} = lambda self: {result}\nregister_extension(FaultExtension)",
        )
        write_plugin(path, "b_" + file, source)
    write_plugin(path, "c_healthy", fault_plugin_source(name="p5_healthy", label="Healthy", with_store=False))
    load_plugin_directory(path)
    registry = all_extensions()
    assert set(registry) == {"p5_earlier", "p5_healthy"}
    earlier = plugin_module("a_earlier").FaultExtension
    assert registry["p5_earlier"] is earlier
    assert registry["p5_healthy"] is plugin_module("c_healthy").FaultExtension
    assert sorted(take_notices()) == sorted(
        f"Plugin 'b_{file}.py' could not be loaded and was skipped." for file in failures
    )
    print("registration isolated")
