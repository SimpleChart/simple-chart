"""
app/extension_presenter.py

Coordinates chart extensions (indicators and drawing tools) between the
headless ChartExtensionRuntime, the ChartWidget (PlotManager + legend +
drawing palette), and user interactions (clicks, drags, previews, context
menus, configuration dialogs, and plugin fault cleanup/notices).
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterable
from typing import Any

from PyQt6.QtCore import QLine, QObject, QTimer, Qt
from PyQt6.QtGui import QColor, QCursor, QPen
from PyQt6.QtWidgets import QMenu, QWidget

from app.chart_events import CHART_EVENT_PREFIX
from app.dialogs import (
    ApplicationMessageDialog,
    MessageKind,
    show_information,
    show_warning,
)
from app.errors import ErrorContext, report_error
from app.extension_config import ExtensionConfigDialog
from app.extension_runtime import (
    ChartExtensionRenderPass,
    ChartExtensionRuntime,
    _declared_extensions,
    _extension_lookback_bars,
    extension_adds_with,
    guarded_extension,
)
from app.state import ChartExtensionState, State
from chart.plot_manager import RenderAddress
from chart.window import ChartWidget
from data.models import OHLCVSeries, Timeframe
from simplechart.api import (
    ChartEvent,
    ChartExtension,
    ChartExtensionAddMode,
    ChartExtensionMutation,
    ChartExtensionRender,
    ChoiceParam,
    DrawingSession,
    DrawingToolResult,
    LINE_STYLE_OPTIONS,
    MarkerRender,
    RENDER_CHART,
    ToolIconSpec,
    all_extensions,
)
from simplechart.extensions._guard import (
    call_extension,
    is_disabled,
    set_disable_handler,
    take_notices,
)
from simplechart.extensions._registry import extension_label
from simplechart.extensions._returns import checked_name, checked_params, checked_truth

_LOGGER = logging.getLogger(__name__)

_EXTENSION_NOTICE_TITLE = "Startup Notice"
_DRAWING_PREVIEW_FRAME_MS = 16

DEFAULT_INITIAL_EXTENSIONS: list[tuple[str, dict[str, Any]]] = [
    ("sma", {"days": 5, "color": "#FFA500", "line_width": 1.0, "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS)}),  # amber
    ("sma", {"days": 20, "color": "#00CED1", "line_width": 1.0, "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS)}),  # teal
    ("sma", {"days": 50, "color": "#1E90FF", "line_width": 1.0, "line_style": ChoiceParam("solid", LINE_STYLE_OPTIONS)}),  # blue
]

_TOOLBAR_TOOL_ORDER = (
    "horizontal_line",
    "vertical_line",
    "trend_line",
    "poly_line",
    "fib_retracement",
    "erase",
)


def initial_extension_states(
    specs: Iterable[tuple[str, dict[str, Any]]] = DEFAULT_INITIAL_EXTENSIONS,
) -> list[ChartExtensionState]:
    states: list[ChartExtensionState] = []
    for name, params in specs:
        extension = guarded_extension(name)
        defaults = (
            call_extension(name, extension.default_params, check=checked_params)
            if extension is not None
            else None
        )
        states.append(
            ChartExtensionState(name=name, params=copy.deepcopy((defaults or {}) | params))
        )
    return states


def preserves_ui_state_per_symbol(extension_name: str) -> bool:
    extension = guarded_extension(extension_name)
    if extension is None:
        return False
    return bool(
        call_extension(extension_name, extension.preserve_ui_state_per_symbol, check=checked_truth)
    )


def checked_toolbar_icon(icon: ToolIconSpec | None, _name: str) -> ToolIconSpec | None:
    if icon is None:
        return None
    # Validate Qt conversions before the palette starts painting the icon.
    color, width = icon.color, icon.line_width
    QPen(QColor(color), width)
    lines = tuple(icon.lines)
    for line in lines:
        QLine(line.x1, line.y1, line.x2, line.y2)
    return ToolIconSpec(lines, color, width)


def drawing_tool_entries() -> list[tuple[str, str, ToolIconSpec | None]]:
    toolbar: dict[str, ChartExtension] = {}
    for name in all_extensions():
        tool = guarded_extension(name)
        if tool is None:
            continue
        if extension_adds_with(name, tool, ChartExtensionAddMode.TOOLBAR):
            toolbar[name] = tool
    ordered = [name for name in _TOOLBAR_TOOL_ORDER if name in toolbar]
    ordered += sorted(name for name in toolbar if name not in _TOOLBAR_TOOL_ORDER)
    entries: list[tuple[str, str, ToolIconSpec | None]] = []
    for name in ordered:
        label = call_extension(name, toolbar[name].label, check=checked_name)
        icon = call_extension(name, toolbar[name].toolbar_icon, check=checked_toolbar_icon)
        if label is not None and not is_disabled(name):
            entries.append((name, label, icon))
    return entries


class ExtensionPresenter(QObject):
    """
    Owns extension rendering, drawing/drag interaction state, per-symbol UI
    state save/restore, add/configure/toggle/remove dialogs, and fault cleanup.
    """

    def __init__(
        self,
        parent_widget: QWidget,
        state: State,
        runtime: ChartExtensionRuntime,
        *,
        get_interactive_series: Callable[[], OHLCVSeries | None],
        get_current_series: Callable[[], OHLCVSeries | None],
        get_current_request: Callable[[], object],
        get_event_markers: Callable[[OHLCVSeries], list[MarkerRender]],
        reload_extensions: Callable[..., None],
        flush_held_history_merge: Callable[[], None],
        is_stopping: Callable[[], bool],
        get_initial_extensions: Callable[[], list[tuple[str, dict[str, Any]]]] = (
            lambda: DEFAULT_INITIAL_EXTENSIONS
        ),
        show_warning_fn: Callable[[QWidget | None, str, str], None] = show_warning,
        show_information_fn: Callable[[QWidget | None, str, str], None] = show_information,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._parent_widget = parent_widget
        self._state = state
        self._runtime = runtime
        self._chart: ChartWidget | None = None
        self._get_interactive_series = get_interactive_series
        self._get_current_series = get_current_series
        self._get_current_request = get_current_request
        self._get_event_markers = get_event_markers
        self._reload_extensions = reload_extensions
        self._flush_held_history_merge = flush_held_history_merge
        self._is_stopping = is_stopping
        self._get_initial_extensions = get_initial_extensions
        self._show_warning = show_warning_fn
        self._show_information = show_information_fn

        self.active_drawing_tool: str | None = None
        self.drawing_session: DrawingSession | None = None
        self.preview_keys: set[RenderAddress] = set()
        self.loaded_symbol: str | None = None
        self.per_symbol_state: dict[str, list[ChartExtensionState]] = {}

        self._turned_off_extensions: set[str] = set()
        self._notice_dialogs: list[ApplicationMessageDialog] = []
        self._cleanup_scheduled = False
        self._pending_preview_event: ChartEvent | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_DRAWING_PREVIEW_FRAME_MS)
        self._preview_timer.timeout.connect(self.flush_drawing_preview)

        self._state.extensions = initial_extension_states(self._get_initial_extensions())

    def attach_chart(self, chart: ChartWidget) -> None:
        self._chart = chart

    @property
    def _attached_chart(self) -> ChartWidget:
        assert self._chart is not None
        return self._chart

    @property
    def interacting(self) -> bool:
        return self.drawing_session is not None or self._runtime.drag_active

    def stop(self) -> None:
        if self._preview_timer.isActive():
            self._preview_timer.stop()
        for dialog in tuple(self._notice_dialogs):
            dialog.close()
        self._notice_dialogs.clear()

    def install_disable_handler(self) -> None:
        set_disable_handler(self.on_extensions_turned_off)
        self.schedule_cleanup()

    def uninstall_disable_handler(self) -> None:
        set_disable_handler(None)

    # ------------------------------------------------------------------
    # Per-symbol state & lookback
    # ------------------------------------------------------------------

    def lookback_bars_for(self, symbol: str, timeframe: Timeframe) -> int:
        """
        Longest history lookback among the extensions the symbol's chart will
        show, mirroring the extension set switch_symbol_state restores for it.
        """
        if symbol == self.loaded_symbol:
            states = self._state.extensions
        elif symbol in self.per_symbol_state:
            states = self.per_symbol_state[symbol]
        else:
            states = initial_extension_states(self._get_initial_extensions())
        declared = _declared_extensions(state.name for state in states)
        lookbacks: list[tuple[str, int]] = []
        for state in states:
            name = state.name
            if name in declared:
                extension, unit = declared[name]
                bars = _extension_lookback_bars(name, extension, state.params, timeframe, unit)
                if bars is not None:
                    lookbacks.append((name, bars))
        return max(
            (bars for name, bars in lookbacks if bars is not None and not is_disabled(name)),
            default=0,
        )

    def switch_symbol_state(self, symbol: str) -> None:
        """Save preserved extension UI state for the leaving symbol and restore for symbol."""
        if self.loaded_symbol is not None and self.loaded_symbol != symbol:
            self.per_symbol_state[self.loaded_symbol] = [
                ChartExtensionState(
                    name=s.name,
                    params=copy.deepcopy(s.params),
                    visible=s.visible,
                    series_visibility=copy.deepcopy(s.series_visibility),
                )
                for s in self._state.extensions
                if preserves_ui_state_per_symbol(s.name)
            ]
        if self.loaded_symbol != symbol:
            if symbol in self.per_symbol_state:
                self._state.extensions = [
                    ChartExtensionState(
                        name=s.name,
                        params=copy.deepcopy(s.params),
                        visible=s.visible,
                        series_visibility=copy.deepcopy(s.series_visibility),
                    )
                    for s in self.per_symbol_state[symbol]
                ]
            else:
                self._state.extensions = initial_extension_states(self._get_initial_extensions())
        self.loaded_symbol = symbol

    # ------------------------------------------------------------------
    # Rendering to PlotManager and Legend
    # ------------------------------------------------------------------

    def draw_all(
        self,
        series: OHLCVSeries,
        history_complete: bool,
    ) -> list[ChartExtensionRenderPass]:
        render_passes = self._runtime.render_all(series, history_complete)
        for render_pass in render_passes:
            self.draw_extension_render(render_pass)
        self.remove_stale_renders(render_passes)
        return render_passes

    def draw_extension_render(self, render_pass: ChartExtensionRenderPass) -> None:
        name = render_pass.state.name
        if is_disabled(name):
            return
        if render_pass.render_target != RENDER_CHART:
            try:
                self._attached_chart.ensure_extension_panel(render_pass.render_target)
            except RuntimeError as exc:
                context = ErrorContext("Adding the indicator panel")
                self._show_warning(
                    self._parent_widget,
                    "Panel Limit Reached",
                    report_error(_LOGGER, exc, context),
                )
                return
        self._draw_render_content(render_pass.render, render_pass.state)

    def draw_drag_render(self, render_pass: ChartExtensionRenderPass) -> None:
        pm = self._attached_chart.plot_manager
        with pm.preserving_viewport():
            # A drag changes only position; skip per-frame legend repolish.
            self._draw_render_content(render_pass.render, render_pass.state, drag=True)

    def _draw_render_content(
        self,
        render: ChartExtensionRender,
        ind_state: ChartExtensionState,
        *,
        drag: bool = False,
    ) -> None:
        call_extension(ind_state.name, self._draw_render_primitives, render, ind_state, drag)

    def _draw_render_primitives(
        self,
        render: ChartExtensionRender,
        ind_state: ChartExtensionState,
        drag: bool,
    ) -> None:
        chart = self._attached_chart
        pm = chart.plot_manager
        entries: list[tuple[str, str, str, bool]] = []
        rendered_keys: set[str] = set()
        marker_keys: set[str] = set()
        for primitive in render.iter_primitives():
            key = primitive.key
            if drag:
                (marker_keys if isinstance(primitive, MarkerRender) else rendered_keys).add(key)
            visible = ind_state.series_visibility.get(key, ind_state.visible)
            legend_entry = pm.draw_primitive(
                primitive,
                state_visible=visible,
                update_legend=not drag,
                extension_name=ind_state.name,
            )
            if legend_entry is not None:
                entries.append((key, *legend_entry))
        for key, label, color, visible in entries:
            chart.legend.add_extension(key, label, color)
            chart.legend.update_color(key, color)
            chart.legend.set_extension_visible(key, visible)
        for key in rendered_keys - marker_keys:
            pm.remove_marker(key)

    def draw_preview_render(self, render_pass: ChartExtensionRenderPass) -> None:
        pm = self._attached_chart.plot_manager
        with pm.preserving_viewport():
            new_keys = call_extension(
                render_pass.state.name, self._draw_preview_content, render_pass,
            )
            if new_keys is not None:
                self.remove_render_items(self.preview_keys - new_keys)
                self.preview_keys = new_keys

    def _draw_preview_content(
        self, render_pass: ChartExtensionRenderPass,
    ) -> set[RenderAddress]:
        pm = self._attached_chart.plot_manager
        new_keys: set[RenderAddress] = set()
        for primitive in render_pass.render.iter_primitives():
            new_keys.add(pm.render_address(primitive))
            pm.draw_primitive(primitive, extension_name=render_pass.state.name)
        return new_keys

    def clear_preview_render(self) -> None:
        if not self.preview_keys:
            return
        pm = self._attached_chart.plot_manager
        with pm.preserving_viewport():
            self.remove_render_items(self.preview_keys)
        self.preview_keys.clear()
        pm.refresh(preserve_view=True)

    def refresh_chart_event_markers(self) -> set[str]:
        series = self._get_interactive_series()
        markers = self._get_event_markers(series) if series is not None else []
        plot = self._attached_chart.plot_manager
        active = {marker.key for marker in markers}
        for marker in markers:
            plot.update_marker(marker)
        for key in plot.active_marker_keys():
            if key.startswith(CHART_EVENT_PREFIX) and key not in active:
                plot.remove_marker(key)
        return active

    def _render_pass_addresses(
        self, render_pass: ChartExtensionRenderPass,
    ) -> set[RenderAddress]:
        pm = self._attached_chart.plot_manager
        return {pm.render_address(item) for item in render_pass.render.iter_primitives()}

    def remove_stale_renders(
        self, render_passes: list[ChartExtensionRenderPass],
    ) -> None:
        pm = self._attached_chart.plot_manager
        active: set[RenderAddress] = set()
        for render_pass in render_passes:
            addresses = call_extension(
                render_pass.state.name,
                self._render_pass_addresses,
                render_pass,
            )
            if addresses is not None:
                active.update(addresses)
        active.update((key, MarkerRender) for key in self.refresh_chart_event_markers())
        drawn = pm.drawn_renders()
        self.remove_render_items(
            (address for address in drawn if address not in active),
            updated_keys=(key for key, _ in drawn),
        )
        pm.scrub_orphan_markers({key for key, kind in active if kind is MarkerRender})

    def remove_render_items(
        self,
        addresses: Iterable[RenderAddress],
        *,
        updated_keys: Iterable[str] = (),
    ) -> None:
        chart = self._attached_chart
        pm = chart.plot_manager
        keys = set(updated_keys)
        for key, kind in addresses:
            pm.remove_primitive(key, kind)
            keys.add(key)
        for key in keys:
            if not pm.has_legend_owner(key):
                chart.legend.remove_extension(key)

    # ------------------------------------------------------------------
    # Interactive drawing, drag, and context menus
    # ------------------------------------------------------------------

    def _menu_choice_applies(self, request: object) -> bool:
        return (
            self._get_current_request() is request
            and self._get_interactive_series() is not None
        )

    def end_interaction_sessions(self) -> None:
        self._attached_chart.interactions.cancel_drag()
        self.end_drawing_session()

    def end_drawing_session(self) -> ChartExtensionMutation | None:
        if self.drawing_session is None:
            return None
        mutation = self._runtime.cancel_drawing(self.drawing_session)
        self.clear_pending_preview()
        self.drawing_session = None
        self.clear_preview_render()
        return mutation

    def clear_pending_preview(self) -> None:
        self._pending_preview_event = None
        if self._preview_timer.isActive():
            self._preview_timer.stop()

    def set_active_drawing_tool(self, extension_name: str | None) -> None:
        self.active_drawing_tool = extension_name
        self._attached_chart.set_active_drawing_tool(extension_name)

    def on_drawing_tool_selected(self, extension_name: str) -> None:
        if is_disabled(extension_name):
            self._attached_chart.set_active_drawing_tool(self.active_drawing_tool)
            return
        if self.drawing_session is not None:
            self._runtime.cancel_drawing(self.drawing_session)
            self.clear_pending_preview()
            self.drawing_session = None
            self.clear_preview_render()
        if is_disabled(extension_name):
            self._attached_chart.set_active_drawing_tool(self.active_drawing_tool)
        else:
            self.set_active_drawing_tool(extension_name)
        self._flush_held_history_merge()

    def on_bar_clicked(self, x_pos: float, y_pos: float, px_x: float, px_y: float) -> None:
        series = self._get_interactive_series()
        if series is None or self.active_drawing_tool is None:
            return
        event = self._runtime.chart_event(
            series, x_pos, y_pos, pixel_size_x=px_x, pixel_size_y=px_y,
        )
        if self.drawing_session is None:
            name = self.active_drawing_tool
            result = self._runtime.start_drawing(name, series, event)
            self._handle_drawing_result(name, result)
            return
        name = self.drawing_session.extension_name
        result = self._runtime.advance_drawing(series, self.drawing_session, event)
        self._handle_drawing_result(name, result)

    def on_mouse_move(self, x_pos: float, y_pos: float, px_x: float, px_y: float) -> None:
        series = self._get_interactive_series()
        if series is None or self.drawing_session is None:
            return
        self._pending_preview_event = self._runtime.chart_event(
            series, x_pos, y_pos, pixel_size_x=px_x, pixel_size_y=px_y,
        )
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def flush_drawing_preview(self) -> None:
        series = self._get_current_series()
        if series is None or self.drawing_session is None:
            self._pending_preview_event = None
            return
        event = self._pending_preview_event
        self._pending_preview_event = None
        if event is None:
            return
        render_pass = self._runtime.preview_drawing(series, self.drawing_session, event)
        if render_pass is not None:
            self.draw_preview_render(render_pass)

    def _handle_drawing_result(self, name: str, result: DrawingToolResult) -> None:
        if result.render is not None and self._get_current_series() is not None:
            render_pass = ChartExtensionRenderPass(
                state=ChartExtensionState(name=name, params={}),
                render=result.render,
                render_target=RENDER_CHART,
            )
            self.draw_preview_render(render_pass)
            if is_disabled(name):
                return
        if result.cancel or result.done:
            self.clear_pending_preview()
            self.drawing_session = None
            self.clear_preview_render()
            if result.deactivate_tool:
                self.set_active_drawing_tool(None)
            if result.mutation is not None or result.clear_transient:
                self._reload_extensions(draw_bars=False, preserve_view=True)
            self._flush_held_history_merge()
            return
        self.drawing_session = result.session

    def on_commit_shortcut(self) -> None:
        series = self._get_current_series()
        if self.drawing_session is None or series is None:
            return
        name = self.drawing_session.extension_name
        result = self._runtime.commit_drawing(series, self.drawing_session)
        self._handle_drawing_result(name, result)

    def on_cancel_shortcut(self) -> None:
        if self.drawing_session is None:
            self.set_active_drawing_tool(None)
            return
        mutation = self.end_drawing_session()
        self.set_active_drawing_tool(None)
        if mutation is not None:
            self._reload_extensions(draw_bars=False, preserve_view=True)
        self._flush_held_history_merge()

    def on_drag_start(self, x_pos: float, y_pos: float, px_x: float, px_y: float) -> bool:
        series = self._get_interactive_series()
        if series is None:
            return False
        event = self._runtime.chart_event(
            series, x_pos, y_pos, pixel_size_x=px_x, pixel_size_y=px_y,
        )
        return bool(self._runtime.begin_drag(series, event))

    def on_drag_move(self, x_pos: float, y_pos: float, px_x: float, px_y: float) -> None:
        series = self._get_current_series()
        if series is None:
            return
        event = self._runtime.chart_event(
            series, x_pos, y_pos, pixel_size_x=px_x, pixel_size_y=px_y,
        )
        render_pass = self._runtime.drag_to(series, event)
        if render_pass is not None:
            self.draw_drag_render(render_pass)

    def on_drag_finish(self, x_pos: float, y_pos: float, px_x: float, px_y: float) -> None:
        series = self._get_current_series()
        if series is None:
            return
        event = self._runtime.chart_event(
            series, x_pos, y_pos, pixel_size_x=px_x, pixel_size_y=px_y,
        )
        render_pass = self._runtime.drag_to(series, event)
        if render_pass is not None:
            self.draw_drag_render(render_pass)
        self._runtime.finish_drag(series, event)
        self._reload_extensions(draw_bars=False, preserve_view=True)
        self._flush_held_history_merge()

    def on_drag_cancel(self) -> None:
        if not self._runtime.drag_active:
            return
        self._runtime.cancel_drag()
        self._reload_extensions(draw_bars=False, preserve_view=True)
        self._flush_held_history_merge()

    def on_bar_right_clicked(
        self, x_pos: float, y_pos: float, px_x: float, px_y: float,
    ) -> None:
        series = self._get_interactive_series()
        if series is None:
            return
        event = self._runtime.chart_event(
            series, x_pos, y_pos, button="right", pixel_size_x=px_x, pixel_size_y=px_y,
        )
        if self.drawing_session is None and self._show_drawing_context_menu(series, event):
            return
        actions = self._runtime.context_actions(series, event)
        if not actions:
            return
        menu = QMenu(self._parent_widget)
        qactions = [(menu.addAction(action.label), action) for action in actions]
        request = self._get_current_request()
        selected = menu.exec(QCursor.pos())
        if not self._menu_choice_applies(request):
            return
        for qaction, action in qactions:
            if selected == qaction:
                self._runtime.apply_action(series, action, event)
                self._reload_extensions(draw_bars=False)
                return

    def _show_drawing_context_menu(self, series: OHLCVSeries, event: ChartEvent) -> bool:
        hit = self._runtime.drawing_hit_test(series, event)
        if hit is None:
            return False
        menu = QMenu(self._parent_widget)
        configure_action = None
        state = self._state.get_extension_by_series_key(hit.handle_key)
        request_config = self._runtime.config_request(hit.handle_key)
        if state is not None and is_disabled(state.name):
            return False
        if request_config is not None:
            configure_action = menu.addAction("Configure...")
        remove_action = menu.addAction("Remove")
        request = self._get_current_request()
        selected = menu.exec(QCursor.pos())
        if not self._menu_choice_applies(request):
            return True
        if configure_action is not None and selected == configure_action:
            self.on_extension_configure(hit.handle_key)
            return True
        if selected == remove_action:
            self.on_extension_remove(hit.handle_key)
            return True
        return True

    # ------------------------------------------------------------------
    # Legend toggle, configure, remove, and add dialogs
    # ------------------------------------------------------------------

    def on_extension_toggled(self, series_key: str) -> None:
        result = self._runtime.toggle_visibility(series_key)
        if result is None:
            return
        chart = self._attached_chart
        keys, visible = result
        for key in keys:
            chart.plot_manager.set_visible(key, visible)
            chart.legend.set_extension_visible(key, visible)

    def on_extension_configure(self, series_key: str) -> None:
        state = self._state.get_extension_by_series_key(series_key)
        if state is None:
            return
        request = self._runtime.config_request(series_key)
        if request is None:
            return
        dialog = call_extension(
            state.name,
            ExtensionConfigDialog,
            extension_label=request.label,
            params=request.params,
            parent=self._parent_widget,
        )
        if dialog is not None and dialog.exec() == ExtensionConfigDialog.DialogCode.Accepted:
            params = call_extension(state.name, dialog.result_params)
            if params is None:
                return
            duplicate = self._runtime.apply_config(series_key, params)
            if duplicate is not None:
                self._show_duplicate_message(duplicate)
                return
            self._reload_extensions(draw_bars=False)

    def _show_duplicate_message(self, duplicate: ChartExtensionState) -> None:
        chart = self._attached_chart
        label = next(
            (text for key in duplicate.series_keys if (text := chart.legend.extension_text(key))),
            extension_label(duplicate.name),
        )
        self._show_information(
            self._parent_widget,
            "Indicator Already on Chart",
            f"{label} is already on this chart. Use Configure on it to change its settings.",
        )

    def on_extension_remove(self, series_key: str) -> None:
        removal = self._runtime.remove(series_key)
        if removal is None:
            return
        chart = self._attached_chart
        pm = chart.plot_manager
        with pm.preserving_viewport():
            for key in removal.series_keys:
                pm.remove_extension(key)
                chart.legend.remove_extension(key)
            if removal.release_panel:
                chart.release_extension_panel(removal.render_target)
        self._reload_extensions(draw_bars=False, preserve_view=True)

    def on_add_extension(self) -> None:
        entries: list[tuple[str, str, ChartExtension]] = []
        for name in all_extensions():
            extension = guarded_extension(name)
            if extension is None:
                continue
            if not extension_adds_with(name, extension, ChartExtensionAddMode.DIALOG):
                continue
            label = call_extension(name, extension.label, check=checked_name)
            if label is not None:
                entries.append((label, name, extension))
        if not entries:
            return

        entries.sort(key=lambda entry: (entry[0].casefold(), entry[1]))
        menu = QMenu(self._parent_widget)
        actions = {
            menu.addAction(label): (name, extension)
            for label, name, extension in entries
        }
        action = menu.exec(QCursor.pos())
        if action not in actions:
            return

        name, extension = actions[action]
        ext_label = call_extension(name, extension.label, check=checked_name)
        params = call_extension(name, extension.default_params, check=checked_params)
        if ext_label is None or params is None:
            return
        dialog = call_extension(
            name,
            ExtensionConfigDialog,
            extension_label=ext_label,
            params=params,
            parent=self._parent_widget,
        )
        if dialog is not None and dialog.exec() == ExtensionConfigDialog.DialogCode.Accepted:
            edited_params = call_extension(name, dialog.result_params)
            if edited_params is None:
                return
            proposed = ChartExtensionState(name=name, params=edited_params)
            duplicate = self._runtime.duplicate_extension(extension, proposed)
            if duplicate is not None:
                self._show_duplicate_message(duplicate)
                return
            if is_disabled(name):
                return
            self._state.extensions.append(proposed)
            self._reload_extensions(draw_bars=False)

    # ------------------------------------------------------------------
    # Plugin fault cleanup & notices
    # ------------------------------------------------------------------

    def on_extensions_turned_off(self, names: frozenset[str]) -> None:
        """
        Runs inside the failing extension call: clear its items and interaction
        state now, then redraw and announce once the call has unwound.
        """
        chart = self._attached_chart
        if names:
            self.remove_render_items(chart.plot_manager.drawn_renders(names))
            self._release_unused_panels(names)
        session = self.drawing_session
        if (
            session is not None and session.extension_name in names
        ) or self.active_drawing_tool in names:
            self.clear_pending_preview()
            self.drawing_session = None
            self.clear_preview_render()
            self.set_active_drawing_tool(None)
        if self._runtime.release_turned_off_drag():
            chart.interactions.cancel_drag()
        self._turned_off_extensions.update(names)
        self.schedule_cleanup()

    def schedule_cleanup(self) -> None:
        if self._cleanup_scheduled:
            return
        self._cleanup_scheduled = True
        QTimer.singleShot(0, self.finish_cleanup)

    def finish_cleanup(self) -> None:
        self._cleanup_scheduled = False
        names = self._turned_off_extensions
        self._turned_off_extensions = set()
        if self._is_stopping():
            return
        if names and self._get_current_series() is not None and self._state.symbol is not None:
            self._reload_extensions(draw_bars=False, preserve_view=True)
            self._flush_held_history_merge()
        self.show_notices()

    def _release_unused_panels(self, names: frozenset[str]) -> None:
        in_use = {
            self._runtime.rendered_target(state.name)
            for state in self._state.extensions
            if not is_disabled(state.name)
        }
        for name in names:
            target = self._runtime.rendered_target(name)
            if target is not None and target != RENDER_CHART and target not in in_use:
                self._attached_chart.release_extension_panel(target)

    def show_notices(self) -> None:
        notices = take_notices()
        if not notices:
            return
        # Non-blocking: the chart stays usable while the notice is open.
        dialog = ApplicationMessageDialog(
            _EXTENSION_NOTICE_TITLE,
            "\n".join(notices),
            MessageKind.WARNING,
            self._parent_widget,
        )
        dialog.setModal(False)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def untrack(_arg: object = None) -> None:
            self._notice_dialogs = [
                open_dialog
                for open_dialog in self._notice_dialogs
                if open_dialog is not dialog
            ]

        self._notice_dialogs.append(dialog)
        dialog.finished.connect(untrack)
        dialog.destroyed.connect(untrack)
        dialog.show()
