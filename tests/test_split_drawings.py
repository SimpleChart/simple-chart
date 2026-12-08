from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

import app.controller as controller_module
import app.provider_session as provider_session_module
import indicators.avwap  # noqa: F401
import indicators.five_day_marker  # noqa: F401
import tools.erase  # noqa: F401
import tools.horizontal_line  # noqa: F401
import tools.vertical_line  # noqa: F401
from app.chart_load_state import ChartLoadPhase, ChartLoadRequest
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.extension_store import AppChartExtensionStoreContext, ChartExtensionStore
from app.state import ChartExtensionState, State
from chart.window import ChartWidget
from data.cache import Cache
from data.models import (
    Bar,
    ChartExtensionStoreRecord,
    Level1Quote,
    MarketSnapshot,
    OHLCVSeries,
    Timeframe,
)
from data.provider import ProviderAvailability
from data.provider.base import DataProvider
from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore
from data.provider.registry import ProviderRegistry
from indicators.avwap.anchor_store import AvwapAnchorStore
from provider_support import startup_registry
from providers.yahoo import PROVIDER as YAHOO
from simplechart.api import ChartExtensionMutation, ChoiceParam, LINE_STYLE_OPTIONS
from tools.horizontal_line.models import HorizontalLineRecord
from tools.vertical_line.models import VerticalLineRecord
from tools.vertical_line.session_store import VerticalLineStore

_ET = ZoneInfo("America/New_York")


class _SplitDrawingProvider(DataProvider):
    def trading_hours(self, symbol: str) -> Any:
        return YAHOO.trading_hours(symbol)

    def fetch_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
    ) -> list[Bar]:
        out: list[Bar] = []
        if timeframe == Timeframe.DAILY:
            day = (end - timedelta(days=1)).astimezone(UTC).date()
            days: list[date] = []
            while len(days) < 80:
                if day.weekday() < 5:
                    ts = datetime.combine(day, time(0, 0), tzinfo=UTC)
                    if start <= ts < end:
                        days.append(day)
                    elif ts < start:
                        break
                day -= timedelta(days=1)
            for i, d in enumerate(reversed(days)):
                price = 100.0 + (i % 20) * 0.5
                out.append(
                    Bar(
                        datetime.combine(d, time(0, 0), tzinfo=UTC),
                        price,
                        price + 1.5,
                        price - 1.0,
                        price + 0.4,
                        2_000,
                    )
                )
            return out
        minutes = timeframe.minutes or 5
        day = end.astimezone(_ET).date()
        sessions: list[date] = []
        while len(sessions) < 8:
            if day.weekday() < 5:
                sessions.append(day)
            day -= timedelta(days=1)
        idx = 0
        for d in reversed(sessions):
            cursor = datetime.combine(d, time(9, 30), tzinfo=_ET)
            close = datetime.combine(d, time(16, 0), tzinfo=_ET)
            while cursor < close:
                ts = cursor.astimezone(UTC)
                if start <= ts < end:
                    price = 100.0 + (idx % 20) * 0.5
                    out.append(Bar(ts, price, price + 1.5, price - 1.0, price + 0.4, 2_000))
                    idx += 1
                cursor += timedelta(minutes=minutes)
        return out

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def earliest_history_start(self, timeframe: Timeframe, end: datetime) -> datetime | None:
        return end - timedelta(days=55) if timeframe.is_intraday else None

    def native_timeframes(self) -> list[Timeframe]:
        return [
            Timeframe.MIN5,
            Timeframe.MIN15,
            Timeframe.MIN30,
            Timeframe.DAILY,
            Timeframe.WEEKLY,
        ]


def _make_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    source = _SplitDrawingProvider()
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(
            UnavailableCredentialStore("test"), False, "test",
        ),
    )
    monkeypatch.setattr(
        provider_session_module,
        "provider_availability_by_name",
        lambda connections, _access, _registry: {
            conn.provider_name: ProviderAvailability(True, None) for conn in connections
        },
    )
    monkeypatch.setattr(
        ProviderRegistry,
        "create_provider",
        staticmethod(lambda _conn, _store: source),
    )
    monkeypatch.setattr(controller_module, "INITIAL_EXTENSIONS", [])
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", lambda _self, _sym: None)
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, msg: (_ for _ in ()).throw(
            AssertionError(f"Unexpected warning dialog: {title}: {msg}")
        ),
    )
    monkeypatch.setattr(ChartWidget, "older_history_bars_wanted", lambda _chart: 0)
    window = MainWindow(str(tmp_path / "split_drawings.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    _wait_settled(qtbot, window)
    return window


def _wait_settled(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(
        lambda: (
            not window._data_workers_busy()
            and all(
                pane._load_state.phase is ChartLoadPhase.SETTLED
                and pane._load_state.pending_request is None
                and not pane._chart_load_timer.isActive()
                for pane in window._active_panes()
            )
        ),
        timeout=10_000,
    )


def _open_split(qtbot: QtBot, window: MainWindow) -> tuple[ChartPane, ChartPane]:
    window.set_split_view(True)
    _wait_settled(qtbot, window)
    assert window._left_pane is not None and window._right_pane is not None
    return window._left_pane, window._right_pane


def _drawn_keys(pane: ChartPane) -> set[str]:
    return {key for key, _kind in pane._chart.plot_manager.drawn_renders()}


def _draw_horizontal_line(
    pane: ChartPane,
    price: float,
    *,
    persist_tf: bool = False,
    persist_session: bool = False,
) -> str:
    before = {
        key for key in _drawn_keys(pane) if key.startswith("horizontal_line_")
    }
    pane._extensions.on_drawing_tool_selected("horizontal_line")
    pane._extensions.on_bar_clicked(5.0, price, 0.1, 0.1)
    after = {
        key for key in _drawn_keys(pane) if key.startswith("horizontal_line_")
    }
    created = after - before
    assert len(created) == 1
    key = next(iter(created))
    if persist_tf or persist_session:
        req = pane._extension_runtime.config_request(key)
        assert req is not None
        edited = dict(req.params)
        edited["persist_across_timeframes"] = persist_tf
        edited["persist_across_sessions"] = persist_session
        pane._extension_runtime.apply_config(key, edited)
        pane._reload_extensions(draw_bars=False)
        after_cfg = {
            k for k in _drawn_keys(pane) if k.startswith("horizontal_line_")
        }
        updated = after_cfg - before
        assert len(updated) == 1
        key = next(iter(updated))
    return key


def _add_avwap_anchor(pane: ChartPane, bar_index: int) -> str:
    series = pane._current_series
    assert series is not None
    before = {key for key in _drawn_keys(pane) if key.startswith("avwap_anchor_")}
    event = pane._extension_runtime.chart_event(series, float(bar_index), button="right")
    actions = pane._extension_runtime.context_actions(series, event)
    avwap_action = next(a for a in actions if a.extension_name == "avwap")
    pane._extension_runtime.apply_action(series, avwap_action, event)
    pane._reload_extensions(draw_bars=False)
    after = {key for key in _drawn_keys(pane) if key.startswith("avwap_anchor_")}
    created = after - before
    assert len(created) == 1
    return next(iter(created))


def _sample_series() -> OHLCVSeries:
    start = datetime(2026, 1, 2, tzinfo=UTC)
    return OHLCVSeries(
        symbol="SPY",
        timeframe=Timeframe.DAILY,
        bars=[
            Bar(start + timedelta(days=i), 100.0 + i, 105.0 + i, 95.0 + i, 100.0 + i, 1_000)
            for i in range(6)
        ],
    )


# ---------------------------------------------------------------------------
# Focused unit tests
# ---------------------------------------------------------------------------


def test_volatile_drawing_store_shared_across_contexts_and_private_by_default(
    tmp_path: Path,
) -> None:
    from simplechart.extensions._drawing_store import VolatileDrawingStore

    db = str(tmp_path / "volatile.db")
    series = _sample_series()
    ts1 = int(series.bars[1].timestamp.timestamp() * 1000)
    ts2 = int(series.bars[2].timestamp.timestamp() * 1000)

    with Cache(db, registry=startup_registry()) as cache:
        # volatile_store=None gives each context a private store (no bleed).
        s_a = State(symbol="SPY", timeframe=Timeframe.DAILY)
        s_b = State(symbol="SPY", timeframe=Timeframe.DAILY)
        store_a = VerticalLineStore(AppChartExtensionStoreContext(s_a, cache))
        store_b = VerticalLineStore(AppChartExtensionStoreContext(s_b, cache))
        store_a.load_for_symbol("SPY")
        store_b.load_for_symbol("SPY")
        store_a.apply(
            ChartExtensionMutation(
                "vertical_line",
                "add",
                {"record": VerticalLineRecord("SPY", ts1, Timeframe.DAILY.value)},
            )
        )
        store_b.load_for_symbol("SPY")
        assert len(store_a.params_for("vertical_line", {})["lines"]) == 1
        assert store_b.params_for("vertical_line", {})["lines"] == []

        # Shared VolatileDrawingStore: same id for same line, distinct ids for new lines.
        shared = VolatileDrawingStore()
        s1 = State(symbol="SPY", timeframe=Timeframe.DAILY)
        s2 = State(symbol="SPY", timeframe=Timeframe.MIN30)
        ctx1 = AppChartExtensionStoreContext(s1, cache, volatile_store=shared)
        ctx2 = AppChartExtensionStoreContext(s2, cache, volatile_store=shared)
        vs1 = VerticalLineStore(ctx1)
        vs2 = VerticalLineStore(ctx2)
        vs1.load_for_symbol("SPY")
        vs2.load_for_symbol("SPY")

        vs1.apply(
            ChartExtensionMutation(
                "vertical_line",
                "add",
                {
                    "record": VerticalLineRecord(
                        "SPY", ts1, Timeframe.DAILY.value, persist_across_timeframes=True,
                    )
                },
            )
        )
        vs2.load_for_symbol("SPY")
        vs2.apply(
            ChartExtensionMutation(
                "vertical_line",
                "add",
                {
                    "record": VerticalLineRecord(
                        "SPY", ts2, Timeframe.MIN30.value, persist_across_timeframes=True,
                    )
                },
            )
        )
        vs1.load_for_symbol("SPY")

        lines1 = vs1.params_for("vertical_line", {})["lines"]
        lines2 = vs2.params_for("vertical_line", {})["lines"]
        assert [r.line_id for r in lines1] == [-1, -2]
        assert [r.line_id for r in lines2] == [-1, -2]


def test_drawing_store_falls_back_for_custom_plugin_context() -> None:
    class _MinimalContext:
        def __init__(self) -> None:
            self.states: dict[str, dict[str, Any]] = {}

        def current_symbol(self) -> str | None:
            return "SPY"

        def current_timeframe(self) -> str | None:
            return Timeframe.DAILY.value

        def get_extension_records(
            self, store_key: str, symbol: str,
        ) -> list[ChartExtensionStoreRecord]:
            return []

        def put_extension_record(
            self, store_key: str, symbol: str, sort_key: int, payload: dict[str, Any],
        ) -> ChartExtensionStoreRecord:
            raise AssertionError("not used for volatile record")

        def update_extension_record(
            self, record_id: int, sort_key: int, payload: dict[str, Any],
        ) -> None:
            raise AssertionError("not used for volatile record")

        def delete_extension_record(self, record_id: int) -> None:
            raise AssertionError("not used for volatile record")

        def ensure_extension_state(self, name: str, params: dict[str, Any]) -> None:
            self.states.setdefault(name, params)

        def remove_extension_state(self, name: str) -> None:
            self.states.pop(name, None)

        def remove_series_visibility(self, extension_name: str, series_key: str) -> None:
            return None

    ctx = _MinimalContext()
    store = VerticalLineStore(ctx)
    store.load_for_symbol("SPY")
    rec = VerticalLineRecord("SPY", 1_700_000_000_000, Timeframe.DAILY.value)
    store.apply(ChartExtensionMutation("vertical_line", "add", {"record": rec}))
    lines = store.params_for("vertical_line", {})["lines"]
    assert len(lines) == 1
    assert lines[0].line_id == -1
    store.apply(ChartExtensionMutation("vertical_line", "delete", {"record": lines[0]}))
    assert store.params_for("vertical_line", {})["lines"] == []


def test_context_mutation_flag_and_store_notifications(tmp_path: Path) -> None:
    db = str(tmp_path / "mutated.db")
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _sample_series()
    ts = int(series.bars[1].timestamp.timestamp() * 1000)

    with Cache(db, registry=startup_registry()) as cache:
        notified: list[str] = []
        store = ChartExtensionStore(
            state,
            cache,
            on_mutated=notified.append,
        )
        store.load_for_symbol("SPY")
        assert notified == []

        # Volatile add sets mutated -> notifies once.
        store.apply(
            ChartExtensionMutation(
                "horizontal_line",
                "add",
                {"record": HorizontalLineRecord("SPY", 101.0, Timeframe.DAILY.value)},
            )
        )
        assert notified == ["SPY"]

        # Volatile update sets mutated -> notifies.
        lines = store.params_for("horizontal_line", {})["lines"]
        assert len(lines) == 1
        store.apply(
            ChartExtensionMutation(
                "horizontal_line",
                "update",
                {
                    "record": HorizontalLineRecord(
                        "SPY",
                        102.0,
                        Timeframe.DAILY.value,
                        line_id=lines[0].line_id,
                    )
                },
            )
        )
        assert notified == ["SPY", "SPY"]

        # Erase clears the transient line -> notifies.
        store.clear_transient_drawings()
        assert notified == ["SPY", "SPY", "SPY"]

        # No-op erase (nothing transient left) -> does NOT notify!
        store.clear_transient_drawings()
        assert notified == ["SPY", "SPY", "SPY"]

        # AVWAP add -> notifies; AVWAP restore_anchors -> local-only, does NOT notify!
        store.apply(
            ChartExtensionMutation(
                "avwap",
                "add_anchor",
                {"anchor_ts": ts, "label": "2026-01-03", "color": "#00FF88"},
            )
        )
        assert len(notified) == 4
        anchors = list(store.params_for("avwap", {})["anchors"])
        store.apply(
            ChartExtensionMutation(
                "avwap",
                "restore_anchors",
                {"anchors": anchors},
            )
        )
        assert len(notified) == 4

        # Direct context ensure/remove state checks: only real changes set mutated.
        ctx = AppChartExtensionStoreContext(State(symbol="SPY"), cache)
        assert ctx.mutated is False
        ctx.remove_extension_state("missing")
        assert ctx.mutated is False
        ctx.ensure_extension_state("avwap", {"anchors": []})
        assert ctx.mutated is True
        ctx.reset_mutated()
        ctx.ensure_extension_state("avwap", {"anchors": []})
        assert ctx.mutated is False
        ctx.remove_extension_state("avwap")
        assert ctx.mutated is True


def test_avwap_prepare_active_extensions_removes_state_when_anchors_empty(
    tmp_path: Path,
) -> None:
    state = State(symbol="SPY")
    state.extensions = [ChartExtensionState(name="avwap", params={"anchors": []})]
    with Cache(str(tmp_path / "avwap_empty.db"), registry=startup_registry()) as cache:
        store = AvwapAnchorStore(AppChartExtensionStoreContext(state, cache))
        store.load_for_symbol("SPY")
        store.prepare_active_extensions()
    assert state.get_extension("avwap") is None


# ---------------------------------------------------------------------------
# Split-view MainWindow tests (Section 9 Drawings + Independence D1)
# ---------------------------------------------------------------------------


def test_split_durable_and_volatile_lines_sync_with_same_and_distinct_ids(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)

    # 1. Volatile cross-timeframe line drawn on left renders on right with SAME negative id.
    vol1_key = _draw_horizontal_line(left, 102.0, persist_tf=True, persist_session=False)
    assert vol1_key == "horizontal_line_-1"
    assert vol1_key in _drawn_keys(left)
    assert vol1_key in _drawn_keys(right)
    right_lines = right._extension_store.params_for("horizontal_line", {})["lines"]
    assert [line.line_id for line in right_lines] == [-1]

    # 2. Second volatile cross-timeframe line drawn on right gets DISTINCT negative id
    #    and syncs back to left with no id collision.
    vol2_key = _draw_horizontal_line(right, 104.0, persist_tf=True, persist_session=False)
    assert vol2_key == "horizontal_line_-2"
    assert {vol1_key, vol2_key} <= _drawn_keys(left)
    assert {vol1_key, vol2_key} <= _drawn_keys(right)
    left_lines = left._extension_store.params_for("horizontal_line", {})["lines"]
    assert [line.line_id for line in left_lines] == [-1, -2]

    # 3. Durable cross-timeframe line drawn on left renders on right with same positive id,
    #    distinct from the volatile ids.
    dur_key = _draw_horizontal_line(left, 106.0, persist_tf=True, persist_session=True)
    dur_id = int(dur_key.removeprefix("horizontal_line_"))
    assert dur_id > 0
    assert {vol1_key, vol2_key, dur_key} <= _drawn_keys(left)
    assert {vol1_key, vol2_key, dur_key} <= _drawn_keys(right)
    right_ids = {
        line.line_id
        for line in right._extension_store.params_for("horizontal_line", {})["lines"]
    }
    assert right_ids == {-1, -2, dur_id}


def test_split_line_tagged_to_daily_does_not_show_on_30m(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)
    assert left.timeframe == Timeframe.DAILY
    assert right.timeframe == Timeframe.MIN30

    # Default line on Daily is tagged to Daily (persist_across_timeframes=False).
    vol_daily_key = _draw_horizontal_line(left, 101.5, persist_tf=False, persist_session=False)
    dur_daily_key = _draw_horizontal_line(left, 103.5, persist_tf=False, persist_session=True)

    assert {vol_daily_key, dur_daily_key} <= _drawn_keys(left)
    assert right._state.get_extension("horizontal_line") is None
    assert not any(k.startswith("horizontal_line_") for k in _drawn_keys(right))

    # Switching right to Daily reveals both lines; switching back to 30m hides them.
    assert window._right_timeframe_bar is not None
    window._right_timeframe_bar._tf_buttons[Timeframe.DAILY].click()
    _wait_settled(qtbot, window)
    assert {vol_daily_key, dur_daily_key} <= _drawn_keys(right)

    window._right_timeframe_bar._tf_buttons[Timeframe.MIN30].click()
    _wait_settled(qtbot, window)
    assert right._state.get_extension("horizontal_line") is None
    assert not any(k.startswith("horizontal_line_") for k in _drawn_keys(right))


def test_split_erase_on_right_removes_transient_drawing_from_left(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)

    vol_key = _draw_horizontal_line(left, 102.0, persist_tf=True, persist_session=False)
    dur_key = _draw_horizontal_line(left, 105.0, persist_tf=True, persist_session=True)
    assert {vol_key, dur_key} <= _drawn_keys(left)
    assert {vol_key, dur_key} <= _drawn_keys(right)

    # Erase on right removes the transient line from BOTH right and left; durable stays.
    right._extensions.on_drawing_tool_selected("erase")
    right._extensions.on_bar_clicked(5.0, 102.0, 0.1, 0.1)

    assert vol_key not in _drawn_keys(right)
    assert vol_key not in _drawn_keys(left)
    assert dur_key in _drawn_keys(right)
    assert dur_key in _drawn_keys(left)

    # Second erase (no transient drawings left) must trigger no sync to left.
    reloads: list[str] = []
    real_reload = left.reload_drawings

    def spy_reload(sym: str) -> None:
        reloads.append(sym)
        real_reload(sym)

    monkeypatch.setattr(left, "reload_drawings", spy_reload)
    right._extensions.on_drawing_tool_selected("erase")
    right._extensions.on_bar_clicked(5.0, 102.0, 0.1, 0.1)
    assert reloads == []


def test_split_deleting_last_avwap_anchor_removes_avwap_from_right(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)

    # Pick a bar timestamp inside right's 30m history so both panes render the AVWAP.
    assert left._current_series is not None
    avwap_key = _add_avwap_anchor(left, len(left._current_series.bars) - 2)
    assert left._state.get_extension("avwap") is not None
    assert right._state.get_extension("avwap") is not None
    assert avwap_key in _drawn_keys(left)
    assert avwap_key in _drawn_keys(right)

    # Deleting the last AVWAP anchor on left removes avwap from right too.
    left._extensions.on_extension_remove(avwap_key)
    assert left._state.get_extension("avwap") is None
    assert right._state.get_extension("avwap") is None
    assert avwap_key not in _drawn_keys(right)
    assert right._chart.legend.extension_text(avwap_key) is None


def test_split_durable_and_avwap_sync_mid_drag_on_right_shows_after_drag(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)

    # Put a draggable horizontal line on right and set a distinct viewport on right.
    drag_key = _draw_horizontal_line(right, 101.0, persist_tf=True, persist_session=False)
    assert drag_key in _drawn_keys(right)
    right_vb = right._chart.plot_manager.price_viewbox()
    right_vb.update_y_zoom(10.0, 35.0)
    before_rect = right_vb.viewRect()

    # Start dragging the line on right -> right is interacting.
    started = right._extensions.on_drag_start(5.0, 101.0, 0.1, 0.1)
    assert started is True
    assert right._extensions.interacting is True

    # While right is mid-drag, left adds a durable line AND an AVWAP anchor.
    assert left._current_series is not None
    dur_key = _draw_horizontal_line(left, 106.5, persist_tf=True, persist_session=True)
    avwap_key = _add_avwap_anchor(left, len(left._current_series.bars) - 2)

    # Deferred on right while dragging!
    assert right._pending_drawings_reload is True
    assert dur_key not in _drawn_keys(right)
    assert avwap_key not in _drawn_keys(right)

    # Finish drag on right -> drains pending drawings reload and preserves viewport.
    right._extensions.on_drag_finish(5.0, 102.0, 0.1, 0.1)
    assert right._extensions.interacting is False
    assert right._pending_drawings_reload is False
    assert dur_key in _drawn_keys(right)
    assert avwap_key in _drawn_keys(right)
    assert right._state.get_extension("avwap") is not None
    after_rect = right_vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())


def test_split_restore_anchors_triggers_no_sync(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)

    assert left._current_series is not None
    anchor_idx = len(left._current_series.bars) - 3
    avwap_key = _add_avwap_anchor(left, anchor_idx)
    assert avwap_key in _drawn_keys(right)

    reloads: list[str] = []
    real_reload = right.reload_drawings

    def spy_reload(sym: str) -> None:
        reloads.append(sym)
        real_reload(sym)

    monkeypatch.setattr(right, "reload_drawings", spy_reload)

    # Start dragging the AVWAP anchor on left, move it, then cancel -> emits restore_anchors.
    bar = left._current_series.bars[anchor_idx]
    assert left._extensions.on_drag_start(float(anchor_idx), bar.close, 0.1, 0.1) is True
    left._extensions.on_drag_move(float(anchor_idx - 2), bar.close, 0.1, 0.1)
    left._extensions.on_drag_cancel()

    assert reloads == []
    assert right._pending_drawings_reload is False


def test_split_d1_legend_eye_visibility_preserved_across_sync(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left, right = _open_split(qtbot, window)
    assert left._current_series is not None

    # Add AVWAP anchor #1 on left -> syncs to right.
    idx1 = len(left._current_series.bars) - 3
    idx2 = len(left._current_series.bars) - 2
    avwap1 = _add_avwap_anchor(left, idx1)
    assert avwap1 in _drawn_keys(left)
    assert avwap1 in _drawn_keys(right)
    assert "five_day_marker" in _drawn_keys(left)
    assert "five_day_marker" in _drawn_keys(right)

    # Hide AVWAP anchor #1 AND 5-Day Marker via legend eye on right.
    right._extensions.on_extension_toggled(avwap1)
    right._extensions.on_extension_toggled("five_day_marker")

    right_avwap = right._state.get_extension("avwap")
    left_avwap = left._state.get_extension("avwap")
    right_marker = right._state.get_extension("five_day_marker")
    left_marker = left._state.get_extension("five_day_marker")
    assert right_avwap is not None and left_avwap is not None
    assert right_marker is not None and left_marker is not None
    assert right_avwap.series_visibility.get(avwap1) is False
    assert right_marker.visible is False
    assert left_marker.visible is True

    # Sync #1 from left: add AVWAP anchor #2 -> right picks up #2 while #1 stays hidden!
    avwap2 = _add_avwap_anchor(left, idx2)
    assert avwap2 in _drawn_keys(right)
    assert right_avwap.series_visibility.get(avwap1) is False
    assert right_avwap.series_visibility.get(avwap2, right_avwap.visible) is True
    assert left_avwap.series_visibility.get(avwap1, left_avwap.visible) is True
    # Check actual rendered visibility on PlotManager for both panes.
    right_avwap1_items = right._chart.plot_manager._drawn[avwap1].values()
    left_avwap1_items = left._chart.plot_manager._drawn[avwap1].values()
    assert all(not handle.item.isVisible() for handle in right_avwap1_items)
    assert all(handle.item.isVisible() for handle in left_avwap1_items)
    assert right._chart.legend._labels[avwap1]._visible is False
    assert left._chart.legend._labels[avwap1]._visible is True
    assert right._chart.legend._labels[avwap2]._visible is True

    # Sync #2 from left: edit 5-Day Marker color (keeping Configure Visible=True).
    # Right keeps its legend-eye hidden state while left stays visible with new color.
    req = left._extension_runtime.config_request("five_day_marker")
    assert req is not None
    edited = dict(req.params)
    edited["color"] = "#ff0000"
    edited["line_style"] = ChoiceParam("dot", LINE_STYLE_OPTIONS)
    edited["visible"] = True
    left._extension_runtime.apply_config("five_day_marker", edited)
    left._reload_extensions(draw_bars=False)

    assert right_marker.visible is False
    assert left_marker.visible is True
    right_marker_items = right._chart.plot_manager._drawn["five_day_marker"].values()
    left_marker_items = left._chart.plot_manager._drawn["five_day_marker"].values()
    assert all(not handle.item.isVisible() for handle in right_marker_items)
    assert all(handle.item.isVisible() for handle in left_marker_items)
    assert right._chart.legend._labels["five_day_marker"]._visible is False
    assert left._chart.legend._labels["five_day_marker"]._visible is True

    # D1a: unchecking 5-Day Marker Configure "Visible" checkbox is a shared saved setting.
    edited_off = dict(edited)
    edited_off["visible"] = False
    left._extension_runtime.apply_config("five_day_marker", edited_off)
    left._reload_extensions(draw_bars=False)
    assert all(
        not handle.item.isVisible()
        for handle in left._chart.plot_manager._drawn["five_day_marker"].values()
    )
    assert all(
        not handle.item.isVisible()
        for handle in right._chart.plot_manager._drawn["five_day_marker"].values()
    )


def test_hidden_single_pane_picks_up_drawing_made_in_split_view_when_toggled_back(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    single = window._single_pane
    assert single.timeframe == Timeframe.DAILY

    # Give single a distinct viewport before hiding it.
    single_vb = single._chart.plot_manager.price_viewbox()
    single_vb.update_y_zoom(15.0, 45.0)
    before_rect = single_vb.viewRect()

    left, _right = _open_split(qtbot, window)
    assert single.active is False
    assert left._current_series is not None

    # Draw a volatile line, a durable line, and an AVWAP anchor while in split view.
    vol_key = _draw_horizontal_line(left, 102.5, persist_tf=True, persist_session=False)
    dur_key = _draw_horizontal_line(left, 105.5, persist_tf=True, persist_session=True)
    avwap_key = _add_avwap_anchor(left, len(left._current_series.bars) - 2)

    # Hidden single pane defers reload until activated.
    assert single._pending_drawings_reload is True
    assert vol_key not in _drawn_keys(single)
    assert dur_key not in _drawn_keys(single)
    assert avwap_key not in _drawn_keys(single)

    # Toggle back to single view -> picks up all three with same ids and keeps viewport!
    window.set_split_view(False)
    QApplication.processEvents()
    assert single.active is True
    assert single._pending_drawings_reload is False
    assert {vol_key, dur_key, avwap_key} <= _drawn_keys(single)
    after_rect = single_vb.viewRect()
    assert after_rect.left() == pytest.approx(before_rect.left())
    assert after_rect.right() == pytest.approx(before_rect.right())


def test_reload_drawings_skipped_when_awaiting_first_draw_or_other_symbol(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    assert pane.symbol == "SPY"

    # Different symbol -> skipped.
    pane.reload_drawings("NVDA")
    assert pane._pending_drawings_reload is False

    # Awaiting first draw (QUEUED/LOADING) -> skipped.
    route = window._route_for_symbol("SPY")
    req = ChartLoadRequest(
        window._task_pool.next_generation(), "SPY", Timeframe.DAILY, route.connection,
    )
    pane._load_state.requested(req)
    assert pane._load_state.awaiting_first_draw is True
    pane.reload_drawings("SPY")
    assert pane._pending_drawings_reload is False
