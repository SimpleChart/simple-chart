from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

import app.controller as controller_module
from app.chart_load_state import ChartLoadRequest
from app.chart_pane import ChartPane
from app.chart_task_pool import ChartTaskPool
from app.controller import MainWindow
from data.adjustment import BasisChangeChoice
from data.models import Timeframe
from data.provider.registry import ProviderRegistry


def _make_window(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> MainWindow:
    monkeypatch.setattr(ChartPane, "_load", lambda _self, *_args, **_kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda _self: None)
    monkeypatch.setattr(MainWindow, "_select_earnings_symbol", lambda _self, _sym: None)
    window = MainWindow(str(tmp_path / "basis.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


class _FakeThread:
    def deleteLater(self) -> None:
        pass


def _inject_task(
    pool: ChartTaskPool,
    task_id: int,
    owner: object,
    request: ChartLoadRequest,
) -> None:
    pool.tasks[task_id] = SimpleNamespace(  # type: ignore[assignment]
        request=request,
        thread=_FakeThread(),
        worker=object(),
        cancellation_event=threading.Event(),
        owner=owner,
        older=False,
    )


def test_task_pool_has_task_for_symbol_supports_excluding_owner(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pool = ChartTaskPool()
    conn = window._selected_route.connection
    owner_a = object()
    owner_b = object()
    req_a = ChartLoadRequest(1, "SPY", Timeframe.MIN5, conn)
    _inject_task(pool, 1, owner_a, req_a)

    assert pool.has_task_for_symbol(conn.cache_namespace, "SPY") is True
    assert pool.has_task_for_symbol(conn.cache_namespace, "SPY", excluding=owner_a) is False
    assert pool.has_task_for_symbol(conn.cache_namespace, "SPY", excluding=owner_b) is True

    req_b = ChartLoadRequest(2, "SPY", Timeframe.MIN39, conn)
    _inject_task(pool, 2, owner_b, req_b)
    assert pool.has_task_for_symbol(conn.cache_namespace, "SPY", excluding=owner_a) is True


def test_basis_resolve_immediate_when_only_callers_own_task_is_in_pool(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "SPY"
    route = window._route_for_symbol("SPY")
    req = ChartLoadRequest(1, "SPY", Timeframe.MIN5, route.connection)
    _inject_task(window._task_pool, 1, pane, req)

    resolved: list[str] = []

    def fake_resolve(_r: Any, sym: str, _p: Any, **_kw: Any) -> bool:
        resolved.append(sym)
        return False

    monkeypatch.setattr(window._basis_resolver, "resolve", fake_resolve)
    try:
        window._resolve_basis(pane, route, "SPY")
        assert resolved == ["SPY"]
        assert window._pending_basis_resolves == {}
    finally:
        window._task_pool.tasks.clear()


def test_basis_defers_while_other_owner_task_runs_then_reloads_active_panes_once(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    route = window._route_for_symbol("SPY")
    reloads: list[str] = []
    flagged: list[str] = []

    class _PaneStub:
        def __init__(self, name: str, active: bool) -> None:
            self.name = name
            self.active = active
            self.stopping = False
            self.symbol = "SPY"
            self.wanted_symbol = "SPY"
            self.live_refresh_due = False

        def has_pending_load_for(self, _ns: str, _sym: str) -> bool:
            return False

        def dispatch_pending_if_ready(self) -> None:
            pass

        def schedule_older_history_check(self) -> None:
            pass

        def reload_after_basis_change(self) -> None:
            reloads.append(self.name)

        def flag_full_reload(self) -> None:
            flagged.append(self.name)

        def stop(self) -> None:
            self.stopping = True

    pane_5m = _PaneStub("5m", active=True)
    pane_39m = _PaneStub("39m", active=True)
    pane_hidden = _PaneStub("hidden", active=False)
    monkeypatch.setattr(window, "_panes", lambda: [pane_5m, pane_39m, pane_hidden])

    req_39m = ChartLoadRequest(2, "SPY", Timeframe.MIN39, route.connection)
    _inject_task(window._task_pool, 2, pane_39m, req_39m)

    resolve_calls: list[str] = []

    def fake_resolve(_r: Any, sym: str, _p: Any, **_kw: Any) -> bool:
        resolve_calls.append(sym)
        return True

    monkeypatch.setattr(window._basis_resolver, "resolve", fake_resolve)

    try:
        # 5m finishes while 39m is still in pool -> deferred!
        window._resolve_basis(pane_5m, route, "SPY")  # type: ignore[arg-type]
        assert resolve_calls == []
        assert (route.cache_namespace, "SPY") in window._pending_basis_resolves
        assert reloads == []

        # 39m finishes its thread -> task-finished hook drains basis resolve -> ONE reload per active pane, inactive flagged.
        window._task_pool._on_thread_finished(2)
        assert resolve_calls == ["SPY"]
        assert window._pending_basis_resolves == {}
        assert reloads == ["5m", "39m"]
        assert flagged == ["hidden"]
    finally:
        window._task_pool.tasks.clear()


def test_basis_serializes_queued_rerun_during_modal_and_reloads_once(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "SPY"
    route = window._route_for_symbol("SPY")

    resolve_runs = 0
    reloads: list[int] = []
    monkeypatch.setattr(pane, "reload_after_basis_change", lambda: reloads.append(1))

    def fake_resolve(_r: Any, sym: str, _p: Any, **_kw: Any) -> bool:
        nonlocal resolve_runs
        resolve_runs += 1
        if resolve_runs == 1:
            # Re-entrant call during the modal's nested event loop queues a re-run instead of re-entering.
            window._resolve_basis(pane, route, sym)
            assert resolve_runs == 1
            return True
        return False

    monkeypatch.setattr(window._basis_resolver, "resolve", fake_resolve)
    window._resolve_basis(pane, route, "SPY")

    assert resolve_runs == 2
    assert reloads == [1]


def test_basis_close_during_modal_aborts_queued_reruns_and_skips_reload(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "SPY"
    route = window._route_for_symbol("SPY")

    resolve_runs = 0
    reloads: list[int] = []
    monkeypatch.setattr(pane, "reload_after_basis_change", lambda: reloads.append(1))

    def fake_resolve(_r: Any, sym: str, _p: Any, **_kw: Any) -> bool:
        nonlocal resolve_runs
        resolve_runs += 1
        window._resolve_basis(pane, route, sym)
        window._closing = True
        return True

    monkeypatch.setattr(window._basis_resolver, "resolve", fake_resolve)
    window._resolve_basis(pane, route, "SPY")
    window._closing = False

    assert resolve_runs == 1
    assert reloads == []
    assert window._queued_basis_resolves == {}
    assert window._active_basis_resolves == set()


def test_basis_drain_drops_symbol_no_longer_shown_and_waits_for_pending_load(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "SPY"
    route = window._route_for_symbol("SPY")
    key = (route.cache_namespace, "SPY")
    window._pending_basis_resolves[key] = route

    resolve_calls: list[str] = []

    def fake_resolve(_r: Any, sym: str, _p: Any, **_kw: Any) -> bool:
        resolve_calls.append(sym)
        return False

    monkeypatch.setattr(window._basis_resolver, "resolve", fake_resolve)

    # Active pane has a pending load for SPY -> drain waits.
    pending_req = ChartLoadRequest(1, "SPY", Timeframe.DAILY, route.connection)
    pane._load_state.requested(pending_req)
    window._drain_pending_basis_resolves()
    assert resolve_calls == []
    assert key in window._pending_basis_resolves

    # Symbol switches away to QQQ -> stale SPY entry is dropped without resolving.
    pane._state.symbol = "QQQ"
    pane._load_state.dispatched()
    window._drain_pending_basis_resolves()
    assert resolve_calls == []
    assert key not in window._pending_basis_resolves


@pytest.mark.parametrize("choice", [BasisChangeChoice.RESCALE, BasisChangeChoice.DISCARD])
def test_basis_single_dialog_resolves_both_timeframes_via_real_basis_resolver(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    choice: BasisChangeChoice,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "SPY"
    route = window._route_for_symbol("SPY")
    ns = route.cache_namespace
    boundary_ms = 1_700_000_000_000
    older_ms = boundary_ms - 86_400_000

    from data.adjustment import BasisChange
    from data.models import Bar

    for tf in (Timeframe.MIN5, Timeframe.DAILY):
        window._cache.put_bars(
            ns,
            "SPY",
            tf,
            [
                Bar(datetime.fromtimestamp(older_ms / 1000, tz=UTC), 100.0, 102.0, 98.0, 101.0, 1000),
                Bar(datetime.fromtimestamp(boundary_ms / 1000, tz=UTC), 100.0, 102.0, 98.0, 101.0, 1000),
            ],
        )
        window._cache.replace_bar_fetch_coverage(ns, "SPY", tf, older_ms, boundary_ms)
        window._cache.begin_basis_change(
            ns,
            "SPY",
            tf,
            (),
            BasisChange(ratio=0.5, volume_factor=2.0, new_basis_from_ms=None),
            boundary_ms=boundary_ms,
            shown_from_ms=older_ms,
        )
        window._cache.put_bars(
            ns,
            "SPY",
            tf,
            [Bar(datetime.fromtimestamp(boundary_ms / 1000, tz=UTC), 50.0, 51.0, 49.0, 50.5, 2000)],
        )
        window._cache.replace_bar_fetch_coverage(ns, "SPY", tf, boundary_ms, boundary_ms)

    asked: list[str] = []
    reloads: list[int] = []
    monkeypatch.setattr(pane, "reload_after_basis_change", lambda: reloads.append(1))

    def fake_ask(_p: Any, msg: str) -> tuple[BasisChangeChoice, bool]:
        asked.append(msg)
        return (choice, False)

    monkeypatch.setattr(controller_module, "ask_basis_change_choice", fake_ask)

    window._resolve_basis(pane, route, "SPY")

    assert len(asked) == 1
    assert window._cache.get_basis_changes(ns, "SPY") == []
    assert reloads == ([1] if choice == BasisChangeChoice.RESCALE else [])
