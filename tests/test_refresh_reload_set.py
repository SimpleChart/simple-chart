from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from app.chart_load_state import ChartLoadRequest
from app.chart_pane import ChartPane
from app.chart_workers import RefreshReload, SymbolRefresh
from app.controller import MainWindow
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
    window = MainWindow(str(tmp_path / "refresh.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


def test_refresh_reload_single_request_constructor_compatibility(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    conn = window._selected_route.connection
    req = ChartLoadRequest(generation=42, symbol="SPY", timeframe=Timeframe.DAILY, connection=conn)
    now = datetime(2026, 10, 23, 15, 0, tzinfo=UTC)

    reload = RefreshReload(req, now)
    assert reload.cache_namespace == req.cache_namespace
    assert reload.symbol == "SPY"
    assert reload.pending_generations == {42}
    assert reload.rewound_at == now
    assert reload.any_succeeded is False
    assert reload.any_failed is False


def test_refresh_reload_left_succeeds_and_right_dropped_by_timeframe_click_ends_done(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    conn = window._selected_route.connection
    now = datetime(2026, 10, 23, 15, 0, tzinfo=UTC)
    left_req = ChartLoadRequest(generation=10, symbol="SPY", timeframe=Timeframe.DAILY, connection=conn)
    right_req = ChartLoadRequest(generation=11, symbol="SPY", timeframe=Timeframe.MIN30, connection=conn)

    window._refresh_reload = RefreshReload(
        conn.cache_namespace, "SPY", {10, 11}, now,
    )
    window._end_refresh_reload(left_req, False)
    assert window._refresh_reload is not None
    assert window.symbol_refresh_status(conn.cache_namespace, "SPY") is None

    # Right's reload is dropped (e.g. timeframe click on right pane).
    window._drop_refresh_reload(right_req.generation)
    assert window._refresh_reload is None
    status = window.symbol_refresh_status(conn.cache_namespace, "SPY")
    assert status is not None
    assert status.state == "done"
    assert "SPY refreshed at" in status.text
    assert "Other timeframes update when you view them." in status.text


def test_refresh_reload_left_fails_and_right_succeeds_ends_failed(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    conn = window._selected_route.connection
    now = datetime(2026, 10, 23, 15, 0, tzinfo=UTC)
    left_req = ChartLoadRequest(generation=20, symbol="SPY", timeframe=Timeframe.DAILY, connection=conn)
    right_req = ChartLoadRequest(generation=21, symbol="SPY", timeframe=Timeframe.MIN30, connection=conn)

    window._refresh_reload = RefreshReload(
        conn.cache_namespace, "SPY", {20, 21}, now,
    )
    window._end_refresh_reload(left_req, True)
    assert window._refresh_reload is not None
    assert window._refresh_reload.pending_generations == {21}
    assert window._refresh_reload.any_failed is True

    window._end_refresh_reload(right_req, False)
    assert window._refresh_reload is None
    status = window.symbol_refresh_status(conn.cache_namespace, "SPY")
    assert status is not None
    assert status.state == "failed"
    assert "download failed" in status.text


def test_refresh_reload_all_dropped_ends_off_screen(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    conn = window._selected_route.connection
    now = datetime(2026, 10, 23, 15, 0, tzinfo=UTC)
    window._refresh_reload = RefreshReload(
        conn.cache_namespace, "SPY", {30, 31}, now,
    )

    window._drop_refresh_reload(30)
    assert window._refresh_reload is not None
    window._drop_refresh_reload(31)
    assert window._refresh_reload is None
    status = window.symbol_refresh_status(conn.cache_namespace, "SPY")
    assert status is not None
    assert status.state == "done"
    assert "It downloads when you open it." in status.text


def test_pane_load_captures_previous_generation_and_drops_only_its_own_refresh_reload(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production_load = ChartPane._load
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    monkeypatch.setattr(window._single_pane._chart_load_timer, "start", lambda *_a: None)

    conn = window._selected_route.connection
    now = datetime(2026, 10, 23, 15, 0, tzinfo=UTC)
    window._single_pane._state.symbol = "SPY"
    window._single_pane._load()
    first = window._single_pane._load_state.current_request
    assert first is not None
    other_gen = first.generation + 999
    window._refresh_reload = RefreshReload(
        conn.cache_namespace, "SPY", {first.generation, other_gen}, now,
    )

    # A timeframe click on this pane drops only its own previous generation, leaving other_gen intact.
    window._single_pane.set_timeframe(Timeframe.MIN30)
    assert window._refresh_reload is not None
    assert window._refresh_reload.pending_generations == {other_gen}


def test_rewind_flags_inactive_pane_with_wanted_symbol_and_later_switch_clears_it(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    pane = window._single_pane
    pane._state.symbol = "AAPL"
    pane._state.timeframe = Timeframe.MIN30
    pane._active = False
    pane.set_symbol("SPY")
    assert pane.symbol == "AAPL"
    assert pane.wanted_symbol == "SPY"

    route = window._route_for_symbol("SPY")
    window._symbol_refreshes[(route.cache_namespace, "SPY")] = SymbolRefresh(
        route.cache_namespace, "SPY", route.aggregator,
    )
    window._rewind_drained_symbols()

    assert pane._pending_full_reload is True
    assert pane._pending_refresh_history_start is not None
    flagged_symbol, flagged_start = pane._pending_refresh_history_start
    assert flagged_symbol == "SPY"
    assert isinstance(flagged_start, datetime)
    # Inactive-only match reports off-screen status.
    status = window.symbol_refresh_status(route.cache_namespace, "SPY")
    assert status is not None
    assert "It downloads when you open it." in status.text

    # A later symbol switch while inactive clears the flagged refresh history start.
    pane.set_symbol("MSFT")
    assert pane.wanted_symbol == "MSFT"
    assert pane._pending_refresh_history_start is None
