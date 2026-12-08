from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PyQt6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

import app.controller as controller_module
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.data_source_status import SourceStatus
from data.models import OHLCVSeries, Timeframe
from data.provider.registry import ProviderRegistry


@dataclass
class _StubPane:
    timeframe: Timeframe = Timeframe.DAILY
    active: bool = True
    stopping: bool = False
    symbol: str | None = "SPY"
    wanted_symbol: str | None = "SPY"
    extension_notice: str | None = None
    history_status: str | None = None
    bar_correction_notice: str | None = None
    data_source_name: str = "Yahoo Finance"
    data_source_status: SourceStatus = "connected"
    dedupe_warnings: bool = False
    allow_stock_timeframes: bool = True
    calls: list[str] = field(default_factory=list)

    def persistent_status_text(self) -> str:
        secondary = self.history_status or self.bar_correction_notice
        return " ".join(text for text in (self.extension_notice, secondary) if text)

    def stop(self) -> None:
        self.stopping = True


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
    window = MainWindow(str(tmp_path / "status.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    return window


def test_split_status_prefixes_focused_pane_unless_already_named(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left = _StubPane(timeframe=Timeframe.DAILY, history_status="Loading older history...")
    right = _StubPane(timeframe=Timeframe.MIN30, bar_correction_notice="1 bar correction needs review in Settings > Data Quality.")
    target = [left]
    monkeypatch.setattr(window, "_panes", lambda: [left, right])
    monkeypatch.setattr(window, "_target_pane", lambda: target[0])

    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "Daily: Loading older history..."

    # Message already naming the pane's timeframe is not double-prefixed.
    left.history_status = "SPY daily: showing cached bars. The refresh failed: oops"
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "SPY daily: showing cached bars. The refresh failed: oops"

    # Focused pane empty -> falls back to other active pane with that pane's prefix.
    left.history_status = None
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == (
        "30m: 1 bar correction needs review in Settings > Data Quality."
    )

    # Focusing right shows right's text; clearing right leaves status bar empty.
    target[0] = right
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == (
        "30m: 1 bar correction needs review in Settings > Data Quality."
    )
    right.bar_correction_notice = None
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == ""


def test_split_status_transient_expiry_restores_other_active_pane_notice(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left = _StubPane(timeframe=Timeframe.DAILY)
    right = _StubPane(timeframe=Timeframe.MIN30, extension_notice="AVWAP anchored before history.")
    monkeypatch.setattr(window, "_panes", lambda: [left, right])
    monkeypatch.setattr(window, "_target_pane", lambda: left)

    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "30m: AVWAP anchored before history."

    window._show_transient(left, "Earliest available: 2025-01-02", 25)  # type: ignore[arg-type]
    assert window.statusBar().currentMessage() == "Daily: Earliest available: 2025-01-02"

    qtbot.waitUntil(
        lambda: window.statusBar().currentMessage() == "30m: AVWAP anchored before history.",
        timeout=2000,
    )


def test_split_status_view_toggle_resyncs_and_ignores_inactive_panes(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    single = _StubPane(timeframe=Timeframe.DAILY, active=False, history_status="Loading older history...")
    left = _StubPane(timeframe=Timeframe.DAILY, active=True)
    right = _StubPane(timeframe=Timeframe.MIN5, active=True, history_status="Loading older history...")
    target: list[_StubPane] = [left]
    monkeypatch.setattr(window, "_panes", lambda: [single, left, right])
    monkeypatch.setattr(window, "_target_pane", lambda: target[0])

    # Inactive pane transient is ignored.
    window._show_transient(single, "Should not show", 5000)  # type: ignore[arg-type]
    assert window.statusBar().currentMessage() == ""

    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "5m: Loading older history..."

    # Toggling back to single view drops the prefix.
    single.active = True
    left.active = False
    right.active = False
    target[0] = single
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == "Loading older history..."


def test_status_sync_never_clears_window_level_message(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    window._show_status_message("Keyring unavailable. Using Yahoo Finance for this session.", 0)
    window._sync_status_bar()
    assert window.statusBar().currentMessage() == (
        "Keyring unavailable. Using Yahoo Finance for this session."
    )


@pytest.mark.parametrize(
    ("left_status", "right_status", "expected"),
    [
        ("connected", "connected", "connected"),
        ("history", "connected", "history"),
        ("connected", "pending", "pending"),
        ("history", "pending", "pending"),
        ("pending", "error", "error"),
        ("error", "connected", "error"),
    ],
)
def test_data_source_dot_picks_most_severe_across_active_panes(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    left_status: SourceStatus,
    right_status: SourceStatus,
    expected: SourceStatus,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left = _StubPane(timeframe=Timeframe.DAILY, data_source_name="Alpaca", data_source_status=left_status)
    right = _StubPane(timeframe=Timeframe.MIN30, data_source_name="Alpaca", data_source_status=right_status)
    hidden = _StubPane(timeframe=Timeframe.MIN5, active=False, data_source_name="Yahoo Finance", data_source_status="error")
    monkeypatch.setattr(window, "_panes", lambda: [hidden, left, right])
    monkeypatch.setattr(window, "_target_pane", lambda: left)

    window._sync_data_source_status()
    assert window._data_source_status._status == expected
    assert window._data_source_status._label == "Alpaca"


def test_no_data_warning_leaves_data_source_dot_connected(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, text: shown.append((title, text)),
    )

    empty = OHLCVSeries("BADSYM", Timeframe.DAILY, [])
    window._single_pane._draw_initial_series(
        empty, history_complete=True, source_status="connected",
    )

    assert len(shown) == 1
    assert shown[0][0] == "No Data"
    assert window._single_pane.data_source_status == "connected"
    assert window._data_source_status._status == "connected"


def test_warn_dedupes_load_error_and_no_data_including_nested_exec_and_keeps_timeframe_and_panel_limit(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _make_window(provider_registry, qtbot, tmp_path, monkeypatch)
    left = _StubPane(timeframe=Timeframe.DAILY, dedupe_warnings=True)
    right = _StubPane(timeframe=Timeframe.MIN30, dedupe_warnings=True)
    hidden = _StubPane(timeframe=Timeframe.MIN5, active=False, dedupe_warnings=False)
    shown: list[tuple[str, str]] = []

    def fake_show_warning(_parent: Any, title: str, text: str) -> None:
        shown.append((title, text))
        # Simulate second pane failing with same title during the first dialog's modal exec().
        if len(shown) == 1 and title == "Load Error":
            window._warn(right, "Load Error", "right 30m failed")  # type: ignore[arg-type]

    monkeypatch.setattr(controller_module, "show_warning", fake_show_warning)

    # Inactive pane warning is ignored.
    window._warn(hidden, "Load Error", "hidden failed")  # type: ignore[arg-type]
    assert shown == []

    # Nested duplicate "Load Error" during first dialog's exec() is suppressed.
    window._warn(left, "Load Error", "left daily failed")  # type: ignore[arg-type]
    assert shown == [("Load Error", "left daily failed")]

    # Distinct title ("No Data") still shows once per wave, then dedupes.
    window._warn(left, "No Data", "left no data")  # type: ignore[arg-type]
    window._warn(right, "No Data", "right no data")  # type: ignore[arg-type]
    assert shown == [
        ("Load Error", "left daily failed"),
        ("No Data", "left no data"),
    ]

    # User timeframe click on right sets dedupe_warnings=False -> still warns!
    right.dedupe_warnings = False
    window._warn(right, "Load Error", "timeframe click failed")  # type: ignore[arg-type]
    assert shown[-1] == ("Load Error", "timeframe click failed")

    # "Panel Limit Reached" is never deduped, even with dedupe_warnings=True.
    window._warn(left, "Panel Limit Reached", "limit 1")  # type: ignore[arg-type]
    window._warn(left, "Panel Limit Reached", "limit 2")  # type: ignore[arg-type]
    assert [t for t, _ in shown[-2:]] == ["Panel Limit Reached", "Panel Limit Reached"]

    # Closing suppresses all warnings.
    window._closing = True
    window._warn(right, "Load Error", "during close")  # type: ignore[arg-type]
    assert len(shown) == 5
    window._closing = False

    # New window-initiated fan-out clears _shown_warnings (A13).
    window._on_symbol_changed("AAPL")
    left.dedupe_warnings = True
    window._warn(left, "Load Error", "new wave error")  # type: ignore[arg-type]
    assert shown[-1] == ("Load Error", "new wave error")
    QApplication.processEvents()
