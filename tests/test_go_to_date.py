"""
Go to Date (Ctrl+G): dialog shortcut, session-date centring across Daily,
Weekly, intraday, holidays, weekends, futures rollover, crypto, future dates,
older-history paging, history exhaustion, error handling, and cancellation on
symbol/timeframe switch.
"""

from __future__ import annotations

import threading
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import QApplication, QDateEdit, QDialog, QLabel

import app.controller as controller_module
from app.chart_load_state import ChartLoadPhase, ChartLoadRequest
from app.controller import MainWindow
from app.dialogs import GoToDateDialog
from data import bar_sync, history_policy
from data.aggregator import Aggregator
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.provider.base import DataProvider
from data.session import daily_bar_date
from data.trading_hours import US_EQUITY, TradingHours
from providers.yahoo._trading_hours import _CRYPTO, _FUTURES
from test_basis_change import (  # noqa: F401
    ET,
    _ALPACA,
    _ALPACA_FETCH_START,
    _FETCH_START,
    _NOW,
    _SYMBOL,
    _WEDNESDAY,
    _WEDNESDAY_CLOSE,
    _AdjustedSource,
    _FixedDateTime,
    _at,
    _bar,
    _bars,
    _seed,
    _settled,
    _show,
    _window,
)
from test_live_refresh import _LiveSource
from test_older_history import (
    _FLOOR,
    _FlooredSource,
    _alpaca_window,
    _seed_alpaca,
)


def _view(window: MainWindow) -> tuple[float, float]:
    rect = window._single_pane._chart.plot_manager.price_viewbox().viewRect()
    return float(rect.left()), float(rect.right())


def _view_center_and_width(window: MainWindow) -> tuple[float, float]:
    left, right = _view(window)
    return (left + right) / 2.0, right - left


def _session_centered(window: MainWindow, target: date) -> bool:
    series = window._single_pane._current_series
    if series is None or not series.bars:
        return False
    indices = [
        i for i, bar in enumerate(series.bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    if not indices:
        return False
    expected = (indices[0] + indices[-1]) / 2.0
    return abs(_view_center_and_width(window)[0] - expected) < 0.01


def _daily_centered(window: MainWindow, target: date) -> bool:
    series = window._single_pane._current_series
    if series is None or not series.bars:
        return False
    idx = next(
        (i for i, bar in enumerate(series.bars) if daily_bar_date(bar.timestamp, None) == target),
        None,
    )
    return idx is not None and abs(_view_center_and_width(window)[0] - float(idx)) < 0.01


def _run_go_to_date(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    chosen: date | None,
    *,
    accepted: bool = True,
    via_shortcut: bool = False,
    qtbot: Any = None,
) -> dict[str, Any]:
    recorded: dict[str, Any] = {"opened": 0, "initial_date": None, "calendar_popup": None}

    def fake_exec(dialog: GoToDateDialog) -> int:
        recorded["opened"] += 1
        edit = dialog.findChild(QDateEdit, "goToDateEdit")
        assert edit is not None
        recorded["initial_date"] = edit.date().toPyDate()
        recorded["calendar_popup"] = edit.calendarPopup()
        if chosen is not None:
            edit.setDate(QDate(chosen.year, chosen.month, chosen.day))
        if accepted:
            dialog.accept()
            return int(QDialog.DialogCode.Accepted)
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(GoToDateDialog, "exec", fake_exec)
    if via_shortcut:
        assert qtbot is not None
        qtbot.keyClick(
            window._single_pane._chart._master,
            Qt.Key.Key_G,
            Qt.KeyboardModifier.ControlModifier,
        )
    else:
        window._single_pane._on_go_to_date_requested()
    return recorded


class _HolidaySource(_AdjustedSource):
    """Weekday source that omits specific holiday dates."""

    def __init__(self, holidays: frozenset[date], intraday_limit: timedelta | None = None) -> None:
        super().__init__(intraday_limit)
        self._holidays = holidays

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        bars = super().fetch_bars(symbol, timeframe, start, end)
        return [
            bar
            for bar in bars
            if (
                bar.timestamp.astimezone(ET).date()
                if timeframe.is_intraday
                else daily_bar_date(bar.timestamp, None)
            )
            not in self._holidays
        ]


class _FuturesSource(DataProvider):
    """Synthetic futures source with Sunday 18:00 ET session opens."""

    def __init__(self, sessions: list[date]) -> None:
        self._sessions = sessions
        self.calls: list[tuple[str, Timeframe, datetime, datetime]] = []

    def trading_hours(self, symbol: str) -> TradingHours | None:
        return _FUTURES

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        self.calls.append((symbol, timeframe, start, end))
        if timeframe == Timeframe.DAILY:
            stamps = [datetime.combine(day, time(0), tzinfo=UTC) for day in self._sessions]
        else:
            minutes = timeframe.minutes
            assert minutes is not None
            stamps = []
            for session_day in self._sessions:
                session_start = datetime.combine(
                    session_day - timedelta(days=1), time(18, 0), tzinfo=ET,
                )
                session_end = datetime.combine(session_day, time(17, 0), tzinfo=ET)
                stamp = session_start
                while stamp < session_end:
                    stamps.append(stamp)
                    stamp += timedelta(minutes=minutes)
        return [_bar(stamp) for stamp in stamps if start <= stamp < end]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.DAILY, Timeframe.WEEKLY]


class _CryptoSource(DataProvider):
    """Synthetic 24/7 UTC crypto source."""

    def __init__(self, first_day: date, last_day: date) -> None:
        self._first = first_day
        self._last = last_day

    def trading_hours(self, symbol: str) -> TradingHours | None:
        return _CRYPTO

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        stamps: list[datetime] = []
        day = self._first
        while day <= self._last:
            if timeframe == Timeframe.DAILY:
                stamps.append(datetime.combine(day, time(0), tzinfo=UTC))
            else:
                minutes = timeframe.minutes
                assert minutes is not None
                for offset in range(0, 24 * 60, minutes):
                    stamps.append(datetime.combine(day, time(0), tzinfo=UTC) + timedelta(minutes=offset))
            day += timedelta(days=1)
        return [_bar(stamp) for stamp in stamps if start <= stamp < end]

    def fetch_snapshots(self, symbols: list[str]) -> dict[str, MarketSnapshot]:
        return {}

    def fetch_level1(self, symbol: str) -> Level1Quote | None:
        return None

    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.DAILY, Timeframe.WEEKLY]


def test_hint_bar_includes_ctrl_g(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    shortcuts = window.statusBar().findChild(QLabel, "chartShortcutHints")
    assert shortcuts is not None
    assert (
        "<b>Ctrl+r</b>: Reset Chart View"
        "&nbsp;&nbsp;&nbsp;<b>Ctrl+g</b>: Go to Date"
        "&nbsp;&nbsp;&nbsp;<b>Esc</b>: Cancel Drawing"
    ) == shortcuts.text()


def test_weekday_on_daily_and_weekly_is_centred_with_unchanged_width(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    bars = _show(qtbot, window, Timeframe.DAILY)

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(200.0, 280.0)
    _, width_before = _view_center_and_width(window)
    assert width_before == pytest.approx(80.0)

    target = date(2025, 6, 18)
    expected_index = next(
        i for i, bar in enumerate(bars) if daily_bar_date(bar.timestamp, None) == target
    )
    _run_go_to_date(window, monkeypatch, target)

    center, width_after = _view_center_and_width(window)
    assert center == pytest.approx(float(expected_index))
    assert width_after == pytest.approx(width_before)

    # Weekly: Wednesday centres the weekly bar dated the Monday of that week.
    weekly_bars = _show(qtbot, window, Timeframe.WEEKLY)
    vb.update_y_zoom(100.0, 150.0)
    _, weekly_width_before = _view_center_and_width(window)
    weekly_target = date(2025, 6, 18)  # Wednesday; Monday is 2025-06-16
    expected_week = next(
        i for i, bar in enumerate(weekly_bars)
        if daily_bar_date(bar.timestamp, None) == date(2025, 6, 16)
    )
    _run_go_to_date(window, monkeypatch, weekly_target)

    weekly_center, weekly_width_after = _view_center_and_width(window)
    assert weekly_center == pytest.approx(float(expected_week))
    assert weekly_width_after == pytest.approx(weekly_width_before)


def test_weekday_on_5m_centres_middle_of_session(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    bars = _show(qtbot, window, Timeframe.MIN5)

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vol_vb = window._single_pane._chart._volume_panel.ax.vb
    vb.update_y_zoom(len(bars) - 100.0, float(len(bars)))
    _, width_before = _view_center_and_width(window)

    target = date(2026, 9, 15)
    session_indices = [
        i for i, bar in enumerate(bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(session_indices) == 78
    expected_center = (session_indices[0] + session_indices[-1]) / 2.0

    _run_go_to_date(window, monkeypatch, target)

    left, right = _view(window)
    assert (left + right) / 2.0 == pytest.approx(expected_center)
    assert (right - left) == pytest.approx(width_before)
    vol_rect = vol_vb.viewRect()
    assert float(vol_rect.left()) == pytest.approx(left)
    assert float(vol_rect.right()) == pytest.approx(right)


def test_holiday_and_weekend_go_to_previous_trading_day(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thanksgiving = date(2026, 11, 26)
    wednesday = date(2026, 11, 25)
    friday = date(2026, 11, 20)
    saturday = date(2026, 11, 21)
    sunday = date(2026, 11, 22)

    source = _HolidaySource(frozenset({thanksgiving}))
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", datetime(2026, 12, 3, 12, 0, tzinfo=ET))

    # Daily
    daily_bars = _show(qtbot, window, Timeframe.DAILY)
    wed_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == wednesday
    )
    fri_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == friday
    )
    assert all(daily_bar_date(bar.timestamp, None) != thanksgiving for bar in daily_bars)

    _run_go_to_date(window, monkeypatch, thanksgiving)
    assert _view_center_and_width(window)[0] == pytest.approx(float(wed_idx))

    _run_go_to_date(window, monkeypatch, saturday)
    assert _view_center_and_width(window)[0] == pytest.approx(float(fri_idx))

    _run_go_to_date(window, monkeypatch, sunday)
    assert _view_center_and_width(window)[0] == pytest.approx(float(fri_idx))

    # 5m
    intraday_bars = _show(qtbot, window, Timeframe.MIN5)
    wed_indices = [
        i for i, bar in enumerate(intraday_bars) if bar.timestamp.astimezone(ET).date() == wednesday
    ]
    fri_indices = [
        i for i, bar in enumerate(intraday_bars) if bar.timestamp.astimezone(ET).date() == friday
    ]
    assert wed_indices and fri_indices

    _run_go_to_date(window, monkeypatch, thanksgiving)
    assert _view_center_and_width(window)[0] == pytest.approx(
        (wed_indices[0] + wed_indices[-1]) / 2.0
    )

    _run_go_to_date(window, monkeypatch, saturday)
    assert _view_center_and_width(window)[0] == pytest.approx(
        (fri_indices[0] + fri_indices[-1]) / 2.0
    )

    _run_go_to_date(window, monkeypatch, sunday)
    assert _view_center_and_width(window)[0] == pytest.approx(
        (fri_indices[0] + fri_indices[-1]) / 2.0
    )


def test_date_older_than_loaded_bars_pages_older_history_then_centres(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    initial_bars = _show(qtbot, window, Timeframe.MIN30)
    assert initial_bars[0].timestamp == _ALPACA_FETCH_START

    _, width_before = _view_center_and_width(window)
    calls_before = len(source.calls)
    target = date(2024, 9, 16)

    _run_go_to_date(window, monkeypatch, target)
    qtbot.waitUntil(lambda: _session_centered(window, target), timeout=20_000)
    bars = _settled(qtbot, window)

    older_calls = [
        (start, end)
        for tf, start, end in source.calls[calls_before:]
        if tf == Timeframe.MIN30 and end <= _ALPACA_FETCH_START
    ]
    assert older_calls
    session_indices = [
        i for i, bar in enumerate(bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert session_indices
    center, width_after = _view_center_and_width(window)
    assert center == pytest.approx((session_indices[0] + session_indices[-1]) / 2.0)
    assert width_after == pytest.approx(width_before)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_daily_older_date_covered_by_final_exhausted_fetch_centres_without_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    floor = _at(date(2015, 1, 2), 0, 0)
    source = _FlooredSource(floor)
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    initial_bars = _show(qtbot, window, Timeframe.DAILY)
    assert daily_bar_date(initial_bars[0].timestamp, None) == date(2016, 1, 1)

    _, width_before = _view_center_and_width(window)
    calls_before = len(source.calls)
    target = date(2015, 6, 15)

    _run_go_to_date(window, monkeypatch, target)
    qtbot.waitUntil(lambda: _daily_centered(window, target), timeout=20_000)
    bars = _settled(qtbot, window)

    assert any(
        tf == Timeframe.DAILY and start.year < 2016 for tf, start, _ in source.calls[calls_before:]
    )
    expected_idx = next(
        i for i, bar in enumerate(bars) if daily_bar_date(bar.timestamp, None) == target
    )
    center, width_after = _view_center_and_width(window)
    assert center == pytest.approx(float(expected_idx))
    assert width_after == pytest.approx(width_before)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_history_exhausted_goes_to_oldest_bar_and_shows_status_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN30)
    _, width_before = _view_center_and_width(window)

    _run_go_to_date(window, monkeypatch, date(2023, 1, 9))
    qtbot.waitUntil(
        lambda: window.statusBar().currentMessage() == "Earliest available: 2024-06-03",
        timeout=20_000,
    )
    bars = _settled(qtbot, window)

    assert bars[0].timestamp == _FLOOR
    left, right = _view(window)
    assert left == pytest.approx(-0.5)
    assert (right - left) == pytest.approx(width_before)
    assert window.statusBar().currentMessage() == "Earliest available: 2024-06-03"

    # A second Go to Date older than the already-exhausted history still jumps immediately.
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.jump_to_last_bar()
    window.statusBar().clearMessage()
    calls_before = len(source.calls)

    _run_go_to_date(window, monkeypatch, date(2022, 5, 1))
    assert len(source.calls) == calls_before
    left2, right2 = _view(window)
    assert left2 == pytest.approx(-0.5)
    assert (right2 - left2) == pytest.approx(width_before)
    assert window.statusBar().currentMessage() == "Earliest available: 2024-06-03"


def test_older_history_error_goes_to_oldest_bar_and_shows_error_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN30)
    _, width_before = _view_center_and_width(window)

    def fail_older(
        _symbol: str,
        _timeframe: Timeframe,
        _start: datetime,
        _end: datetime,
    ) -> list[Bar]:
        raise RuntimeError("provider unreachable")

    monkeypatch.setattr(source, "fetch_bars", fail_older)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    qtbot.waitUntil(
        lambda: "Loading older XBI 30m history failed." in window.statusBar().currentMessage(),
        timeout=20_000,
    )
    _settled(qtbot, window)

    left, right = _view(window)
    assert left == pytest.approx(-0.5)
    assert (right - left) == pytest.approx(width_before)
    assert "Loading older XBI 30m history failed." in window.statusBar().currentMessage()
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_future_date_goes_to_newest_bar(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    bars = _show(qtbot, window, Timeframe.MIN5)

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(50.0, 90.0)
    _, width_before = _view_center_and_width(window)
    assert width_before == pytest.approx(40.0)

    _run_go_to_date(window, monkeypatch, date(2030, 1, 1))

    left, right = _view(window)
    assert right == pytest.approx(len(bars) + 4.5)
    assert (right - left) == pytest.approx(width_before)
    assert left <= len(bars) - 1 <= right


def test_symbol_and_timeframe_switch_cancel_pending_go_to_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN30)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    window._on_symbol_changed("MSFT")
    gate.set()

    new_bars = _settled(qtbot, window)
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.symbol == "MSFT"
    assert new_bars[0].timestamp == _ALPACA_FETCH_START
    left, right = _view(window)
    assert right == pytest.approx(len(new_bars) + 4.5)
    assert left <= len(new_bars) - 1 <= right
    assert "Earliest available:" not in window.statusBar().currentMessage()

    # Switching timeframe while a go-to is pending also cancels it.
    source.gated.clear()
    gate2 = threading.Event()
    source.gate = gate2
    _show(qtbot, window, Timeframe.MIN30)
    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    calls_before_tf = len(source.calls)
    window._on_timeframe_changed(Timeframe.DAILY)
    gate2.set()

    daily_bars = _settled(qtbot, window)
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.timeframe == Timeframe.DAILY
    d_left, d_right = _view(window)
    assert d_right == pytest.approx(len(daily_bars) + 4.5)
    assert d_left <= len(daily_bars) - 1 <= d_right
    assert not any(
        tf == Timeframe.DAILY and start.year < 2016
        for tf, start, _end in source.calls[calls_before_tf:]
    )

    source.gated.clear()
    gate3 = threading.Event()
    source.gate = gate3
    min30_bars = _show(qtbot, window, Timeframe.MIN30)
    mid_target = date(2026, 9, 15)
    _run_go_to_date(window, monkeypatch, mid_target)
    assert _view(window)[1] < len(min30_bars) - 1

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    _switch_timeframe(window, Timeframe.DAILY)
    source.gate = None
    gate3.set()

    mid_daily_bars = _settled(qtbot, window)
    mid_idx = next(
        i for i, bar in enumerate(mid_daily_bars)
        if daily_bar_date(bar.timestamp, None) == mid_target
    )
    mid_center, mid_width = _view_center_and_width(window)
    assert mid_center == pytest.approx(float(mid_idx))
    assert mid_width == pytest.approx(_DEFAULT_VIEW_WIDTH)

    _run_go_to_date(window, monkeypatch, date(2024, 7, 15))
    source.gated.clear()
    gate4 = threading.Event()
    source.gate = gate4
    _switch_timeframe(window, Timeframe.MIN30)
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    _switch_timeframe(window, Timeframe.DAILY)
    source.gate = None
    gate4.set()

    final_daily = _settled(qtbot, window)
    f_left, f_right = _view(window)
    assert f_right == pytest.approx(len(final_daily) + 4.5)
    assert f_left <= len(final_daily) - 1 <= f_right


def test_new_go_to_date_cancels_pending_go_to_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    initial_bars = _show(qtbot, window, Timeframe.MIN30)

    _run_go_to_date(window, monkeypatch, date(2023, 1, 9))
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    # Replace the pending go-to with an already-loaded date.
    in_range = date(2026, 9, 15)
    _run_go_to_date(window, monkeypatch, in_range)
    initial_indices = [
        i for i, bar in enumerate(initial_bars) if bar.timestamp.astimezone(ET).date() == in_range
    ]
    assert _view_center_and_width(window)[0] == pytest.approx(
        (initial_indices[0] + initial_indices[-1]) / 2.0
    )
    gate.set()

    bars = _settled(qtbot, window)
    assert len(bars) >= len(initial_bars)
    indices = [i for i, bar in enumerate(bars) if bar.timestamp.astimezone(ET).date() == in_range]
    assert _view_center_and_width(window)[0] == pytest.approx((indices[0] + indices[-1]) / 2.0)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_futures_intraday_sunday_evening_bars_belong_to_monday_session(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    friday = date(2026, 10, 16)
    sunday = date(2026, 10, 18)
    monday = date(2026, 10, 19)
    tuesday = date(2026, 10, 20)
    wednesday = date(2026, 10, 21)
    source = _FuturesSource([friday, monday, tuesday, wednesday])
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", datetime(2026, 10, 21, 16, 0, tzinfo=ET))

    window._single_pane._state.symbol = "ES=F"
    window._single_pane._state.timeframe = Timeframe.MIN30
    window._single_pane._load()
    bars = _settled(qtbot, window)

    sunday_open = datetime.combine(sunday, time(18, 0), tzinfo=ET)
    monday_last = datetime.combine(monday, time(16, 30), tzinfo=ET)
    monday_midnight = datetime.combine(monday, time(0, 0), tzinfo=ET)
    first_mon = next(i for i, bar in enumerate(bars) if bar.timestamp == sunday_open)
    last_mon = next(i for i, bar in enumerate(bars) if bar.timestamp == monday_last)
    midnight_mon = next(i for i, bar in enumerate(bars) if bar.timestamp == monday_midnight)
    assert first_mon < midnight_mon < last_mon

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(float(len(bars) - 40), float(len(bars)))
    _, width_before = _view_center_and_width(window)

    _run_go_to_date(window, monkeypatch, monday)

    expected_monday_center = (first_mon + last_mon) / 2.0
    naive_monday_center = (midnight_mon + last_mon) / 2.0
    center, width_after = _view_center_and_width(window)
    assert expected_monday_center < naive_monday_center
    assert center == pytest.approx(expected_monday_center)
    assert width_after == pytest.approx(width_before)

    # Sunday has no session of its own (Sunday 18:00 ET is Monday), so it goes to Friday.
    thursday_open = datetime.combine(date(2026, 10, 15), time(18, 0), tzinfo=ET)
    friday_last = datetime.combine(friday, time(16, 30), tzinfo=ET)
    first_fri = next(i for i, bar in enumerate(bars) if bar.timestamp == thursday_open)
    last_fri = next(i for i, bar in enumerate(bars) if bar.timestamp == friday_last)

    _run_go_to_date(window, monkeypatch, sunday)
    assert _view_center_and_width(window)[0] == pytest.approx((first_fri + last_fri) / 2.0)


def test_crypto_intraday_uses_utc_seven_day_dates(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saturday = date(2026, 10, 17)
    source = _CryptoSource(date(2026, 10, 14), date(2026, 10, 20))
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", datetime(2026, 10, 20, 23, 0, tzinfo=UTC))

    window._single_pane._state.symbol = "BTC-USD"
    window._single_pane._state.timeframe = Timeframe.MIN30
    window._single_pane._load()
    bars = _settled(qtbot, window)

    sat_indices = [i for i, bar in enumerate(bars) if bar.timestamp.astimezone(UTC).date() == saturday]
    assert len(sat_indices) == 48

    _run_go_to_date(window, monkeypatch, saturday)
    assert _view_center_and_width(window)[0] == pytest.approx(
        (sat_indices[0] + sat_indices[-1]) / 2.0
    )


def test_ctrl_g_shortcut_opens_dialog_with_center_date_and_cancel_changes_nothing(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    window.resize(1100, 700)
    window.show()
    window.activateWindow()
    qtbot.waitExposed(window)
    qtbot.waitUntil(window.isActiveWindow)

    # Before any chart is loaded, Ctrl+G opens and defaults to today.
    window._single_pane._chart._master.setFocus()
    QApplication.processEvents()
    no_chart_info = _run_go_to_date(
        window, monkeypatch, date(2025, 1, 2), accepted=False, via_shortcut=True, qtbot=qtbot,
    )
    assert no_chart_info["opened"] == 1
    assert no_chart_info["calendar_popup"] is True
    assert no_chart_info["initial_date"] == _FixedDateTime.now().date()

    bars = _show(qtbot, window, Timeframe.DAILY)
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(300.0, 380.0)
    before_view = _view(window)
    expected_default = daily_bar_date(bars[340].timestamp, None)

    window._single_pane._chart._master.setFocus()
    cancel_info = _run_go_to_date(
        window, monkeypatch, date(2025, 1, 15), accepted=False, via_shortcut=True, qtbot=qtbot,
    )
    assert cancel_info["opened"] == 1
    assert cancel_info["calendar_popup"] is True
    assert cancel_info["initial_date"] == expected_default
    assert _view(window) == pytest.approx(before_view)

    # Accepting via Ctrl+G centres the chosen date.
    target = date(2025, 1, 15)
    expected_idx = next(
        i for i, bar in enumerate(bars) if daily_bar_date(bar.timestamp, None) == target
    )
    ok_info = _run_go_to_date(
        window, monkeypatch, target, accepted=True, via_shortcut=True, qtbot=qtbot,
    )
    assert ok_info["opened"] == 1
    center, width = _view_center_and_width(window)
    assert center == pytest.approx(float(expected_idx))
    assert width == pytest.approx(80.0)


def test_go_to_date_dialog_controls_and_round_trip(qtbot: Any) -> None:
    dialog = GoToDateDialog(date(2026, 11, 25))
    qtbot.addWidget(dialog)
    assert dialog.objectName() == "goToDateDialog"
    assert dialog.windowTitle() == "Go to Date"
    assert bool(dialog.windowFlags() & Qt.WindowType.FramelessWindowHint)
    edit = dialog.findChild(QDateEdit, "goToDateEdit")
    assert edit is not None
    assert edit.calendarPopup() is True
    assert edit.displayFormat() == "yyyy-MM-dd"
    assert dialog.selected_date() == date(2026, 11, 25)
    edit.setDate(QDate(2025, 4, 10))
    assert dialog.selected_date() == date(2025, 4, 10)


def test_weekday_on_39m_centres_middle_of_session(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    bars = _show(qtbot, window, Timeframe.MIN39)

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(len(bars) - 60.0, float(len(bars)))
    _, width_before = _view_center_and_width(window)

    target = date(2026, 9, 15)
    session_indices = [
        i for i, bar in enumerate(bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(session_indices) == 10
    expected_center = (session_indices[0] + session_indices[-1]) / 2.0

    _run_go_to_date(window, monkeypatch, target)

    center, width_after = _view_center_and_width(window)
    assert center == pytest.approx(expected_center)
    assert width_after == pytest.approx(width_before)


def test_backfill_error_followed_by_go_to_date_goes_to_oldest_bar_without_hanging(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _FlooredSource(_FLOOR)
    base_fetch = source.fetch_bars
    recent_start = history_policy.recent_history_start(
        Timeframe.MIN30, _ALPACA_FETCH_START, _NOW, hours=US_EQUITY,
    )
    failed = False

    def fail_backfill(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        nonlocal failed
        if timeframe == Timeframe.MIN30 and end <= recent_start:
            failed = True
            raise RuntimeError("backfill unavailable")
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", fail_backfill)
    window = _alpaca_window(qtbot, tmp_path / "test.db", monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN30)

    assert failed
    assert "Older history could not be loaded:" in window.statusBar().currentMessage()
    _, width_before = _view_center_and_width(window)
    calls_before = len(source.calls)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))

    left, right = _view(window)
    assert left == pytest.approx(-0.5)
    assert (right - left) == pytest.approx(width_before)
    assert len(source.calls) == calls_before
    assert "Older history could not be loaded:" in window.statusBar().currentMessage()
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_backfill_error_with_pending_go_to_date_goes_to_oldest_bar_and_shows_error(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _FlooredSource(_FLOOR)
    base_fetch = source.fetch_bars
    recent_start = history_policy.recent_history_start(
        Timeframe.MIN30, _ALPACA_FETCH_START, _NOW, hours=US_EQUITY,
    )
    backfill_reached = threading.Event()
    release_backfill = threading.Event()

    def gated_fail_backfill(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.MIN30 and end <= recent_start:
            backfill_reached.set()
            assert release_backfill.wait(20)
            raise RuntimeError("backfill unavailable")
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gated_fail_backfill)
    window = _alpaca_window(qtbot, tmp_path / "test.db", monkeypatch, source)
    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.MIN30
    window._single_pane._load()
    qtbot.waitUntil(
        lambda: backfill_reached.is_set() and window._single_pane._current_series is not None,
        timeout=20_000,
    )
    _, width_before = _view_center_and_width(window)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    release_backfill.set()
    _settled(qtbot, window)

    left, right = _view(window)
    assert left == pytest.approx(-0.5)
    assert (right - left) == pytest.approx(width_before)
    assert "Older history could not be loaded:" in window.statusBar().currentMessage()
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_older_reset_keeps_pending_go_to_date_across_reload(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN30)
    source = _FlooredSource(_FLOOR, ex_before=_at(date(2025, 6, 2)))
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.MIN30)
    request_before = window._single_pane._load_state.current_request
    assert request_before is not None

    target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, target)
    qtbot.waitUntil(lambda: _session_centered(window, target), timeout=30_000)
    bars = _settled(qtbot, window)

    assert window._single_pane._load_state.current_request is not None
    assert window._single_pane._load_state.current_request.generation > request_before.generation
    session_indices = [
        i for i, bar in enumerate(bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert session_indices
    assert _view_center_and_width(window)[0] == pytest.approx(
        (session_indices[0] + session_indices[-1]) / 2.0
    )
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_backfill_does_not_centre_on_partially_loaded_intraday_day(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    full_bars = _bars(Timeframe.MIN30, date(2026, 9, 14), date(2026, 9, 18))
    target = date(2026, 9, 15)
    partial_cutoff = _at(target, 13, 0)
    partial_bars = [bar for bar in full_bars if bar.timestamp >= partial_cutoff]

    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.MIN30
    window._single_pane._on_fetch_done(
        OHLCVSeries(_SYMBOL, Timeframe.MIN30, partial_bars),
        history_complete=False,
    )
    before_view = _view(window)

    _run_go_to_date(window, monkeypatch, target)
    assert _view(window) == pytest.approx(before_view)

    window._single_pane._apply_history_merge(
        OHLCVSeries(_SYMBOL, Timeframe.MIN30, full_bars),
        history_complete=False,
    )
    full_indices = [
        i for i, bar in enumerate(full_bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(full_indices) == 13
    assert _view_center_and_width(window)[0] == pytest.approx(
        (full_indices[0] + full_indices[-1]) / 2.0
    )

    # Once history is complete, a partly available oldest day still centres.
    window._single_pane._on_fetch_done(
        OHLCVSeries(_SYMBOL, Timeframe.MIN30, partial_bars),
        history_complete=False,
    )
    _run_go_to_date(window, monkeypatch, target)
    window._single_pane._apply_history_merge(
        OHLCVSeries(_SYMBOL, Timeframe.MIN30, partial_bars),
        history_complete=True,
    )
    partial_indices = [
        i for i, bar in enumerate(partial_bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(partial_indices) == 6
    assert _view_center_and_width(window)[0] == pytest.approx(
        (partial_indices[0] + partial_indices[-1]) / 2.0
    )


def test_empty_series_clears_pending_go_to_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[str, str]] = []
    source = _LiveSource()
    monkeypatch.setattr(source, "fetch_bars", lambda *_args: [])
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    monkeypatch.setattr(
        controller_module,
        "show_warning",
        lambda _parent, title, message: warnings.append((title, message)),
    )

    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.DAILY
    window._single_pane._load()
    _run_go_to_date(window, monkeypatch, date(2025, 6, 18))
    bars = _settled(qtbot, window)

    assert bars == []
    assert warnings and warnings[0][0] == "No Data"
    assert window._single_pane._load_state.go_to_date_target is None


_DEFAULT_VIEW_WIDTH = float(history_policy.INITIAL_VISIBLE_BARS) + 5.0


def _switch_timeframe(window: MainWindow, timeframe: Timeframe) -> None:
    window._symbol_bar._tf_buttons[timeframe].click()


def test_timeframe_switch_from_daily_mid_history_to_5m_centres_session_at_default_width(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2026, 9, 15)
    target_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == target
    )
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(target_idx - 15.0, target_idx + 15.0)
    _run_go_to_date(window, monkeypatch, target)
    _, width_before = _view_center_and_width(window)
    assert width_before == pytest.approx(30.0)
    assert _view(window)[1] < len(daily_bars) - 1

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    session_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(session_indices) == 78
    expected_center = (session_indices[0] + session_indices[-1]) / 2.0
    center, width_after = _view_center_and_width(window)
    assert center == pytest.approx(expected_center)
    assert width_after == pytest.approx(5 * 78.0)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_timeframe_switch_from_daily_default_view_opens_5m_at_newest_bars(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    left_before, right_before = _view(window)
    assert right_before == pytest.approx(len(daily_bars) + 4.5)
    assert (right_before - left_before) == pytest.approx(_DEFAULT_VIEW_WIDTH)

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    left, right = _view(window)
    assert right == pytest.approx(len(bars_5m) + 4.5)
    assert left <= len(bars_5m) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_timeframe_switch_from_daily_sep_15_with_newest_bar_visible_opens_15m_at_newest_bars(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _AdjustedSource(timedelta(days=100))
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, source)
    monkeypatch.setattr(_FixedDateTime, "frozen", datetime(2026, 12, 3, 12, 0, tzinfo=ET))
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2026, 9, 15)
    target_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == target
    )
    assert 50 <= (len(daily_bars) - 1) - target_idx <= 60

    _run_go_to_date(window, monkeypatch, target)
    left_before, right_before = _view(window)
    newest_x = float(len(daily_bars) - 1)
    assert left_before <= newest_x <= right_before
    newest_fraction = (newest_x - left_before) / (right_before - left_before)
    assert 0.7 < newest_fraction < 0.85

    _switch_timeframe(window, Timeframe.MIN15)
    bars_15m = _settled(qtbot, window)

    left, right = _view(window)
    assert right == pytest.approx(len(bars_15m) + 4.5)
    assert left <= len(bars_15m) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_timeframe_switch_from_daily_zoomed_in_unpanned_opens_5m_at_newest_bars(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    right_default = len(daily_bars) + 4.5
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(right_default - 30.0, right_default)
    left_before, right_before = _view(window)
    assert right_before == pytest.approx(right_default)
    assert (right_before - left_before) == pytest.approx(30.0)
    assert left_before <= len(daily_bars) - 1 <= right_before

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    left, right = _view(window)
    assert right == pytest.approx(len(bars_5m) + 4.5)
    assert left <= len(bars_5m) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_timeframe_switch_from_daily_newest_bar_just_off_screen_carries_center_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    newest_x = float(len(daily_bars) - 1)
    right_panned = newest_x - 0.5
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(right_panned - 30.0, right_panned)
    left_before, right_before = _view(window)
    assert right_before < newest_x
    center_idx = round((left_before + right_before) / 2.0)
    expected_date = daily_bar_date(daily_bars[center_idx].timestamp, None)

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    session_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == expected_date
    ]
    assert len(session_indices) == 78
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((session_indices[0] + session_indices[-1]) / 2.0)
    assert width == pytest.approx(5 * 78.0)


def test_timeframe_switch_from_daily_newest_bar_near_right_edge_after_small_scroll_opens_5m_at_newest_bars(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    left0, right0 = _view(window)
    width = right0 - left0
    newest_x = float(len(daily_bars) - 1)
    scrolled_left = newest_x - 0.905 * width
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(scrolled_left, scrolled_left + width)
    left_before, right_before = _view(window)
    newest_fraction = (newest_x - left_before) / (right_before - left_before)
    assert 0.9 <= newest_fraction <= 0.91

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    left, right = _view(window)
    assert right == pytest.approx(len(bars_5m) + 4.5)
    assert left <= len(bars_5m) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_timeframe_switch_from_5m_mid_history_to_daily_centres_that_day(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    bars_5m = _show(qtbot, window, Timeframe.MIN5)

    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(len(bars_5m) - 60.0, float(len(bars_5m)))
    target = date(2026, 9, 15)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(bars_5m) - 1

    _switch_timeframe(window, Timeframe.DAILY)
    daily_bars = _settled(qtbot, window)

    expected_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == target
    )
    center, width = _view_center_and_width(window)
    assert center == pytest.approx(float(expected_idx))
    assert width == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_timeframe_switch_to_5m_older_than_history_shows_oldest_bar_and_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2025, 6, 18))
    assert _view(window)[1] < len(daily_bars) - 1

    _switch_timeframe(window, Timeframe.MIN5)
    qtbot.waitUntil(
        lambda: window.statusBar().currentMessage() == "Earliest available: 2026-08-31",
        timeout=20_000,
    )
    bars_5m = _settled(qtbot, window)

    assert bars_5m[0].timestamp.astimezone(ET).date() == date(2026, 8, 31)
    left, right = _view(window)
    assert left == pytest.approx(-0.5)
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)
    assert window.statusBar().currentMessage() == "Earliest available: 2026-08-31"


def test_symbol_switch_while_viewing_mid_history_opens_at_newest_bars(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2025, 6, 18))
    assert _view(window)[1] < len(daily_bars) - 1

    window._symbol_bar.symbol_changed.emit("MSFT")
    msft_bars = _settled(qtbot, window)

    left, right = _view(window)
    assert right == pytest.approx(len(msft_bars) + 4.5)
    assert left <= len(msft_bars) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_two_quick_timeframe_switches_carry_first_view_date(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _LiveSource()
    window = _window(qtbot, tmp_path / "live.db", monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    first_target = date(2026, 9, 15)
    first_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == first_target
    )
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(first_idx - 15.0, first_idx + 15.0)
    assert _view(window)[1] < len(daily_bars) - 1

    gate = threading.Event()
    source.gate = gate
    _switch_timeframe(window, Timeframe.MIN30)
    qtbot.waitUntil(source.gated.is_set, timeout=10_000)

    source.gate = None
    _switch_timeframe(window, Timeframe.MIN5)
    gate.set()
    bars_5m = _settled(qtbot, window)

    session_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == first_target
    ]
    assert len(session_indices) == 78
    center_5m, width_5m = _view_center_and_width(window)
    assert center_5m == pytest.approx((session_indices[0] + session_indices[-1]) / 2.0)
    assert width_5m == pytest.approx(5 * 78.0)
    assert "Earliest available:" not in window.statusBar().currentMessage()

    alpaca_db = tmp_path / "alpaca.db"
    _seed_alpaca(alpaca_db, Timeframe.MIN30)
    alpaca_source = _FlooredSource(_FLOOR)
    alpaca_gate = threading.Event()
    alpaca_source.gate = alpaca_gate
    alpaca_window = _alpaca_window(qtbot, alpaca_db, monkeypatch, alpaca_source)
    alpaca_daily = _show(qtbot, alpaca_window, Timeframe.DAILY)

    old_target = date(2024, 9, 16)
    _run_go_to_date(alpaca_window, monkeypatch, old_target)
    assert _view(alpaca_window)[1] < len(alpaca_daily) - 1

    _switch_timeframe(alpaca_window, Timeframe.MIN30)
    qtbot.waitUntil(alpaca_source.gated.is_set, timeout=20_000)

    second_target = date(2026, 9, 15)
    min30_series = alpaca_window._single_pane._current_series
    assert min30_series is not None
    second_indices = [
        i for i, bar in enumerate(min30_series.bars)
        if bar.timestamp.astimezone(ET).date() == second_target
    ]
    assert second_indices
    alpaca_window._single_pane._chart.plot_manager.price_viewbox().center_on_bars(
        second_indices[0], second_indices[-1],
    )
    _switch_timeframe(alpaca_window, Timeframe.DAILY)
    alpaca_gate.set()
    final_daily = _settled(qtbot, alpaca_window)

    old_idx = next(
        i for i, bar in enumerate(final_daily)
        if daily_bar_date(bar.timestamp, None) == old_target
    )
    center, width = _view_center_and_width(alpaca_window)
    assert center == pytest.approx(float(old_idx))
    assert width == pytest.approx(_DEFAULT_VIEW_WIDTH)
    assert "Earliest available:" not in alpaca_window.statusBar().currentMessage()


def test_timeframe_switch_while_paging_older_history_carries_date_to_next_timeframe(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    _seed_alpaca(db_path, Timeframe.MIN15)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    old_target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, old_target)
    assert _view(window)[1] < len(daily_bars) - 1

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)

        series_5m = window._single_pane._current_series
        assert series_5m is not None
        assert series_5m.timeframe == Timeframe.MIN5
        assert window._single_pane._chart.plot_manager.price_viewbox().bar_count == 0
        assert window._single_pane._chart.plot_manager._candle_plot is None
        qtbot.waitUntil(lambda: not window._single_pane._chart.activity_overlay.isHidden(), timeout=2_000)

        source.gate = None
        _switch_timeframe(window, Timeframe.MIN15)
    finally:
        source.gate = None
        gate.set()

    qtbot.waitUntil(
        lambda: (
            window._single_pane._current_series is not None
            and window._single_pane._current_series.timeframe == Timeframe.MIN15
            and _session_centered(window, old_target)
        ),
        timeout=30_000,
    )
    bars_15m = _settled(qtbot, window)

    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.timeframe == Timeframe.MIN15
    session_indices = [
        i for i, bar in enumerate(bars_15m) if bar.timestamp.astimezone(ET).date() == old_target
    ]
    assert len(session_indices) == 26
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((session_indices[0] + session_indices[-1]) / 2.0)
    assert width == pytest.approx(_DEFAULT_VIEW_WIDTH)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_timeframe_switch_uncached_two_stage_merge_preserves_centred_view(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _FlooredSource(_FLOOR)
    base_fetch = source.fetch_bars
    backfill_reached = threading.Event()
    release_backfill = threading.Event()
    window = _alpaca_window(qtbot, tmp_path / "test.db", monkeypatch, source)
    hours = window._route_for_symbol(_SYMBOL).aggregator.trading_hours(_SYMBOL)
    recent_start = history_policy.recent_history_start(
        Timeframe.MIN30,
        _ALPACA_FETCH_START,
        _NOW,
        window._single_pane._extensions.lookback_bars_for(_SYMBOL, Timeframe.MIN30, hours),
        hours=US_EQUITY,
    )

    def gated_backfill(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.MIN30 and end <= recent_start:
            backfill_reached.set()
            assert release_backfill.wait(20)
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gated_backfill)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2026, 9, 28)
    target_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == target
    )
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(target_idx - 15.0, target_idx + 15.0)
    assert _view(window)[1] < len(daily_bars) - 1

    _switch_timeframe(window, Timeframe.MIN30)
    qtbot.waitUntil(
        lambda: (
            backfill_reached.is_set()
            and window._single_pane._current_series is not None
            and window._single_pane._current_series.timeframe == Timeframe.MIN30
            and _session_centered(window, target)
        ),
        timeout=20_000,
    )

    recent_series = window._single_pane._current_series
    assert recent_series is not None
    recent_bars = list(recent_series.bars)
    assert recent_bars[0].timestamp > _ALPACA_FETCH_START
    recent_indices = [
        i for i, bar in enumerate(recent_bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(recent_indices) == 13
    recent_center, recent_width = _view_center_and_width(window)
    assert recent_center == pytest.approx((recent_indices[0] + recent_indices[-1]) / 2.0)
    assert recent_width == pytest.approx(_DEFAULT_VIEW_WIDTH)

    release_backfill.set()
    full_bars = _settled(qtbot, window)

    assert len(full_bars) > len(recent_bars)
    assert full_bars[0].timestamp == _ALPACA_FETCH_START
    full_indices = [
        i for i, bar in enumerate(full_bars) if bar.timestamp.astimezone(ET).date() == target
    ]
    assert len(full_indices) == 13
    full_center, full_width = _view_center_and_width(window)
    assert full_center == pytest.approx((full_indices[0] + full_indices[-1]) / 2.0)
    assert full_width == pytest.approx(_DEFAULT_VIEW_WIDTH)
    assert "Earliest available:" not in window.statusBar().currentMessage()


def test_carried_5m_near_series_edge_counts_available_sessions_and_ctrl_g_keeps_width(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "test.db", monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    # First 5m session in _LiveSource (0 sessions before + target + 2 after = 3 sessions).
    first_5m_day = date(2026, 8, 31)
    first_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == first_5m_day
    )
    vb = window._single_pane._chart.plot_manager.price_viewbox()
    vb.update_y_zoom(first_idx - 15.0, first_idx + 15.0)
    assert _view(window)[1] < len(daily_bars) - 1

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)
    first_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == first_5m_day
    ]
    assert len(first_indices) == 78
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((first_indices[0] + first_indices[-1]) / 2.0)
    assert width == pytest.approx(3 * 78.0)

    # Second 5m session (1 session before + target + 2 after = 4 sessions).
    _show(qtbot, window, Timeframe.DAILY)
    second_5m_day = date(2026, 9, 1)
    second_idx = next(
        i for i, bar in enumerate(daily_bars) if daily_bar_date(bar.timestamp, None) == second_5m_day
    )
    vb.update_y_zoom(second_idx - 15.0, second_idx + 15.0)
    assert _view(window)[1] < len(daily_bars) - 1

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)
    second_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == second_5m_day
    ]
    assert len(second_indices) == 78
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((second_indices[0] + second_indices[-1]) / 2.0)
    assert width == pytest.approx(4 * 78.0)

    # 15m carried switch (5 * 26 = 130 < default opening width) stays at default width.
    _switch_timeframe(window, Timeframe.MIN15)
    bars_15m = _settled(qtbot, window)
    indices_15m = [
        i for i, bar in enumerate(bars_15m) if bar.timestamp.astimezone(ET).date() == second_5m_day
    ]
    assert len(indices_15m) == 26
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((indices_15m[0] + indices_15m[-1]) / 2.0)
    assert width == pytest.approx(_DEFAULT_VIEW_WIDTH)

    # Ctrl+G (not carried) on 5m at default width keeps default width, not 5 sessions.
    bars_5m = _show(qtbot, window, Timeframe.MIN5)
    _, default_width_5m = _view_center_and_width(window)
    assert default_width_5m == pytest.approx(_DEFAULT_VIEW_WIDTH)
    target = date(2026, 9, 15)
    target_indices = [
        i for i, bar in enumerate(bars_5m) if bar.timestamp.astimezone(ET).date() == target
    ]
    _run_go_to_date(window, monkeypatch, target)
    center, width = _view_center_and_width(window)
    assert center == pytest.approx((target_indices[0] + target_indices[-1]) / 2.0)
    assert width == pytest.approx(_DEFAULT_VIEW_WIDTH)


def _record_draw_handlers(
    window: MainWindow,
    target: date,
) -> list[tuple[str, tuple[float, float], bool, bool]]:
    """Wrap MainWindow draw handlers and record (name, view, centered, newest_visible) after each."""
    records: list[tuple[str, tuple[float, float], bool, bool]] = []

    def wrap(name: str, attr: str) -> None:
        original = getattr(window._single_pane, attr)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            series = window._single_pane._current_series
            if series is not None and series.bars:
                left, right = _view(window)
                newest_visible = left <= float(len(series.bars) - 1) <= right
                records.append((name, (left, right), _session_centered(window, target), newest_visible))
            return result

        setattr(window._single_pane, attr, wrapped)

    wrap("cached_ready", "_on_chart_cached_ready")
    wrap("recent_ready", "_on_chart_recent_ready")
    wrap("fetch_done", "_on_chart_fetch_done")
    wrap("older_done", "_on_older_history_done")
    wrap("partial_refresh", "_refresh_partial_history")
    return records


def test_timeframe_switch_to_cached_5m_older_than_600d_window_centres_without_jump(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    older_start = _at(date(2024, 12, 2))
    assert older_start < _ALPACA_FETCH_START
    _seed(
        db_path,
        Timeframe.MIN5,
        _bars(Timeframe.MIN5, date(2024, 12, 2), _WEDNESDAY),
        older_start,
        _WEDNESDAY_CLOSE,
        _ALPACA,
    )
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2025, 1, 15)
    assert _at(target) < _ALPACA_FETCH_START
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    records = _record_draw_handlers(window, target)
    calls_before = len(source.calls)

    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    cached_records = [rec for rec in records if rec[0] == "cached_ready"]
    assert len(cached_records) == 1
    _, cached_view, cached_centered, cached_newest = cached_records[0]
    assert cached_centered
    assert not cached_newest
    assert (cached_view[1] - cached_view[0]) == pytest.approx(5 * 78.0)

    # No repaint-visible state showed the newest bars.
    assert all(not newest_visible for _, _, _, newest_visible in records)

    # After settling, the view has not moved and bars before the 600-day window remain.
    assert _view(window) == pytest.approx(cached_view)
    assert _session_centered(window, target)
    assert bars_5m[0].timestamp < _ALPACA_FETCH_START
    assert not any(
        tf == Timeframe.MIN5 and end <= _ALPACA_FETCH_START
        for tf, _start, end in source.calls[calls_before:]
    )


@pytest.mark.parametrize("seed_target_window", [False, True])
def test_timeframe_switch_to_synthesized_39m_with_older_base_cache_centres_without_jump(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed_target_window: bool,
) -> None:
    db_path = tmp_path / f"synth_{seed_target_window}.db"
    older_start = _at(date(2024, 11, 4))
    assert older_start < _ALPACA_FETCH_START
    base_bars = _bars(Timeframe.MIN5, date(2024, 11, 4), _WEDNESDAY)
    _seed(
        db_path,
        Timeframe.MIN5,
        base_bars,
        older_start,
        _WEDNESDAY_CLOSE,
        _ALPACA,
    )
    source = _FlooredSource(_FLOOR)
    if seed_target_window:
        aggregator = Aggregator(source, trading_hours=lambda _s: US_EQUITY)
        window_5m = [bar for bar in base_bars if bar.timestamp >= _ALPACA_FETCH_START]
        synth_window = aggregator.synthesize_cached_bars(window_5m, Timeframe.MIN39, US_EQUITY)
        _seed(
            db_path,
            Timeframe.MIN39,
            synth_window,
            _ALPACA_FETCH_START,
            _WEDNESDAY_CLOSE,
            _ALPACA,
        )
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2025, 1, 15)
    assert _at(target) < _ALPACA_FETCH_START
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    records = _record_draw_handlers(window, target)
    calls_before = len(source.calls)

    _switch_timeframe(window, Timeframe.MIN39)
    bars_39m = _settled(qtbot, window)

    assert records
    if seed_target_window:
        cached_records = [rec for rec in records if rec[0] == "cached_ready"]
        assert len(cached_records) == 1
        assert cached_records[0][2]
        assert not cached_records[0][3]
    first_view = records[0][1]
    assert records[0][2]
    assert all(not newest_visible for _, _, _, newest_visible in records)
    assert _view(window) == pytest.approx(first_view)
    assert _session_centered(window, target)
    assert (first_view[1] - first_view[0]) == pytest.approx(_DEFAULT_VIEW_WIDTH)
    assert bars_39m[0].timestamp < _ALPACA_FETCH_START
    assert not any(
        tf == Timeframe.MIN5 and end <= _ALPACA_FETCH_START
        for tf, _start, end in source.calls[calls_before:]
    )


def test_load_without_carried_date_still_reads_from_600d_window(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    older_start = _at(date(2024, 12, 2))
    assert older_start < _ALPACA_FETCH_START
    _seed(
        db_path,
        Timeframe.MIN5,
        _bars(Timeframe.MIN5, date(2024, 12, 2), _WEDNESDAY),
        older_start,
        _WEDNESDAY_CLOSE,
        _ALPACA,
    )
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    _show(qtbot, window, Timeframe.DAILY)

    # Default Daily view (newest bar visible) switches to 5m with no carried date.
    _switch_timeframe(window, Timeframe.MIN5)
    bars_5m = _settled(qtbot, window)

    assert bars_5m[0].timestamp == _ALPACA_FETCH_START
    left, right = _view(window)
    assert right == pytest.approx(len(bars_5m) + 4.5)
    assert left <= len(bars_5m) - 1 <= right
    assert (right - left) == pytest.approx(_DEFAULT_VIEW_WIDTH)


def _count_chart_draws(window: MainWindow) -> dict[str, int]:
    counts = {"candles": 0, "volume": 0, "extensions": 0}
    pm = window._single_pane._chart.plot_manager
    real_candles = pm.draw_candles
    real_volume = pm.draw_volume
    real_extensions = window._single_pane._extensions.draw_all

    def count_candles(series: OHLCVSeries) -> None:
        counts["candles"] += 1
        real_candles(series)

    def count_volume(series: OHLCVSeries) -> None:
        counts["volume"] += 1
        real_volume(series)

    def count_extensions(series: OHLCVSeries, history_complete: bool) -> Any:
        counts["extensions"] += 1
        return real_extensions(series, history_complete)

    pm.draw_candles = count_candles  # type: ignore[method-assign]
    pm.draw_volume = count_volume  # type: ignore[method-assign]
    window._single_pane._extensions.draw_all = count_extensions  # type: ignore[method-assign]
    return counts


def test_carried_date_older_than_5m_cache_holds_empty_with_overlay_then_draws_centred(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    draws = _count_chart_draws(window)
    drawn_handlers: list[tuple[str, tuple[float, float], bool, bool]] = []
    pm = window._single_pane._chart.plot_manager

    def wrap_handler(name: str, attr: str) -> None:
        original = getattr(window._single_pane, attr)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            series = window._single_pane._current_series
            if series is not None and series.bars and pm.price_viewbox().bar_count > 0:
                left, right = _view(window)
                newest_visible = left <= float(len(series.bars) - 1) <= right
                drawn_handlers.append(
                    (name, (left, right), _session_centered(window, target), newest_visible),
                )
            return result

        setattr(window._single_pane, attr, wrapped)

    for label, attr in (
        ("cached_ready", "_on_chart_cached_ready"),
        ("recent_ready", "_on_chart_recent_ready"),
        ("fetch_done", "_on_chart_fetch_done"),
        ("older_done", "_on_older_history_done"),
        ("partial_refresh", "_refresh_partial_history"),
    ):
        wrap_handler(label, attr)

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)

        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None
        assert pm._volume_plot is None
        assert pm._last_price_line is None
        assert draws == {"candles": 0, "volume": 0, "extensions": 0}
        assert drawn_handlers == []

        overlay = window._single_pane._chart.activity_overlay
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert overlay.text() == "Loading XBI 5m back to Sep 16, 2024\u2026"
    finally:
        source.gate = None
        gate.set()

    bars_5m = _settled(qtbot, window)
    assert draws["candles"] == 1
    assert draws["volume"] == 1
    assert len(drawn_handlers) == 1
    assert drawn_handlers[0][0] == "older_done"
    assert drawn_handlers[0][2] is True
    assert drawn_handlers[0][3] is False
    assert window._single_pane._chart.activity_overlay.isHidden()
    assert pm.price_viewbox().bar_count == len(bars_5m)
    assert pm._candle_plot is not None
    assert _session_centered(window, target)
    assert _view_center_and_width(window)[1] == pytest.approx(5 * 78.0)


def test_carried_date_older_paging_progress_increases_monotonically_toward_one(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    overlay = window._single_pane._chart.activity_overlay
    progress_updates: list[float | None] = []
    real_set_progress = overlay.set_progress

    def record_progress(fraction: float | None) -> None:
        progress_updates.append(fraction)
        real_set_progress(fraction)

    overlay.set_progress = record_progress  # type: ignore[method-assign]

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert overlay.progress() is None
    finally:
        source.gate = None
        gate.set()

    _settled(qtbot, window)
    determinate = [value for value in progress_updates if value is not None]
    assert len(determinate) >= 3
    assert all(0.0 < value <= 1.0 for value in determinate)
    assert determinate == sorted(determinate)
    assert determinate[-1] > determinate[0]
    assert determinate[-1] >= 0.95
    assert overlay.isHidden()
    assert _session_centered(window, target)


def test_carried_date_in_cache_never_shows_activity_overlay(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    older_start = _at(date(2024, 12, 2))
    _seed(
        db_path,
        Timeframe.MIN5,
        _bars(Timeframe.MIN5, date(2024, 12, 2), _WEDNESDAY),
        older_start,
        _WEDNESDAY_CLOSE,
        _ALPACA,
    )
    source = _FlooredSource(_FLOOR)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2025, 1, 15)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    overlay = window._single_pane._chart.activity_overlay
    shown: list[str | None] = []
    real_show = overlay.show_activity

    def spy_show(text: str) -> None:
        shown.append(text)
        real_show(text)

    overlay.show_activity = spy_show  # type: ignore[method-assign]

    _switch_timeframe(window, Timeframe.MIN5)
    _settled(qtbot, window)
    qtbot.wait(300)

    assert shown == []
    assert overlay.isHidden()
    assert _session_centered(window, target)


def test_carried_date_unreachable_while_held_draws_oldest_bar_with_earliest_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    daily_source = _AdjustedSource(None)
    base_fetch = source.fetch_bars

    def intraday_floored_fetch(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if not timeframe.is_intraday:
            return daily_source.fetch_bars(symbol, timeframe, start, end)
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", intraday_floored_fetch)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2023, 1, 9))
    assert _view(window)[1] < len(daily_bars) - 1

    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None
    finally:
        source.gate = None
        gate.set()

    qtbot.waitUntil(
        lambda: window.statusBar().currentMessage() == "Earliest available: 2024-06-03",
        timeout=20_000,
    )
    bars_5m = _settled(qtbot, window)
    assert bars_5m[0].timestamp == _FLOOR
    assert pm.price_viewbox().bar_count == len(bars_5m)
    assert pm._candle_plot is not None
    assert _view(window)[0] == pytest.approx(-0.5)
    assert window.statusBar().currentMessage() == "Earliest available: 2024-06-03"
    assert overlay.isHidden()


def test_carried_date_older_history_error_while_held_draws_oldest_bar_with_error_message(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    base_fetch = source.fetch_bars
    gate = threading.Event()
    gated = threading.Event()

    def gated_fail_older(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.MIN5 and end <= _ALPACA_FETCH_START:
            gated.set()
            assert gate.wait(20)
            raise RuntimeError("provider unreachable")
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gated_fail_older)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    assert _view(window)[1] < len(daily_bars) - 1

    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None
    finally:
        gate.set()

    qtbot.waitUntil(
        lambda: "Loading older XBI 5m history failed." in window.statusBar().currentMessage(),
        timeout=20_000,
    )
    bars_5m = _settled(qtbot, window)
    assert pm.price_viewbox().bar_count == len(bars_5m)
    assert pm._candle_plot is not None
    assert _view(window)[0] == pytest.approx(-0.5)
    assert "Earliest available:" not in window.statusBar().currentMessage()
    assert overlay.isHidden()


def test_cancel_while_held_by_symbol_or_timeframe_switch_hides_overlay_and_loads_normally(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay

    # Cancel by switching symbol while held.
    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert pm.price_viewbox().bar_count == 0

        source.gate = None
        window._on_symbol_changed("MSFT")
        assert overlay.isHidden()
    finally:
        source.gate = None
        gate.set()

    msft_bars = _settled(qtbot, window)
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.symbol == "MSFT"
    assert pm.price_viewbox().bar_count == len(msft_bars)
    left, right = _view(window)
    assert left <= len(msft_bars) - 1 <= right
    assert overlay.isHidden()

    # Cancel by switching timeframe while held.
    window._on_symbol_changed(_SYMBOL)
    _settled(qtbot, window)
    _show(qtbot, window, Timeframe.DAILY)
    _run_go_to_date(window, monkeypatch, target)

    source.gated.clear()
    gate2 = threading.Event()
    source.gate = gate2
    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert pm.price_viewbox().bar_count == 0

        source.gate = None
        _switch_timeframe(window, Timeframe.DAILY)
        assert overlay.isHidden()
    finally:
        source.gate = None
        gate2.set()

    _settled(qtbot, window)
    assert _daily_centered(window, target)
    assert overlay.isHidden()


def test_carried_date_older_than_39m_base_cache_holds_empty_with_overlay_then_draws_centred(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    base_bars = _bars(Timeframe.MIN5, _ALPACA_FETCH_START.date(), _WEDNESDAY)
    _seed(db_path, Timeframe.MIN5, base_bars, _ALPACA_FETCH_START, _WEDNESDAY_CLOSE, _ALPACA)
    source = _FlooredSource(_FLOOR)
    aggregator = Aggregator(source, trading_hours=lambda _s: US_EQUITY)
    synth_39m = aggregator.synthesize_cached_bars(base_bars, Timeframe.MIN39, US_EQUITY)
    _seed(db_path, Timeframe.MIN39, synth_39m, _ALPACA_FETCH_START, _WEDNESDAY_CLOSE, _ALPACA)

    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2024, 9, 16)
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    draws = _count_chart_draws(window)
    pm = window._single_pane._chart.plot_manager

    try:
        _switch_timeframe(window, Timeframe.MIN39)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)

        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None
        assert draws == {"candles": 0, "volume": 0, "extensions": 0}

        overlay = window._single_pane._chart.activity_overlay
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert overlay.text() == "Loading XBI 39m back to Sep 16, 2024\u2026"
    finally:
        source.gate = None
        gate.set()

    bars_39m = _settled(qtbot, window)
    assert draws["candles"] == 1
    assert draws["volume"] == 1
    assert window._single_pane._chart.activity_overlay.isHidden()
    assert pm.price_viewbox().bar_count == len(bars_39m)
    assert bars_39m[0].timestamp < _ALPACA_FETCH_START
    assert _session_centered(window, target)
    assert _view_center_and_width(window)[1] == pytest.approx(_DEFAULT_VIEW_WIDTH)


def test_carried_date_exhausted_without_older_series_releases_held_draw_at_oldest_bar(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed(
        db_path,
        Timeframe.MIN5,
        _bars(Timeframe.MIN5, _FETCH_START.date(), _WEDNESDAY),
        _FETCH_START,
        _WEDNESDAY_CLOSE,
    )
    window = _window(qtbot, db_path, monkeypatch, _LiveSource())
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2025, 6, 18))
    assert _view(window)[1] < len(daily_bars) - 1

    draws = _count_chart_draws(window)
    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay
    older_done_calls: list[tuple[OHLCVSeries | None, str, bool, int]] = []
    real_older_done = window._single_pane._on_older_history_done

    def record_older_done(
        request: ChartLoadRequest,
        series: OHLCVSeries | None,
        outcome: str,
    ) -> None:
        older_done_calls.append(
            (series, outcome, window._single_pane._load_state.draw_held, pm.price_viewbox().bar_count)
        )
        real_older_done(request, series, outcome)

    monkeypatch.setattr(window._single_pane, "_on_older_history_done", record_older_done)

    _switch_timeframe(window, Timeframe.MIN5)
    qtbot.waitUntil(
        lambda: window.statusBar().currentMessage() == "Earliest available: 2026-08-31",
        timeout=20_000,
    )
    bars_5m = _settled(qtbot, window)

    assert older_done_calls == [(None, bar_sync.OLDER_EXHAUSTED, True, 0)]
    assert bars_5m[0].timestamp == _FETCH_START
    assert pm.price_viewbox().bar_count > 0
    assert pm.price_viewbox().bar_count == len(bars_5m)
    assert pm._candle_plot is not None
    assert draws["candles"] == 1
    assert draws["volume"] == 1
    assert _view(window)[0] == pytest.approx(-0.5)
    assert window.statusBar().currentMessage() == "Earliest available: 2026-08-31"
    assert overlay.isHidden()
    assert not window._single_pane._carried_overlay_timer.isActive()


def test_carried_date_prompt_older_paging_never_shows_activity_overlay(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    monkeypatch.setattr(
        controller_module,
        "_CARRIED_OVERLAY_DELAY_MS",
        controller_module._CARRIED_OVERLAY_DELAY_MS * 40,
    )
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    target = date(2025, 2, 24)
    assert _at(target) < _ALPACA_FETCH_START
    _run_go_to_date(window, monkeypatch, target)
    assert _view(window)[1] < len(daily_bars) - 1

    draws = _count_chart_draws(window)
    overlay = window._single_pane._chart.activity_overlay
    shown: list[str | None] = []
    real_show = overlay.show_activity

    def spy_show(text: str) -> None:
        shown.append(text)
        real_show(text)

    monkeypatch.setattr(overlay, "show_activity", spy_show)

    older_done_held: list[bool] = []
    real_older_done = window._single_pane._on_older_history_done

    def record_older_done(
        request: ChartLoadRequest,
        series: OHLCVSeries | None,
        outcome: str,
    ) -> None:
        older_done_held.append(window._single_pane._load_state.draw_held)
        real_older_done(request, series, outcome)

    monkeypatch.setattr(window._single_pane, "_on_older_history_done", record_older_done)

    _switch_timeframe(window, Timeframe.MIN5)
    qtbot.waitUntil(lambda: _session_centered(window, target), timeout=20_000)
    bars_5m = _settled(qtbot, window)

    assert older_done_held == [True]
    assert shown == []
    assert overlay.isHidden()
    assert not window._single_pane._carried_overlay_timer.isActive()
    assert draws["candles"] == 1
    assert bars_5m[0].timestamp < _ALPACA_FETCH_START
    assert _session_centered(window, target)
    assert _view_center_and_width(window)[1] == pytest.approx(5 * 78.0)


def test_ctrl_g_while_held_releases_hold_draws_centred_and_hides_overlay(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    _seed_alpaca(db_path, Timeframe.MIN5)
    source = _FlooredSource(_FLOOR)
    gate = threading.Event()
    source.gate = gate
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    assert _view(window)[1] < len(daily_bars) - 1

    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay
    in_range = date(2026, 9, 15)

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(source.gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert window._single_pane._load_state.draw_held is True
        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None

        _run_go_to_date(window, monkeypatch, in_range)
        assert window._single_pane._load_state.draw_held is False
        assert pm.price_viewbox().bar_count > 0
        assert pm._candle_plot is not None
        assert _session_centered(window, in_range)
        assert overlay.isHidden()
        assert not window._single_pane._carried_overlay_timer.isActive()
    finally:
        source.gate = None
        gate.set()

    bars_5m = _settled(qtbot, window)
    assert window._single_pane._load_state.draw_held is False
    assert pm.price_viewbox().bar_count == len(bars_5m)
    assert _session_centered(window, in_range)
    assert overlay.isHidden()


def test_carried_date_cached_refresh_error_while_held_releases_hold_draws_and_shows_error(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.db"
    cached_5m = _bars(Timeframe.MIN5, _ALPACA_FETCH_START.date(), _WEDNESDAY)
    _seed(
        db_path,
        Timeframe.MIN5,
        cached_5m,
        _ALPACA_FETCH_START,
        _WEDNESDAY_CLOSE,
        _ALPACA,
    )
    source = _FlooredSource(_FLOOR)
    base_fetch = source.fetch_bars
    gate = threading.Event()
    gated = threading.Event()

    def gated_fail_5m(
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.MIN5:
            gated.set()
            assert gate.wait(20)
            raise RuntimeError("provider unreachable")
        return base_fetch(symbol, timeframe, start, end)

    monkeypatch.setattr(source, "fetch_bars", gated_fail_5m)
    window = _alpaca_window(qtbot, db_path, monkeypatch, source)
    daily_bars = _show(qtbot, window, Timeframe.DAILY)

    _run_go_to_date(window, monkeypatch, date(2024, 9, 16))
    assert _view(window)[1] < len(daily_bars) - 1

    pm = window._single_pane._chart.plot_manager
    overlay = window._single_pane._chart.activity_overlay

    def current_phase() -> ChartLoadPhase:
        return window._single_pane._load_state.phase

    try:
        _switch_timeframe(window, Timeframe.MIN5)
        qtbot.waitUntil(gated.is_set, timeout=20_000)
        qtbot.waitUntil(lambda: not overlay.isHidden(), timeout=2_000)
        assert current_phase() is ChartLoadPhase.CACHED
        assert window._single_pane._load_state.draw_held is True
        assert pm.price_viewbox().bar_count == 0
        assert pm._candle_plot is None
    finally:
        gate.set()

    qtbot.waitUntil(
        lambda: current_phase() is ChartLoadPhase.STALE
        and not window._chart_load_tasks,
        timeout=20_000,
    )
    assert window._single_pane._load_state.draw_held is False
    assert window._single_pane._current_series is not None
    assert window._single_pane._current_series.bars == cached_5m
    assert pm.price_viewbox().bar_count == len(cached_5m)
    assert pm._candle_plot is not None
    assert overlay.isHidden()
    assert not window._single_pane._carried_overlay_timer.isActive()
    assert _view(window)[0] == pytest.approx(-0.5)
    assert window.statusBar().currentMessage() == (
        "XBI 5m: showing cached bars. The refresh failed: "
        "Loading XBI 5m history failed. Details were logged."
    )
