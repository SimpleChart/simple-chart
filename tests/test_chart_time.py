from __future__ import annotations

import os
import time as time_module
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QComboBox, QDialog
from pytestqt.qtbot import QtBot

from app.application_settings import ApplicationSettingsDialog
from app.controller import MainWindow
from chart.axis_format import TimeAxisItem
from chart.window import ChartWidget
from data.cache import Cache
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.base import DataProvider
from data.session import daily_bar_date
from data.timestamps import datetime_to_ms
from provider_support import startup_registry
from providers.yahoo import PROVIDER as YAHOO
from test_basis_change import _FixedDateTime, _settled, _window


@contextmanager
def _local_timezone(tz_name: str) -> Iterator[None]:
    previous = os.environ.get("TZ")
    os.environ["TZ"] = tz_name
    time_module.tzset()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time_module.tzset()


def test_time_axis_local_time_uses_each_timestamps_dst_offset(qtbot: QtBot) -> None:
    _ = qtbot
    jan_open = datetime(2026, 1, 15, 13, 30, tzinfo=UTC)
    jul_open = datetime(2026, 7, 15, 13, 30, tzinfo=UTC)

    with _local_timezone("America/Chicago"):
        axis = TimeAxisItem(orientation="bottom")

        jan_ms = np.array(
            [datetime_to_ms(jan_open), datetime_to_ms(jan_open + timedelta(minutes=5))],
            dtype=np.int64,
        )
        axis.set_timestamps(jan_ms, is_daily_or_weekly=False)
        axis.tickValues(0.0, 1.0, 400.0)
        assert axis.tickStrings([0.0], 1.0, 1.0) == ["07:30"]
        assert axis.format_crosshair_time(0.0) == "2026-01-15 07:30"

        jul_ms = np.array(
            [datetime_to_ms(jul_open), datetime_to_ms(jul_open + timedelta(minutes=5))],
            dtype=np.int64,
        )
        axis.set_timestamps(jul_ms, is_daily_or_weekly=False)
        axis.tickValues(0.0, 1.0, 400.0)
        assert axis.tickStrings([0.0], 1.0, 1.0) == ["08:30"]
        assert axis.format_crosshair_time(0.0) == "2026-07-15 08:30"


def test_tokyo_daily_and_weekly_bars_match_daily_bar_date(qtbot: QtBot) -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    hours = YAHOO.trading_hours("7203.T")
    assert hours is not None

    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    bottom = chart._price_panel.ax.getAxis("bottom")
    assert isinstance(bottom, TimeAxisItem)

    with _local_timezone("America/Chicago"):
        daily_bars = [
            Bar(datetime.combine(date(2026, 5, 7), time.min, tokyo).astimezone(UTC), 100.0, 101.0, 99.0, 100.5, 1_000),
            Bar(datetime.combine(date(2026, 5, 8), time.min, UTC), 100.5, 102.0, 100.0, 101.0, 1_000),
        ]
        daily_series = OHLCVSeries("7203.T", Timeframe.DAILY, daily_bars, hours)
        chart.plot_manager.draw_candles(daily_series)
        bottom.tickValues(0.0, 1.0, 400.0)

        for idx, bar in enumerate(daily_bars):
            expected = daily_bar_date(bar.timestamp, hours)
            assert bottom.format_crosshair_time(float(idx)) == expected.isoformat()
            assert bottom.tickStrings([float(idx)], 1.0, 1.0) == [f"{expected.strftime('%b')} {expected.day}"]

        weekly_bars = [
            Bar(datetime.combine(date(2026, 5, 4), time.min, tokyo).astimezone(UTC), 100.0, 102.0, 99.0, 101.0, 5_000),
            Bar(datetime.combine(date(2026, 5, 11), time.min, tokyo).astimezone(UTC), 101.0, 103.0, 100.0, 102.0, 5_000),
        ]
        weekly_series = OHLCVSeries("7203.T", Timeframe.WEEKLY, weekly_bars, hours)
        chart.plot_manager.draw_candles(weekly_series)
        bottom.tickValues(0.0, 1.0, 400.0)

        for idx, bar in enumerate(weekly_bars):
            expected = daily_bar_date(bar.timestamp, hours)
            assert bottom.format_crosshair_time(float(idx)) == expected.isoformat()
            assert bottom.tickStrings([float(idx)], 1.0, 1.0) == [f"{expected.strftime('%b')} {expected.day}"]


_JULY_BAR_START = datetime(2026, 7, 15, 13, 30, tzinfo=UTC)
_JULY_NOW = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)


class _JulyIntradayProvider(DataProvider):
    def native_timeframes(self) -> list[Timeframe]:
        return [Timeframe.MIN15, Timeframe.DAILY]

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe == Timeframe.DAILY:
            bars = [
                Bar(datetime(2026, 7, 14, tzinfo=UTC), 100.0, 102.0, 99.0, 101.0, 10_000),
                Bar(datetime(2026, 7, 15, tzinfo=UTC), 101.0, 103.0, 100.0, 102.0, 10_000),
            ]
            return [bar for bar in bars if start <= bar.timestamp <= end]
        bars = [
            Bar(
                _JULY_BAR_START + timedelta(minutes=15 * i),
                100.0 + i * 0.25,
                101.0 + i * 0.25,
                99.5 + i * 0.25,
                100.5 + i * 0.25,
                1_000 + i,
            )
            for i in range(6)
        ]
        return [bar for bar in bars if start <= bar.timestamp <= end]


def _set_chart_time_via_dialog(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    choice: str,
    *,
    accepted: bool = True,
) -> tuple[list[str], str]:
    items: list[str] = []
    initial: list[str] = []

    def run(dialog: ApplicationSettingsDialog) -> int:
        combo = dialog.findChild(QComboBox, "chartTime")
        assert combo is not None
        items.extend(combo.itemText(i) for i in range(combo.count()))
        initial.append(combo.currentText())
        combo.setCurrentText(choice)
        if accepted:
            dialog.accept()
            return int(QDialog.DialogCode.Accepted)
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(ApplicationSettingsDialog, "exec", run)
    window._on_application_settings()
    return items, initial[0]


def _visible_bottom_axis(window: MainWindow) -> TimeAxisItem:
    bottom = window._single_pane._chart._volume_panel.ax.getAxis("bottom")
    assert isinstance(bottom, TimeAxisItem)
    return bottom


def _first_bar_labels(window: MainWindow) -> tuple[str, str]:
    bottom = _visible_bottom_axis(window)
    bottom.tickValues(0.0, 5.0, 400.0)
    tick = bottom.tickStrings([0.0], 1.0, 1.0)[0]
    crosshair = window._single_pane._chart._price_panel.ax.crosshair
    crosshair_text = crosshair.xtext.toPlainText().strip()
    return tick, crosshair_text


def test_chart_time_setting_defaults_to_local_and_persists(tmp_path: Path) -> None:
    db_path = str(tmp_path / "chart_time.db")
    with Cache(db_path, registry=startup_registry()) as cache:
        assert cache.get_chart_time() == "Local"
        cache.set_chart_time("Market")
        assert cache.get_chart_time() == "Market"
    with Cache(db_path, registry=startup_registry()) as cache:
        assert cache.get_chart_time() == "Market"
        cache.set_chart_time("Local")
        assert cache.get_chart_time() == "Local"


def test_chart_time_dialog_and_symbol_switching_through_main_window(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _JulyIntradayProvider()
    db_path = tmp_path / "chart_time_window.db"
    window = _window(qtbot, db_path, monkeypatch, provider)
    monkeypatch.setattr(_FixedDateTime, "frozen", _JULY_NOW)

    with _local_timezone("America/Chicago"):
        window._single_pane._state.timeframe = Timeframe.MIN15
        window._on_symbol_changed("SPY")
        _settled(qtbot, window)

        crosshair = window._single_pane._chart._price_panel.ax.crosshair
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _first_bar_labels(window) == ("08:30", "2026-07-15 08:30")

        # Cancel leaves setting and labels unchanged.
        items, initial = _set_chart_time_via_dialog(
            window, monkeypatch, "Market", accepted=False,
        )
        assert items == ["Local", "Market"]
        assert initial == "Local"
        assert window._cache.get_chart_time() == "Local"
        assert _first_bar_labels(window) == ("08:30", "2026-07-15 08:30")

        _set_chart_time_via_dialog(window, monkeypatch, "Market", accepted=True)
        _settled(qtbot, window)
        assert window._cache.get_chart_time() == "Market"
        assert _first_bar_labels(window) == ("09:30", "2026-07-15 09:30")

        window._on_symbol_changed("BTC-USD")
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _first_bar_labels(window) == ("13:30", "2026-07-15 13:30")

        window._on_symbol_changed("^TNX")
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _first_bar_labels(window) == ("09:30", "2026-07-15 09:30")

        _set_chart_time_via_dialog(window, monkeypatch, "Local", accepted=True)
        _settled(qtbot, window)
        assert _first_bar_labels(window) == ("08:30", "2026-07-15 08:30")

        window._on_timeframe_changed(Timeframe.DAILY)
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _first_bar_labels(window) == ("Jul 14", "2026-07-14")
        _set_chart_time_via_dialog(window, monkeypatch, "Market", accepted=True)
        _settled(qtbot, window)
        assert _first_bar_labels(window) == ("Jul 14", "2026-07-14")

    # A new MainWindow starts with the persisted Market setting.
    reopened = _window(qtbot, db_path, monkeypatch, _JulyIntradayProvider())
    monkeypatch.setattr(_FixedDateTime, "frozen", _JULY_NOW)
    with _local_timezone("America/Chicago"):
        reopened._single_pane._state.timeframe = Timeframe.MIN15
        reopened._on_symbol_changed("SPY")
        _settled(qtbot, reopened)
        reopened._single_pane._chart._price_panel.ax.crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _first_bar_labels(reopened) == ("09:30", "2026-07-15 09:30")

