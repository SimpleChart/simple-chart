from __future__ import annotations

import os
import time as time_module
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QPainter, QPicture
from PyQt6.QtWidgets import QApplication, QComboBox, QDialog
from pytestqt.qtbot import QtBot

from app.application_settings import ApplicationSettingsDialog
from app.controller import MainWindow
from chart.axis_format import TimeAxisItem
from chart.window import ChartWidget
from data.cache import Cache
from data.models import Bar, OHLCVSeries, Timeframe
from data.provider.base import DataProvider
from data.session import daily_bar_date
from data.trading_hours import US_EQUITY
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


@pytest.fixture
def time_chart(qtbot: QtBot) -> ChartWidget:
    chart = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(chart)
    return chart


def _bottom_axis(chart: ChartWidget) -> TimeAxisItem:
    axis = chart._volume_panel.ax.getAxis("bottom")
    assert isinstance(axis, TimeAxisItem)
    return axis


def _tick_labels(
    axis: TimeAxisItem, left: float, right: float, width: float,
) -> list[dict[float, str]]:
    return [
        dict(zip(values, axis.tickStrings(values, 1.0, spacing), strict=True))
        for spacing, values in axis.tickValues(left, right, width)
    ]


def _bars_from(start: datetime, minutes: int, count: int) -> list[Bar]:
    return [
        Bar((start + timedelta(minutes=minutes * i)).astimezone(UTC), 100, 101, 99, 100, 1000)
        for i in range(count)
    ]


def _stock_session(day: date, minutes: int, count: int) -> list[Bar]:
    return _bars_from(datetime.combine(day, US_EQUITY.open, US_EQUITY.timezone), minutes, count)


def _calendar_bars(start: date, stop: date, timeframe: Timeframe) -> list[Bar]:
    days = (start + timedelta(days=i) for i in range((stop - start).days))
    return [
        Bar(datetime.combine(day, time(12), UTC), 100, 101, 99, 100, 1000)
        for day in days
        if (day.weekday() == 0 if timeframe == Timeframe.WEEKLY else day.weekday() < 5)
    ]


@pytest.mark.parametrize("timeframe", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_calendar_axis_labels_months_once_at_their_first_bar(
    time_chart: ChartWidget, timeframe: Timeframe,
) -> None:
    bars = _calendar_bars(date(2025, 9, 29), date(2026, 1, 30), timeframe)
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", timeframe, bars))
    axis = _bottom_axis(time_chart)
    levels = _tick_labels(axis, 0, len(bars) + 10, (len(bars) + 10) * 14)
    assert levels[0] == {
        next(i for i, bar in enumerate(bars) if bar.timestamp.month == month): label
        for month, label in [(10, "Oct"), (11, "Nov"), (12, "Dec"), (1, "2026")]
    }
    if timeframe == Timeframe.WEEKLY:
        assert len(levels) == 1
    assert all(0 <= x < len(bars) for level in levels for x in level)


@pytest.mark.parametrize("timeframe", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_calendar_axis_uses_month_and_year_grids_when_zoomed_out(
    time_chart: ChartWidget, timeframe: Timeframe,
) -> None:
    bars = _calendar_bars(date(1965, 1, 1), date(2026, 1, 1), timeframe)
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", timeframe, bars))
    axis = _bottom_axis(time_chart)
    month_starts = {
        i: bar.timestamp
        for i, bar in enumerate(bars[1:], 1)
        if bar.timestamp.month != bars[i - 1].timestamp.month
    }
    left = next(i for i, day in month_starts.items() if day.date() >= date(2024, 2, 1))
    assert _tick_labels(axis, left, len(bars), 23 * 16) == [{
        i: (f"{day.year}" if day.month == 1 else day.strftime("%b")) if day.month % 3 == 1 else ""
        for i, day in month_starts.items() if i >= left
    }]
    for months, pixels_per_month in (
        (1, 56), (2, 25), (3, 16), (6, 9), (12, 4.8), (24, 2.5), (60, 1), (120, 0.5), (240, 0.24),
    ):
        levels = _tick_labels(axis, 0, len(bars), 61 * 12 * pixels_per_month)
        assert len(levels) == 1
        labels = levels[0]
        assert {i: label for i, label in labels.items() if label} == {
            i: str(day.year) if day.month == 1 else day.strftime("%b")
            for i, day in month_starts.items()
            if (day.year * 12 + day.month - 1) % months == 0
        }
        if pixels_per_month < 5:
            assert all(labels.values())


def test_daily_axis_shows_days_then_weeks_and_omits_crowded_days(time_chart: ChartWidget) -> None:
    bars = _calendar_bars(date(2025, 12, 22), date(2026, 1, 13), Timeframe.DAILY)
    bars = [bar for bar in bars if bar.timestamp.date() not in (date(2025, 12, 29), date(2026, 1, 1))]
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.DAILY, bars))
    axis = _bottom_axis(time_chart)
    january = next(i for i, bar in enumerate(bars) if bar.timestamp.month == 1)
    assert _tick_labels(axis, 0, len(bars), len(bars) * 60) == [
        {january: "2026"},
        {i: bar.timestamp.strftime("%d") for i, bar in enumerate(bars) if i != january},
    ]
    assert _tick_labels(axis, 0, len(bars), len(bars) * 17) == [
        {january: "2026"}, {0: "22", 5: "30", 13: "12"},
    ]
    assert _tick_labels(axis, 0, len(bars), len(bars) * 3) == [{january: "2026"}]


@pytest.mark.parametrize("timeframe", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_calendar_axis_is_stable_under_panning_and_prepending(
    time_chart: ChartWidget, timeframe: Timeframe,
) -> None:
    start = date(2024, 10, 7)
    bars = _calendar_bars(start, date(2026, 3, 1), timeframe)
    older = _calendar_bars(date(2023, 5, 1), start, timeframe)
    manager = time_chart.plot_manager
    manager.draw_candles(OHLCVSeries("SPY", timeframe, bars))
    axis = _bottom_axis(time_chart)
    span = len(bars) // 2
    slide = span // 4

    def overlap(left: int, pixels_per_bar: float, shift: int = 0) -> dict[float, str]:
        return {
            x - shift: label
            for level in _tick_labels(axis, left + shift, left + shift + span, span * pixels_per_bar)
            for x, label in level.items()
            if label and slide <= x - shift <= span
        }

    for pixels_per_bar in (2, 14, 60):
        manager.draw_candles(OHLCVSeries("SPY", timeframe, bars))
        labels = overlap(0, pixels_per_bar)
        assert labels
        assert overlap(slide, pixels_per_bar) == labels
        manager.draw_candles(OHLCVSeries("SPY", timeframe, older + bars))
        assert overlap(slide, pixels_per_bar, len(older)) == labels


def test_time_axis_local_time_uses_each_timestamps_dst_offset(time_chart: ChartWidget) -> None:
    axis = _bottom_axis(time_chart)
    with _local_timezone("America/Chicago"):
        for month, label in ((1, "08:05"), (7, "09:05")):
            start = datetime(2026, month, 15, 14, 0, tzinfo=UTC) - timedelta(minutes=10)
            bars = _bars_from(start, 15, 2)
            time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN15, bars))
            assert _tick_labels(axis, 0, 1, 400)[1] == {1: label}
            assert axis.format_crosshair_time(1) == f"2026-{month:02d}-15 {label}"


def test_clock_hours_follow_a_dst_change_within_one_session(time_chart: ChartWidget) -> None:
    hours = YAHOO.trading_hours("BTC-USD")
    assert hours is not None
    # Lord Howe advances by 30 minutes at 15:30 UTC inside this UTC session.
    bars = _bars_from(datetime(2026, 10, 3, 14, 15, tzinfo=UTC), 30, 6)
    axis = _bottom_axis(time_chart)
    with _local_timezone("Australia/Lord_Howe"):
        time_chart.plot_manager.draw_candles(OHLCVSeries("BTC-USD", Timeframe.MIN30, bars, hours))
        assert _tick_labels(axis, -1, 6, 800) == [
            {0: "03"}, {1: "01:15", 3: "02:45", 4: "03:15"},
        ]
        time_chart.plot_manager.set_chart_time("Market")
        assert _tick_labels(axis, -1, 6, 800) == [
            {0: "03"}, {2: "15:15", 4: "16:15"},
        ]


@pytest.mark.parametrize(
    ("timeframe", "minutes", "count", "times"),
    [
        (Timeframe.MIN30, 30, 13, {1: "10:00", 3: "11:00", 5: "12:00", 7: "13:00",
                                 9: "14:00", 11: "15:00"}),
        (Timeframe.MIN65, 65, 6, {1: "10:35", 2: "11:40", 3: "12:45",
                                4: "13:50", 5: "14:55"}),
    ],
)
def test_session_opens_and_clock_hours(
    time_chart: ChartWidget, timeframe: Timeframe, minutes: int, count: int, times: dict[int, str],
) -> None:
    days = [date(2026, 10, 29), date(2026, 10, 30), date(2026, 11, 2), date(2026, 11, 3)]
    bars = [
        bar for day in days for bar in _stock_session(day, minutes, 1 if day == days[-1] else count)
    ]
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", timeframe, bars))
    axis = _bottom_axis(time_chart)
    assert _tick_labels(axis, -1, len(bars) + 1, 2400) == [
        {0: "29", count: "30", 2 * count: "Nov", 3 * count: "03"},
        {session * count + offset: label for session in range(3) for offset, label in times.items()},
    ]


def test_futures_sunday_open_is_labeled_as_monday(time_chart: ChartWidget) -> None:
    hours = YAHOO.trading_hours("ES=F")
    assert hours is not None
    sunday_open = datetime(2026, 11, 8, 18, tzinfo=hours.timezone)
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(
        OHLCVSeries("ES=F", Timeframe.MIN30, _bars_from(sunday_open, 30, 4), hours),
    )
    assert _tick_labels(_bottom_axis(time_chart), -1, 4, 800) == [{0: "09"}, {2: "19:00"}]


def test_time_label_too_close_to_the_session_open_is_omitted(time_chart: ChartWidget) -> None:
    bars = _stock_session(date(2026, 10, 29), 30, 13)
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN30, bars))
    assert _tick_labels(_bottom_axis(time_chart), 0, 13, 280) == [
        {0: "29"}, {3: "11:00", 5: "12:00", 7: "13:00", 9: "14:00", 11: "15:00"},
    ]


def test_five_minute_time_label_crowding_session_label_is_omitted(time_chart: ChartWidget) -> None:
    bars = _stock_session(date(2026, 11, 24), 5, 78)
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN5, bars))
    axis = _bottom_axis(time_chart)

    assert _tick_labels(axis, 0, len(bars), len(bars) * 5.3) == [
        {0: "24"}, {18: "11:00", 30: "12:00", 42: "13:00", 54: "14:00", 66: "15:00"},
    ]


def test_zoom_thins_labels_and_keeps_session_ticks_until_they_crowd(
    time_chart: ChartWidget,
) -> None:
    dates = [date(2026, 10, 19) + timedelta(days=i) for i in range(30)]
    bars = [bar for day in dates if day.weekday() < 5 for bar in _stock_session(day, 30, 13)]
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN30, bars))
    axis = _bottom_axis(time_chart)
    right = len(bars) + 20
    close = _tick_labels(axis, 0, right, 2400)
    assert close[1]
    assert all(close[0].values())

    zoomed_out = _tick_labels(axis, 0, right, 240)
    assert not any(zoomed_out[1:])
    days = zoomed_out[0]
    assert set(days) == set(range(0, len(bars), 13))
    assert "" in days.values()
    assert days[10 * 13] == "Nov"
    assert days[len(bars) - 13] == "17"

    far_out = _tick_labels(axis, 0, right, 25)
    assert far_out == [{len(bars) - 13: "17"}]


def test_zoom_uses_each_clock_hour_interval_before_hiding_times(time_chart: ChartWidget) -> None:
    hours = YAHOO.trading_hours("BTC-USD")
    assert hours is not None
    bars = _bars_from(datetime(2026, 11, 3, tzinfo=UTC), 30, 48)
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("BTC-USD", Timeframe.MIN30, bars, hours))
    axis = _bottom_axis(time_chart)
    hour_labels: list[list[str]] = []
    for width in range(1800, 19, -20):
        labels = _tick_labels(axis, -1, 48, width)
        times = list(labels[1].values()) if len(labels) > 1 else []
        if not hour_labels or times != hour_labels[-1]:
            hour_labels.append(times)

    assert hour_labels == [
        [f"{hour:02d}:00" for hour in range(interval, 24, interval)]
        for interval in (1, 2, 3, 4, 6, 12, 24)
    ]


@pytest.mark.parametrize("width", [300, 6500])
def test_labels_survive_panning_and_prepending_history(time_chart: ChartWidget, width: int) -> None:
    start = date(2026, 11, 2)
    dates = [start + timedelta(days=i) for i in range(35)]
    bars = [bar for day in dates if day.weekday() < 5 for bar in _stock_session(day, 30, 13)]
    time_chart.plot_manager.set_chart_time("Market")
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN30, bars))
    axis = _bottom_axis(time_chart)

    def overlap(left: float, right: float, shift: int = 0) -> dict[float, str]:
        return {
            x - shift: label
            for level in _tick_labels(axis, left, right, width)
            for x, label in level.items()
            if label and 85 <= x - shift <= 290
        }

    labels = overlap(30, 290)
    assert len(labels) > 3
    assert overlap(85, 345) == labels

    older = _stock_session(date(2026, 10, 30), 30, 5)
    time_chart.plot_manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN30, older + bars))
    assert overlap(85 + len(older), 345 + len(older), len(older)) == labels


@pytest.mark.parametrize("end_timeframe", [Timeframe.DAILY, Timeframe.WEEKLY])
def test_intraday_tick_draw_specs_and_timeframe_switch(
    time_chart: ChartWidget, qtbot: QtBot, end_timeframe: Timeframe, monkeypatch: pytest.MonkeyPatch,
) -> None:
    time_chart.resize(1750, 450)
    time_chart.show()
    qtbot.waitExposed(time_chart, timeout=5000)
    axis = _bottom_axis(time_chart)
    manager = time_chart.plot_manager
    dates = (date(2025, 12, 30), date(2026, 1, 6))
    end_series = OHLCVSeries(
        "SPY", end_timeframe, [_bars_from(datetime.combine(day, time(12), UTC), 1, 1)[0] for day in dates],
    )

    def draw_specs(left: float, right: float) -> tuple[list[tuple[float, float, int]], list[str]]:
        QApplication.processEvents()
        axis.setRange(left, right)
        picture = QPicture()
        painter = QPainter(picture)
        try:
            specs = axis.generateDrawSpecs(painter)
        finally:
            painter.end()
        assert specs is not None
        _, ticks, labels = specs
        assert all(end.x() == start.x() for _, start, end in ticks)
        return (
            [(end.y() - start.y(), pen.widthF(), pen.color().alpha()) for pen, start, end in ticks],
            [label for _, _, label in labels if label],
        )

    manager.draw_candles(end_series)
    end_specs = draw_specs(-1, 2)
    assert end_specs[1] == ["2026", "30"]
    end_height = axis.height()

    picture = QPicture()
    painter = QPainter(picture)
    fonts: dict[str, bool] = {}

    def draw_text(_rect: object, _flags: int, label: str) -> None:
        if label:
            fonts[label] = painter.font().bold()

    monkeypatch.setattr(painter, "drawText", draw_text)
    try:
        specs = axis.generateDrawSpecs(painter)
        assert specs is not None
        axis.drawPicture(painter, *specs)
    finally:
        painter.end()
    assert fonts == {"2026": True, "30": False}

    manager.set_chart_time("Market")
    days = (3, 4, 5, 6, 9, 10)
    bars = [bar for day in days for bar in _stock_session(date(2026, 11, day), 30, 7)]
    manager.draw_candles(OHLCVSeries("SPY", Timeframe.MIN30, bars))
    ticks, labels = draw_specs(-1, len(bars))
    assert labels == [*[f"{day:02d}" for day in days], *["10:00", "11:00", "12:00"] * len(days)]
    assert len(ticks) == len(labels)
    major, minor = ticks[0], ticks[len(days)]
    assert all(tick == major for tick in ticks[:len(days)])
    assert all(tick == minor for tick in ticks[len(days):])
    assert major[0] > minor[0] > 0
    assert major[1] > minor[1] > 0
    assert major[2] > minor[2]
    assert end_specs[0] == [major, minor]
    assert axis.height() == end_height

    manager.draw_candles(end_series)
    assert draw_specs(-1, 2) == end_specs
    assert axis.height() == end_height


def test_tokyo_daily_and_weekly_bars_match_daily_bar_date(time_chart: ChartWidget) -> None:
    tokyo = ZoneInfo("Asia/Tokyo")
    hours = YAHOO.trading_hours("7203.T")
    assert hours is not None
    chart = time_chart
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
            assert bottom.tickStrings([float(idx)], 1.0, 1.0) == [expected.strftime("%d")]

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
            assert bottom.tickStrings([float(idx)], 1.0, 1.0) == [expected.strftime("%d")]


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


def _axis_and_crosshair_labels(window: MainWindow) -> tuple[str, str]:
    bottom = _visible_bottom_axis(window)
    levels = _tick_labels(bottom, 0, 5, 400)
    x = 2.0 if window._single_pane._state.timeframe.is_intraday else 0.0
    tick = next(level[x] for level in levels if x in level)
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
        assert _axis_and_crosshair_labels(window) == ("09:00", "2026-07-15 08:30")

        # Cancel leaves setting and labels unchanged.
        items, initial = _set_chart_time_via_dialog(
            window, monkeypatch, "Market", accepted=False,
        )
        assert items == ["Local", "Market"]
        assert initial == "Local"
        assert window._cache.get_chart_time() == "Local"
        assert _axis_and_crosshair_labels(window) == ("09:00", "2026-07-15 08:30")

        _set_chart_time_via_dialog(window, monkeypatch, "Market", accepted=True)
        _settled(qtbot, window)
        assert window._cache.get_chart_time() == "Market"
        assert _axis_and_crosshair_labels(window) == ("10:00", "2026-07-15 09:30")

        window._on_symbol_changed("BTC-USD")
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _axis_and_crosshair_labels(window) == ("14:00", "2026-07-15 13:30")

        window._on_symbol_changed("^TNX")
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _axis_and_crosshair_labels(window) == ("10:00", "2026-07-15 09:30")

        _set_chart_time_via_dialog(window, monkeypatch, "Local", accepted=True)
        _settled(qtbot, window)
        assert _axis_and_crosshair_labels(window) == ("09:00", "2026-07-15 08:30")

        window._on_timeframe_changed(Timeframe.DAILY)
        _settled(qtbot, window)
        crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _axis_and_crosshair_labels(window) == ("14", "2026-07-14")
        _set_chart_time_via_dialog(window, monkeypatch, "Market", accepted=True)
        _settled(qtbot, window)
        assert _axis_and_crosshair_labels(window) == ("14", "2026-07-14")

    # A new MainWindow starts with the persisted Market setting.
    reopened = _window(qtbot, db_path, monkeypatch, _JulyIntradayProvider())
    monkeypatch.setattr(_FixedDateTime, "frozen", _JULY_NOW)
    with _local_timezone("America/Chicago"):
        reopened._single_pane._state.timeframe = Timeframe.MIN15
        reopened._on_symbol_changed("SPY")
        _settled(qtbot, reopened)
        reopened._single_pane._chart._price_panel.ax.crosshair.update(QPointF(0.0, 100.5), show_hline=True)
        assert _axis_and_crosshair_labels(reopened) == ("10:00", "2026-07-15 09:30")

