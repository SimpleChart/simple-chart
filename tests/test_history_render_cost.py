"""
Characterization tests pinning render and indicator outputs across history loads.
"""

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

import indicators.pivot_points as pivot_module
from chart._items import CandlestickItem, VolumeItem
from chart.axis_format import TimeAxisItem
from chart.window import ChartWidget
from indicators.ema import EMAIndicator
from indicators.sma import SMAIndicator
from app.state import ChartExtensionState
from data.models import Bar, OHLCVSeries, Timeframe
from test_basis_change import (  # noqa: F401  (fixture)
    _SYMBOL,
    _AdjustedSource,
    _seed_old_basis_5m,
    _window,
)

ET = ZoneInfo("America/New_York")


def _intraday(days: list[date]) -> list[Bar]:
    bars: list[Bar] = []
    for day in days:
        session_open = datetime.combine(day, time(9, 30), tzinfo=ET)
        for slot in range(78):
            price = 100.0 + len(bars) * 0.01
            bars.append(
                Bar(
                    (session_open + timedelta(minutes=5 * slot)).astimezone(timezone.utc),
                    price,
                    price + 1.0,
                    price - 1.0,
                    price + 0.5,
                    1000 + slot,
                    price + 0.25,
                )
            )
    return bars


def _daily(days: list[date]) -> list[Bar]:
    return [
        Bar(
            datetime.combine(day, time(0), tzinfo=ET).astimezone(timezone.utc),
            50.0 + index,
            52.0 + index,
            49.0 + index,
            51.0 + index,
            10_000 + index,
        )
        for index, day in enumerate(days)
    ]


def _weekdays(first: date, count: int) -> list[date]:
    days: list[date] = []
    day = first
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _expected_timestamps_ms(series: OHLCVSeries) -> np.ndarray:
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    stamps: list[int] = []
    for bar in series.bars:
        stamp = bar.timestamp.astimezone(timezone.utc)
        if series.timeframe in (Timeframe.DAILY, Timeframe.WEEKLY):
            stamp = datetime(stamp.year, stamp.month, stamp.day, 12, 0, tzinfo=timezone.utc)
        stamps.append(int((stamp - epoch).total_seconds() * 1000))
    return np.array(stamps, dtype=np.int64)


def _chart(qtbot: QtBot) -> ChartWidget:
    widget = ChartWidget(
        on_toggle=lambda _key: None,
        on_configure=lambda _key: None,
        on_remove=lambda _key: None,
        on_add=lambda: None,
        on_drawing_tool=lambda _name: None,
        drawing_tools=[],
    )
    qtbot.addWidget(widget)
    return widget


def _assert_plot_arrays(qtbot: QtBot, series: OHLCVSeries) -> None:
    widget = _chart(qtbot)
    pm = widget.plot_manager
    pm.draw_candles(series)
    pm.draw_volume(series)

    candles = pm._candle_plot
    volume = pm._volume_plot
    bottom = pm._volume_panel.ax.getAxis("bottom")
    assert isinstance(candles, CandlestickItem)
    assert isinstance(volume, VolumeItem)
    assert isinstance(bottom, TimeAxisItem)

    expected_ts = _expected_timestamps_ms(series)
    np.testing.assert_array_equal(bottom._timestamps_ms, expected_ts)
    assert pm._bar_timestamps_ns is not None
    np.testing.assert_array_equal(pm._bar_timestamps_ns, expected_ts * 1_000_000)
    np.testing.assert_array_equal(candles._opens, [bar.open for bar in series.bars])
    np.testing.assert_array_equal(candles._highs, [bar.high for bar in series.bars])
    np.testing.assert_array_equal(candles._lows, [bar.low for bar in series.bars])
    np.testing.assert_array_equal(candles._closes, [bar.close for bar in series.bars])
    np.testing.assert_array_equal(volume._opens, [bar.open for bar in series.bars])
    np.testing.assert_array_equal(volume._closes, [bar.close for bar in series.bars])
    np.testing.assert_array_equal(volume._volumes, [bar.volume for bar in series.bars])


def test_intraday_plot_frames_are_unchanged(qtbot: QtBot) -> None:
    _assert_plot_arrays(
        qtbot,
        OHLCVSeries("X", Timeframe.MIN5, _intraday(_weekdays(date(2026, 3, 5), 4))),
    )


def test_daily_and_weekly_plot_frames_are_unchanged(qtbot: QtBot) -> None:
    # Includes days either side of a daylight-saving change and before 1970.
    days = [date(1962, 1, 2), date(1969, 12, 31)] + _weekdays(date(2026, 3, 5), 6)
    _assert_plot_arrays(qtbot, OHLCVSeries("X", Timeframe.DAILY, _daily(days)))
    mondays = [day for day in _weekdays(date(2025, 12, 29), 40) if day.weekday() == 0]
    _assert_plot_arrays(qtbot, OHLCVSeries("X", Timeframe.WEEKLY, _daily(mondays)))


def test_empty_plot_frames(qtbot: QtBot) -> None:
    widget = _chart(qtbot)
    pm = widget.plot_manager
    series = OHLCVSeries("X", Timeframe.MIN5, [])
    pm.draw_candles(series)
    pm.draw_volume(series)

    candles = pm._candle_plot
    volume = pm._volume_plot
    bottom = pm._volume_panel.ax.getAxis("bottom")
    assert isinstance(candles, CandlestickItem)
    assert isinstance(volume, VolumeItem)
    assert isinstance(bottom, TimeAxisItem)
    assert bottom._timestamps_ms.size == 0 and bottom._timestamps_ms.dtype == np.int64
    assert pm._bar_timestamps_ns is not None and pm._bar_timestamps_ns.size == 0
    assert candles._opens.size == 0 and candles._closes.size == 0
    assert candles._highs.size == 0 and candles._lows.size == 0
    assert volume._opens.size == 0 and volume._closes.size == 0
    assert volume._volumes.size == 0 and volume._volumes.dtype == np.float64


def test_moving_averages_use_the_daily_window_for_every_intraday_bar() -> None:
    days = _weekdays(date(2026, 1, 5), 6)
    daily = _daily(days[:-1])
    intraday = OHLCVSeries("X", Timeframe.MIN5, _intraday(days[-1:]))
    for indicator in (SMAIndicator(), EMAIndicator()):
        params = {"days": 5, "_daily_bars": daily, "smooth_intraday": False}
        key = f"{indicator.name()}_5"
        expected = [
            indicator.compute(OHLCVSeries("X", Timeframe.DAILY, [*daily, bar]), params)[key][-1]
            for bar in intraday.bars
        ]
        values = indicator.compute(intraday, params)[key]

        np.testing.assert_allclose(values, expected, rtol=1e-13)


def test_pivot_session_ranges_are_unchanged() -> None:
    days = _weekdays(date(2026, 3, 2), 8)
    intraday = OHLCVSeries("X", Timeframe.MIN5, _intraday(days))
    daily = OHLCVSeries("X", Timeframe.DAILY, _daily(days))
    sessions = set(days[-3:])
    first_session = len(days) - len(sessions)

    intraday_ranges = pivot_module._session_ranges(intraday, daily.bars, first_session)
    daily_ranges = pivot_module._session_ranges(daily, daily.bars, first_session)

    assert {
        day: (segment.x_start, segment.x_end, segment.label_index)
        for day, segment in intraday_ranges.items()
    } == {
        day: (float(78 * index), float(78 * index + 78), 78 * index)
        for index, day in enumerate(days)
        if day in sessions
    }
    assert {
        day: (segment.x_start, segment.x_end, segment.label_index)
        for day, segment in daily_ranges.items()
    } == {
        day: (index - 0.45, index + 0.45, index)
        for index, day in enumerate(days)
        if day in sessions
    }


def test_tool_series_timestamps_are_unchanged() -> None:
    from tools._polyline.record import PolylineRecord
    from tools.fib_retracement import FibonacciRetracementIndicator
    from tools.fib_retracement.models import FibRetracementRecord
    from tools.poly_line import PolyLineTool
    from tools.vertical_line import VerticalLineIndicator
    from tools.vertical_line.models import VerticalLineRecord

    series = OHLCVSeries("X", Timeframe.MIN5, _intraday(_weekdays(date(2026, 3, 5), 2)))
    expected = [int(bar.timestamp.timestamp() * 1000) for bar in series.bars]
    start = 5
    mid = len(expected) // 2
    end = len(expected) - 5

    vline_render = VerticalLineIndicator().render(
        series,
        {
            "lines": [
                VerticalLineRecord(
                    symbol="X",
                    timestamp_ms=expected[mid],
                    timeframe=Timeframe.MIN5.value,
                ),
            ],
        },
    )
    assert [line.x_index for line in vline_render.vertical_lines] == [float(mid)]

    poly_render = PolyLineTool().render(
        series,
        {
            "drawings": [
                PolylineRecord(
                    symbol="X",
                    timeframe=Timeframe.MIN5.value,
                    vertices=(
                        (expected[start], 100.0),
                        (expected[mid], 101.0),
                        (expected[end], 102.0),
                    ),
                ),
            ],
        },
    )
    assert [line.points for line in poly_render.polylines] == [
        ((float(start), 100.0), (float(mid), 101.0), (float(end), 102.0)),
    ]

    fib_render = FibonacciRetracementIndicator().render(
        series,
        {
            "drawings": [
                FibRetracementRecord(
                    symbol="X",
                    timeframe=Timeframe.MIN5.value,
                    start_timestamp_ms=expected[start],
                    end_timestamp_ms=expected[end],
                    direction="up",
                ),
            ],
        },
    )
    assert fib_render.segments
    assert {seg.x_start for seg in fib_render.segments} == {float(start)}
    handle_xs = {m.text: m.x_index for m in fib_render.markers if m.text in ("S", "E")}
    assert handle_xs == {"S": start, "E": end}


def test_a_redraw_before_any_series_is_shown_waits_for_the_load(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # HS-1: Add Extension during the first load used to read the cache on the
    # UI thread and draw indicator lines with no candles.
    db_path = tmp_path / "test.db"
    _seed_old_basis_5m(db_path)
    window = _window(qtbot, db_path, monkeypatch, _AdjustedSource(None))
    window._single_pane._state.symbol = _SYMBOL
    window._single_pane._state.timeframe = Timeframe.MIN5
    window._single_pane._state.extensions.append(
        ChartExtensionState(name="sma", params={"days": 5})
    )
    reads: list[object] = []
    production_get_bars = window._cache.get_bars

    def get_bars(*args: Any) -> list[Bar]:
        reads.append(args)
        return production_get_bars(*args)

    monkeypatch.setattr(window._cache, "get_bars", get_bars)

    window._single_pane._reload_extensions(draw_bars=False)

    assert reads == []
    assert window._single_pane._current_series is None
    assert window._single_pane._chart.plot_manager.active_series_keys() == []
