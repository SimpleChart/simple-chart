from datetime import date, datetime, time, timedelta, timezone
from math import atan2, degrees
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.extension_runtime import ChartExtensionRuntime
from app.extension_store import AppChartExtensionStoreContext, ChartExtensionStore
from app.state import State
from data.cache import Cache
from data.models import Bar, OHLCVSeries, Timeframe
import tools.trend_line  # noqa: F401
from tools.trend_line import TrendLineTool
from tools.trend_line.measure import measurement_text
from tools.trend_line.session_store import TrendLineStore
from simplechart.api import ChartExtensionAddMode, ChoiceParam, FloatParam, series_arrays
from provider_support import startup_registry


def test_trend_line_declares_toolbar_and_icon() -> None:
    tool = TrendLineTool()
    assert tool.add_mode() == ChartExtensionAddMode.TOOLBAR
    assert tool.toolbar_icon() is not None


def test_preview_draws_diagonal_to_cursor() -> None:
    tool = TrendLineTool()
    series = _series()
    start = tool.start_drawing(series, tool.default_params(), _event(1, 100.0))
    assert start.session is not None

    render = tool.preview_drawing(series, start.session, _event(3, 111.0))

    assert render is not None
    assert len(render.polylines) == 1
    assert render.polylines[0].points == ((1.0, 100.0), (3.0, 111.0))
    assert render.polylines[0].reference is True
    # One handle for the single placed vertex (the live cursor has none) and
    # the measurement box.
    assert [m.key for m in render.markers] == [
        "trend_line_preview__vtx0", "trend_line_preview__measure",
    ]
    box = render.markers[1]
    assert (box.x_index, box.y_value) == (1.0, 100.0)
    assert box.fill_color is not None
    assert box.text == "2 days\n2 bars\n+11.00\n+11.00%"


def test_measurement_matches_daily_screenshot_across_dst() -> None:
    # Ten daily bars from Mon Mar 2 to Mon Mar 16 2026. The stamps are Eastern
    # midnight in UTC, so DST makes the span 13d 23h; it still reads 14 days.
    series = _dst_daily_series()
    timestamps = series_arrays(series).timestamps_ms
    first = (int(timestamps[0]), 314.40)
    second = (int(timestamps[10]), 377.31)

    # 10 bars over 100 px and 62.91 over 100 px: a 45 degree rise on screen.
    text = measurement_text(series, timestamps, first, second, 0.1, 0.6291)

    assert text == "14 days\n10 bars\n+62.91\n+20.01%\n∠45.00°"


def test_measurement_matches_intraday_screenshot() -> None:
    # Tue Dec 1 13:15 ET to Tue Dec 8 09:35 ET 2026 on 5m bars: 6d 20h apart,
    # 33 + 4 x 78 + 1 bars.
    series = _five_minute_series(date(2026, 12, 1), date(2026, 12, 8))
    timestamps = series_arrays(series).timestamps_ms
    first = (_et_ms(2026, 12, 1, 13, 15), 297.66)
    second = (_et_ms(2026, 12, 8, 9, 35), 283.64)

    text = measurement_text(series, timestamps, first, second, 0.0, 0.0)

    assert text == "6 days\n346 bars\n-14.02\n-4.71%"


def test_measurement_right_to_left_rising_line() -> None:
    series = _dst_daily_series()
    timestamps = series_arrays(series).timestamps_ms
    first = (int(timestamps[10]), 100.0)
    second = (int(timestamps[0]), 110.0)

    text = measurement_text(series, timestamps, first, second, 0.1, 0.1)

    assert text == "-14 days\n-10 bars\n+10.00\n+10.00%\n∠135.00°"


def test_measurement_singular_and_guarded_lines() -> None:
    series = _dst_daily_series()
    timestamps = series_arrays(series).timestamps_ms
    one_apart = (int(timestamps[1]), 1.0)

    assert measurement_text(series, timestamps, (int(timestamps[0]), 0.0), one_apart, 0.0, 0.0) == (
        "1 day\n1 bar\n+1.00"
    )


def test_preview_counts_bars_from_the_snapped_cursor() -> None:
    tool = TrendLineTool()
    series = _series()
    start = tool.start_drawing(series, tool.default_params(), _event(1, 100.0))
    assert start.session is not None
    cursor = _event(3, 111.0)
    cursor.x = 3.4
    cursor.pixel_size_x = 0.1
    cursor.pixel_size_y = 0.5

    render = tool.preview_drawing(series, start.session, cursor)

    assert render is not None
    # The line follows the raw cursor; the box describes the snapped bar 3.
    assert render.polylines[0].points[-1] == (3.4, 111.0)
    snapped_angle = degrees(atan2(11.0 / 0.5, 2.0 / 0.1))
    assert render.markers[-1].text == (
        f"2 days\n2 bars\n+11.00\n+11.00%\n∠{snapped_angle:.2f}°"
    )
    # The cursor point never enters the drawing session.
    assert len(start.session.working_params["vertices"]) == 1


def test_preview_measures_a_projected_cursor() -> None:
    tool = TrendLineTool()
    series = _series()
    start = tool.start_drawing(series, tool.default_params(), _event(1, 100.0))
    assert start.session is not None
    cursor = _event(7, 120.0)
    cursor.timestamp_ms = None  # past the last bar (index 4)

    render = tool.preview_drawing(series, start.session, cursor)

    assert render is not None
    assert render.markers[-1].text.startswith("6 days\n6 bars\n")


def test_drag_shows_measurement_but_committed_render_does_not(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        runtime.advance_drawing(series, start.session, runtime.chart_event(series, 2.0, 110.0))
        committed = runtime.render_all(series)[0].render

        assert runtime.begin_drag(series, runtime.chart_event(series, 2.0, 110.0))
        vertex_pass = runtime.drag_to(series, runtime.chart_event(series, 3.0, 120.0))
        runtime.cancel_drag()

        grab = runtime.chart_event(series, 1.0, 105.0, pixel_size_x=0.05, pixel_size_y=0.2)
        assert runtime.begin_drag(series, grab)
        runtime.drag_to(series, grab)
        body_pass = runtime.drag_to(
            series, runtime.chart_event(series, 2.0, 110.0, pixel_size_x=0.05, pixel_size_y=0.2),
        )
        runtime.cancel_drag()

    assert not any(m.key.endswith("__measure") for m in committed.markers)
    assert vertex_pass is not None and body_pass is not None
    vertex_box = vertex_pass.render.markers[-1]
    assert vertex_box.key == "trend_line_-1__measure"
    assert vertex_box.text == "3 days\n3 bars\n+20.00\n+20.00%"
    body_box = body_pass.render.markers[-1]
    assert body_box.key == "trend_line_-1__measure"
    assert (body_box.x_index, body_box.y_value) == (1.0, 105.0)
    assert body_box.text.endswith("∠"
        f"{degrees(atan2(10.0 / 0.2, 2.0 / 0.05)):.2f}°")


def test_second_click_commits_and_deactivates(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 1.0, 100.0))
        assert start.session is not None
        result = runtime.advance_drawing(series, start.session, runtime.chart_event(series, 3.0, 111.0))
        render = runtime.render_all(series)[0].render

    assert result.done
    assert result.deactivate_tool
    assert len(render.polylines) == 1
    assert render.polylines[0].points == ((1.0, 100.0), (3.0, 111.0))


def test_vertex_drag_moves_only_that_endpoint(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 1.0, 100.0))
        assert start.session is not None
        runtime.advance_drawing(series, start.session, runtime.chart_event(series, 3.0, 111.0))
        runtime.render_all(series)

        # Grab the end vertex (bar 3, price 111) and drag it to bar 4, price 90.
        hit = runtime.drawing_hit_test(series, runtime.chart_event(series, 3.0, 111.0))
        assert hit is not None
        assert hit.handle_key == "trend_line_-1__vtx1"
        assert runtime.begin_drag(series, runtime.chart_event(series, 3.0, 111.0))
        runtime.drag_to(series, runtime.chart_event(series, 4.0, 90.0))
        runtime.finish_drag(series, runtime.chart_event(series, 4.0, 90.0))
        render = runtime.render_all(series)[0].render

    assert render.polylines[0].points == ((1.0, 100.0), (4.0, 90.0))


def test_body_drag_translates_whole_line(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        runtime.advance_drawing(series, start.session, runtime.chart_event(series, 2.0, 110.0))
        runtime.render_all(series)

        # Grab the body midpoint and drag +1 bar / +5 price. Realistic pixel
        # sizes keep the midpoint clear of the endpoint handles (as on screen).
        grab = runtime.chart_event(series, 1.0, 105.0, pixel_size_x=0.05, pixel_size_y=0.2)
        hit = runtime.drawing_hit_test(series, grab)
        assert hit is not None
        assert hit.handle_key == "trend_line_-1__body"
        assert runtime.begin_drag(series, grab)
        # The app feeds the grab point as the first drag_to, then the destination.
        runtime.drag_to(series, runtime.chart_event(series, 1.0, 105.0))
        runtime.drag_to(series, runtime.chart_event(series, 2.0, 110.0))
        runtime.finish_drag(series, runtime.chart_event(series, 2.0, 110.0))
        render = runtime.render_all(series)[0].render

    assert render.polylines[0].points == ((1.0, 105.0), (3.0, 115.0))


def test_line_projects_past_last_bar(tmp_path: Path) -> None:
    # The chart has 5 bars (indices 0-4). Ending the line at x=6.0 places the
    # second vertex two bars into the empty future space; it must stay there and
    # not snap back onto the last bar.
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 1.0, 100.0))
        assert start.session is not None
        result = runtime.advance_drawing(series, start.session, runtime.chart_event(series, 6.0, 120.0))
        render = runtime.render_all(series)[0].render

    assert result.done
    assert render.polylines[0].points == ((1.0, 100.0), (6.0, 120.0))
    # The end-vertex handle marker tracks the projected point too.
    assert any(m.x_index == 6.0 for m in render.markers)


def test_body_drag_into_future(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        runtime.advance_drawing(series, start.session, runtime.chart_event(series, 2.0, 110.0))
        runtime.render_all(series)

        grab = runtime.chart_event(series, 1.0, 105.0, pixel_size_x=0.05, pixel_size_y=0.2)
        hit = runtime.drawing_hit_test(series, grab)
        assert hit is not None and hit.handle_key == "trend_line_-1__body"
        assert runtime.begin_drag(series, grab)
        # Grab point first, then translate +4 bars so both vertices land past
        # the last bar (index 4).
        runtime.drag_to(series, runtime.chart_event(series, 1.0, 105.0))
        runtime.drag_to(series, runtime.chart_event(series, 5.0, 105.0))
        runtime.finish_drag(series, runtime.chart_event(series, 5.0, 105.0))
        render = runtime.render_all(series)[0].render

    assert render.polylines[0].points == ((4.0, 100.0), (6.0, 110.0))


def test_configure_and_remove(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = TrendLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("trend_line", series, runtime.chart_event(series, 1.0, 100.0))
        assert start.session is not None
        runtime.advance_drawing(series, start.session, runtime.chart_event(series, 3.0, 111.0))
        runtime.render_all(series)

        request = runtime.config_request("trend_line_-1")
        assert request is not None
        assert request.params["persist_across_timeframes"] is False
        assert request.params["persist_across_sessions"] is False
        assert isinstance(request.params["age_off_days"], FloatParam)
        edited = dict(request.params)
        edited["color"] = "#ff0000"
        edited["line_width"] = 2.0
        edited["line_style"] = ChoiceParam("dash", ["solid", "dash", "dot", "dash_dot"])
        runtime.apply_config("trend_line_-1", edited)
        configured = runtime.render_all(series)[0].render
        assert configured.polylines[0].color == "#ff0000"
        assert configured.polylines[0].line_width == 2.0
        assert configured.polylines[0].line_style == "dash"

        # Default persist_across_timeframes False -> hidden on other timeframes.
        state.timeframe = Timeframe.MIN5
        intraday = runtime.render_all(_intraday_series(series.bars[1].timestamp))
        assert intraday == [] or intraday[0].render.polylines == []

        # Back on the creation timeframe it returns, and can be removed.
        state.timeframe = Timeframe.DAILY
        restored = runtime.render_all(series)
        assert len(restored) == 1
        assert restored[0].render.polylines[0].key == "trend_line_-1"
        removal = runtime.remove("trend_line_-1")
        assert runtime.render_all(series) == []

    assert removal is not None
    assert state.get_extension("trend_line") is None


def _series() -> OHLCVSeries:
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    bars = [
        Bar(start + timedelta(days=i), 100.0 + i, 105.0 + i, 95.0 + i, 100.0 + i, 1_000)
        for i in range(5)
    ]
    return OHLCVSeries(symbol="SPY", timeframe=Timeframe.DAILY, bars=bars)


def _dst_daily_series() -> OHLCVSeries:
    eastern = ZoneInfo("America/New_York")
    days = [date(2026, 3, 2) + timedelta(days=i) for i in range(15)]
    bars = [
        Bar(datetime.combine(day, time(), eastern), 100.0, 101.0, 99.0, 100.0, 1_000)
        for day in days if day.weekday() < 5
    ]
    return OHLCVSeries(symbol="SPY", timeframe=Timeframe.DAILY, bars=bars)


def _five_minute_series(first: date, last: date) -> OHLCVSeries:
    eastern = ZoneInfo("America/New_York")
    bars: list[Bar] = []
    day = first
    while day <= last:
        if day.weekday() < 5:
            open_ = datetime.combine(day, time(9, 30), eastern)
            bars.extend(
                Bar(open_ + timedelta(minutes=5 * i), 100.0, 101.0, 99.0, 100.0, 1_000)
                for i in range(78)
            )
        day += timedelta(days=1)
    return OHLCVSeries(symbol="SPY", timeframe=Timeframe.MIN5, bars=bars)


def _et_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    stamp = datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("America/New_York"))
    return int(stamp.timestamp() * 1000)


def _intraday_series(day_start: datetime) -> OHLCVSeries:
    return OHLCVSeries(
        symbol="SPY",
        timeframe=Timeframe.MIN5,
        bars=[
            Bar(day_start + timedelta(minutes=5 * i), 100.0, 101.0, 99.0, 100.0, 1_000)
            for i in range(3)
        ],
    )


def _event(index: int, y: float) -> Any:
    ts = int((datetime(2026, 1, 2, tzinfo=timezone.utc) + timedelta(days=index)).timestamp() * 1000)
    return type("Event", (), {
        "x": float(index),
        "y": y,
        "bar_index": index,
        "timestamp_ms": ts,
        "button": "left",
        "pixel_size_x": 0.0,
        "pixel_size_y": 0.0,
    })()


def _runtime(state: State, cache: Cache, store: TrendLineStore) -> ChartExtensionRuntime:
    return ChartExtensionRuntime(
        state,
        cache,
        ChartExtensionStore(state, cache, [store]),
        lookback_days=600,
    )
