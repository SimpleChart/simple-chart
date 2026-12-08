from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.extension_runtime import ChartExtensionRuntime
from app.extension_store import AppChartExtensionStoreContext, ChartExtensionStore
from app.state import State
from data.cache import Cache
from data.models import Bar, OHLCVSeries, Timeframe
import tools.poly_line  # noqa: F401
from tools.poly_line import PolyLineTool
from tools.poly_line.session_store import PolyLineStore
from simplechart.api import ChartEvent, ChartExtensionAddMode
from provider_support import startup_registry


def test_poly_line_declares_toolbar_and_icon() -> None:
    tool = PolyLineTool()
    assert tool.add_mode() == ChartExtensionAddMode.TOOLBAR
    assert tool.max_vertices() == 15
    assert tool.toolbar_icon() is not None


def test_preview_has_no_measurement_box() -> None:
    tool = PolyLineTool()
    series = _series()
    first = ChartEvent(1.0, 100.0, 1, _ts(1), pixel_size_x=0.1, pixel_size_y=0.5)
    start = tool.start_drawing(series, tool.default_params(), first)
    assert start.session is not None

    cursor = ChartEvent(3.0, 111.0, 3, _ts(3), pixel_size_x=0.1, pixel_size_y=0.5)
    render = tool.preview_drawing(series, start.session, cursor)

    assert render is not None
    assert [m.key for m in render.markers] == ["poly_line_preview__vtx0"]


def test_clicks_add_vertices_until_enter_commits(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = PolyLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("poly_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        # Three more clicks: still in progress, never auto-committing below the cap.
        for index, price in ((2, 110.0), (4, 102.0), (6, 118.0)):
            result = runtime.advance_drawing(series, start.session, runtime.chart_event(series, float(index), price))
            assert not result.done
        commit = runtime.commit_drawing(series, start.session)
        render = runtime.render_all(series)[0].render

    assert commit.done
    assert commit.deactivate_tool
    assert len(render.polylines) == 1
    assert render.polylines[0].points == ((0.0, 100.0), (2.0, 110.0), (4.0, 102.0), (6.0, 118.0))
    assert len(render.markers) == 4


def test_enter_with_single_vertex_cancels(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series()
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = PolyLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("poly_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        commit = runtime.commit_drawing(series, start.session)
        render = runtime.render_all(series)

    assert commit.cancel
    assert commit.deactivate_tool
    assert state.get_extension("poly_line") is None
    assert render == []


def test_fifteenth_click_auto_commits(tmp_path: Path) -> None:
    state = State(symbol="SPY", timeframe=Timeframe.DAILY)
    series = _series(count=17)
    with Cache(str(tmp_path / "t.db"), registry=startup_registry()) as cache:
        store = PolyLineStore(AppChartExtensionStoreContext(state, cache))
        runtime = _runtime(state, cache, store)
        store.load_for_symbol("SPY")
        start = runtime.start_drawing("poly_line", series, runtime.chart_event(series, 0.0, 100.0))
        assert start.session is not None
        results = [
            runtime.advance_drawing(series, start.session, runtime.chart_event(series, float(index), 100.0 + index))
            for index in range(1, 15)
        ]
        render = runtime.render_all(series)[0].render

    # 1 start + 14 advances = 15 vertices -> auto-commit on the fifteenth only.
    assert not any(result.done for result in results[:-1])
    assert results[-1].done
    assert results[-1].deactivate_tool
    assert render.polylines[0].points == tuple((float(i), 100.0 + i) for i in range(15))


def _series(count: int = 8) -> OHLCVSeries:
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    bars = [
        Bar(start + timedelta(days=i), 100.0 + i, 105.0 + i, 95.0 + i, 100.0 + i, 1_000)
        for i in range(count)
    ]
    return OHLCVSeries(symbol="SPY", timeframe=Timeframe.DAILY, bars=bars)


def _runtime(state: State, cache: Cache, store: PolyLineStore) -> ChartExtensionRuntime:
    return ChartExtensionRuntime(
        state,
        cache,
        ChartExtensionStore(state, cache, [store]),
        lookback_days=600,
    )


def _ts(index: int) -> int:
    return int((datetime(2026, 1, 2, tzinfo=timezone.utc) + timedelta(days=index)).timestamp() * 1000)
