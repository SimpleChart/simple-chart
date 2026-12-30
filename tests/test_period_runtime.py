import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

import app.controller as controller
from app.chart_load_state import ChartLoadPhase, ChartLoadState
from app.state import ChartExtensionState
from data.history_policy import INITIAL_VISIBLE_BARS
from data.models import OHLCVSeries, Timeframe
from data.provider.registry import ProviderRegistry
from data.provider.routing import DataRoute
from data.timestamps import ms_to_datetime
from plugin_faults import isolated_extension_case
from simplechart.api import ChartExtension, PeriodUnit, get_extension, register_extension
from simplechart.extensions import _guard, _registry
from simplechart.plugins import load_plugin_directory
from test_basis_change import (
    ET, _FixedDateTime, _SYMBOL, _YAHOO, _at,
    _ms, _show, _window,
)
from test_day_based_indicators_integration import (
    _LimitedDailySource, _capture_plots, _daily, _price_bar,
)
from test_history_backfill_ui import _FixedDateTime as _PagedClock
from test_history_backfill_ui import _GatedPagedProvider, _production_recent_start
from test_history_backfill_ui import _window as _paged_window
from test_output_safety import _run_probe
from test_plugin_isolation_window import _notice_dialogs


_DAYS = "period_days_probe"
_BARS = "period_bars_probe"
_FAULT = "period_fault_probe"

_DAYS_PLUGIN = """
from typing import Any
import numpy as np
from simplechart.api import ChartExtension, OHLCVSeries, PeriodUnit, register_extension

class DaysProbe(ChartExtension):
    def name(self) -> str:
        return "period_days_probe"

    def label(self) -> str:
        return "Days Probe"

    def default_params(self) -> dict[str, Any]:
        return {}

    def period_unit(self) -> PeriodUnit:
        return PeriodUnit.DAYS

    def lookback_periods(self, params: dict[str, Any]) -> int:
        return 10_000

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        view = self.period_view(series, params)
        return {
            self.name(): view.rolling(2, lambda rows: rows.mean(axis=1)),
            self.name() + "_first": np.full(len(view.current), view.history[0]),
        }

register_extension(DaysProbe)
"""


class _BarsProbe(ChartExtension):
    def name(self) -> str:
        return _BARS

    def label(self) -> str:
        return "Bars Probe"

    def default_params(self) -> dict[str, Any]:
        return {"period": 17}

    def lookback_periods(self, params: dict[str, Any]) -> int | None:
        return int(params["period"])

    def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
        return {f"{self.name()}_{params['period']}": self.period_view(series, params).current}


@pytest.fixture(autouse=True)
def _period_registrations() -> Iterator[None]:
    saved = _registry.snapshot()
    try:
        register_extension(_BarsProbe)
        yield
    finally:
        _registry.restore(saved)
        sys.modules.pop("simplechart_user_plugins.period_days_probe", None)


@pytest.mark.parametrize("timeframe", [Timeframe.MIN5, Timeframe.WEEKLY])
def test_user_days_declaration_drives_reference_window_lookback_and_reference_only_refresh(
    timeframe: Timeframe, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / f"{_DAYS}.py").write_text(_DAYS_PLUGIN, encoding="utf-8")
    load_plugin_directory(tmp_path)
    source = _LimitedDailySource(timedelta(days=20), page_span=timedelta(days=5))
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    today = date(2026, 10, 26)
    now = _at(today, 11)
    monkeypatch.setattr(_FixedDateTime, "frozen", now)
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [(_DAYS, {})])
    plots = _capture_plots(window, monkeypatch)
    renders: list[tuple[bool, bool]] = []
    render = window._single_pane._render

    def capture(series: OHLCVSeries, history_complete: bool = True) -> None:
        render(series, history_complete)
        renders.append((history_complete, _DAYS in plots))

    monkeypatch.setattr(window._single_pane, "_render", capture)
    candles = _show(qtbot, window, timeframe)
    request = window._single_pane._load_state.current_request
    displayed = window._single_pane._current_series
    assert request is not None and displayed is not None
    assert request.lookback_bars == 0
    hours = window._route_for_symbol(_SYMBOL).aggregator.trading_hours(_SYMBOL)
    assert window._single_pane._extensions.lookback_bars_for(_SYMBOL, Timeframe.DAILY, hours) == 10_000
    assert renders[0] == (timeframe == Timeframe.WEEKLY, True)
    assert any(tf == Timeframe.DAILY and start == source.floor for tf, start, _ in source.calls)
    references = window._cache.get_bars(
        _YAHOO, _SYMBOL, Timeframe.DAILY, _ms(source.floor), _ms(now),
    )
    assert references[0].timestamp < now - timedelta(days=600)
    assert plots[f"{_DAYS}_first"][-1] == references[0].close
    old_values = plots[_DAYS].copy()
    same_candles = OHLCVSeries(_SYMBOL, timeframe, candles.copy())

    # An intraday forming Daily row is beyond the refresh cutoff.
    if timeframe == Timeframe.MIN5:
        assert candles[-1].timestamp.astimezone(ET).date() == today
        window._cache.put_bars(_YAHOO, _SYMBOL, Timeframe.DAILY, [_daily(today, 999)])
        window._single_pane._on_live_refresh_done(request, displayed, same_candles)
        assert window._single_pane._current_series is displayed
        np.testing.assert_array_equal(plots[_DAYS], old_values)
        corrected = [bar for bar in references if bar.timestamp.date() < today][-1]
    else:
        corrected = references[-1]
        assert corrected.timestamp.date() == today

    updated = _price_bar(corrected.timestamp, corrected.close + 8)
    window._cache.put_bars(_YAHOO, _SYMBOL, Timeframe.DAILY, [updated])
    window._single_pane._on_live_refresh_done(request, displayed, same_candles)

    assert window._single_pane._current_series is same_candles
    assert plots[_DAYS][-1] == pytest.approx(old_values[-1] + 4)
    assert same_candles.bars == candles


@pytest.mark.parametrize("hook", ["period_unit", "lookback_periods"])
def test_a_raising_declaration_disables_only_the_faulting_extension(
    hook: str, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FaultingExtension(_BarsProbe):
        def name(self) -> str:
            return _FAULT

        def period_unit(self) -> PeriodUnit:
            if hook == "period_unit":
                raise RuntimeError("period declaration failed")
            return super().period_unit()

        def lookback_periods(self, params: dict[str, Any]) -> int | None:
            if hook == "lookback_periods":
                raise RuntimeError("lookback declaration failed")
            return super().lookback_periods(params)

    register_extension(FaultingExtension)
    source = _LimitedDailySource(timedelta(days=20))
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, source)
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [
        (_FAULT, {"period": 99}), (_BARS, {"period": 17}),
    ])
    plots = _capture_plots(window, monkeypatch)
    _show(qtbot, window, Timeframe.MIN5)

    assert _guard.is_disabled(_FAULT)
    assert not _guard.is_disabled(_BARS)
    assert set(plots) == {f"{_BARS}_17"}
    assert window._single_pane._load_state.current_request is not None
    assert window._single_pane._load_state.current_request.lookback_bars == 17


_BAD_DECLARATIONS = {
    "str": "bars", "float": 1.0, "negative": -1, "list": [], "dict": {},
    "object": object(), "nan": float("nan"), "bool": True, "numpy_bool": np.bool_(False),
    "numpy_timedelta": np.timedelta64(1, "ns"), "oversized": 10**12,
}


def _assert_declaration_isolated(
    window: controller.MainWindow,
    hook: str,
    bad: object,
    phase: Literal["sizing", "partial", "full", "refresh", "reference_refresh"],
    *,
    unit: PeriodUnit = PeriodUnit.BARS,
) -> None:
    fault_active = phase == "sizing"
    inside_compute = False

    class FaultingExtension(_BarsProbe):
        def name(self) -> str:
            return _FAULT

        def period_unit(self) -> PeriodUnit:
            faulting_hook = hook == "period_unit" or (hook == "period_view" and inside_compute)
            if fault_active and faulting_hook:
                if bad is RuntimeError:
                    raise RuntimeError("period declaration failed inside compute")
                return cast(PeriodUnit, bad)
            return unit

        def lookback_periods(self, params: dict[str, Any]) -> int | None:
            if hook == "history_lookback_days":
                return None
            return cast(int, bad) if fault_active and hook == "lookback_periods" else 99

        def history_lookback_days(self, params: dict[str, Any]) -> int:
            return cast(int, bad) if fault_active else 0

        def compute(self, series: OHLCVSeries, params: dict[str, Any]) -> dict[str, np.ndarray]:
            nonlocal inside_compute
            inside_compute = True
            try:
                return super().compute(series, params)
            finally:
                inside_compute = False

    register_extension(FaultingExtension)
    start = _at(date(2026, 10, 26), 9, 30)
    bars = [
        _price_bar(start + timedelta(minutes=5 * i), float(100 + i))
        for i in range(INITIAL_VISIBLE_BARS + 17)
    ]
    series = OHLCVSeries(_SYMBOL, Timeframe.MIN5, bars)
    window._single_pane._state.symbol = window._single_pane._extensions.loaded_symbol = series.symbol
    window._single_pane._state.timeframe = series.timeframe
    window._single_pane._state.extensions = [
        ChartExtensionState(_FAULT, {"period": 99}), ChartExtensionState(_BARS, {"period": 17}),
    ]
    route = window._route_for_symbol(series.symbol)
    request = window._single_pane._make_chart_load_request(series.symbol, series.timeframe, route.connection)
    window._single_pane._load_state.requested(request)
    window._single_pane._load_state.finished(
        request,
        series,
        symbol=series.symbol,
        timeframe=series.timeframe,
        connection=route.connection,
    )
    window._single_pane._load_state.display_fetched(series)
    pm = window._single_pane._chart.plot_manager
    if phase == "sizing":
        assert _guard.is_disabled(_FAULT)
        assert request.lookback_bars == 17
        window._single_pane._render(series)
    else:
        window._single_pane._render(series)
        assert set(pm.active_series_keys()) == {f"{_FAULT}_99", f"{_BARS}_17"}
        fault_active = True
        if phase in ("refresh", "reference_refresh"):
            refreshed = OHLCVSeries(series.symbol, series.timeframe, bars.copy())
            if phase == "refresh":
                refreshed.bars[-1] = _price_bar(bars[-1].timestamp, bars[-1].close + 5)
            window._single_pane._on_live_refresh_done(request, series, refreshed)
            assert window._single_pane._current_series is (refreshed if phase == "refresh" else series)
        else:
            window._single_pane._render(series, history_complete=phase == "full")

    assert _guard.is_disabled(_FAULT)
    assert not _guard.is_disabled(_BARS)
    assert pm.active_series_keys() == [f"{_BARS}_17"]
    assert window._single_pane._extension_runtime.pending_history_start_ms is None


@pytest.mark.parametrize("phase", ["sizing", "partial", "full", "refresh"])
def test_junk_declarations_disable_only_the_faulting_extension(
    phase: Literal["sizing", "partial", "full", "refresh"],
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    cases = (
        (hook, case, bad)
        for hook in ("period_unit", "lookback_periods", "history_lookback_days")
        for case, bad in (_BAD_DECLARATIONS | ({"none": None} if hook == "period_unit" else {})).items()
    )
    for hook, case, bad in cases:
        with isolated_extension_case(f"{phase} path, {hook}={bad!r} ({case})"):
            assert window._single_pane._chart.plot_manager.drawn_renders() == []
            assert window._single_pane._chart.legend._labels == {}
            _assert_declaration_isolated(window, hook, bad, phase)

            window._single_pane._state.extensions.clear()
            window._single_pane._reload_extensions(draw_bars=False)
            QApplication.processEvents()
            assert not window._single_pane._extensions._cleanup_scheduled
            for dialog in _notice_dialogs(window):
                dialog.close()
            window._single_pane._load_state = ChartLoadState()
            window._single_pane._extension_runtime._render_targets.clear()


@pytest.mark.parametrize("hook", ["lookback_periods", "history_lookback_days"])
def test_days_declarations_are_checked_when_daily_references_supply_the_lookback(
    hook: str, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    _assert_declaration_isolated(window, hook, -1, "sizing", unit=PeriodUnit.DAYS)


@pytest.mark.parametrize("bad", [None, "bars", RuntimeError])
def test_period_view_checks_the_unit_returned_during_compute(
    bad: object, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    _assert_declaration_isolated(window, "period_view", bad, "full")


def test_reference_only_refresh_checks_period_unit(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    _assert_declaration_isolated(window, "period_unit", None, "reference_refresh")


@pytest.mark.parametrize(("periods", "days", "bars"), [
    (None, None, 0), (0, np.int64(1), 0), (np.uint64(17), None, 17), (None, np.int64(2), 156),
])
def test_valid_lookbacks_keep_their_sizing_and_deferral(
    periods: int | np.integer[Any] | None, days: int | np.integer[Any] | None, bars: int,
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LookbackProbe(_BarsProbe):
        def name(self) -> str:
            return _FAULT

        def lookback_periods(self, params: dict[str, Any]) -> int | None:
            return cast(int | None, periods)

        def history_lookback_days(self, params: dict[str, Any]) -> int | None:
            return cast(int | None, days)

    register_extension(LookbackProbe)
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    timeframe = Timeframe.MIN5
    window._single_pane._extensions.loaded_symbol = _SYMBOL
    window._single_pane._state.extensions = [ChartExtensionState(_FAULT, {"period": 3})]
    hours = window._route_for_symbol(_SYMBOL).aggregator.trading_hours(_SYMBOL)
    assert window._single_pane._extensions.lookback_bars_for(_SYMBOL, timeframe, hours) == bars
    series = OHLCVSeries(_SYMBOL, timeframe, [_price_bar(_at(date(2026, 10, 26), 9, 30), 100)])
    runtime = window._single_pane._extension_runtime
    assert bool(runtime.render_all(series, history_complete=False)) == (periods == 0)
    assert bool(runtime.render_all(series))
    assert not _guard.is_disabled(_FAULT)


@pytest.mark.parametrize(("symbol", "lookback_bars"), [
    (_SYMBOL, 390), ("ES=F", 1380), ("BTC-USD", 1440), ("VOD.L", 510),
])
def test_bars_day_lookback_uses_declared_hours(
    symbol: str, lookback_bars: int,
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LookbackProbe(_BarsProbe):
        def name(self) -> str:
            return _FAULT

        def lookback_periods(self, params: dict[str, Any]) -> None:
            return None

        def history_lookback_days(self, params: dict[str, Any]) -> int:
            return 5

    register_extension(LookbackProbe)
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [(_FAULT, {})])
    pane = window._single_pane
    pane._state.timeframe = Timeframe.MIN5
    pane.set_symbol(symbol)
    request = pane._load_state.current_request
    assert request is not None

    pane._extensions.switch_symbol_state(symbol)
    aggregator = window._route_for_symbol(symbol).aggregator
    start = _at(date(2026, 10, 26), 9, 30)
    bars = [
        _price_bar(start + timedelta(minutes=5 * i), float(100 + i))
        for i in range(INITIAL_VISIBLE_BARS + lookback_bars)
    ]
    runtime = pane._extension_runtime
    almost = aggregator.series(symbol, Timeframe.MIN5, bars[1:])
    ready = aggregator.series(symbol, Timeframe.MIN5, bars)
    assert runtime.render_all(almost, history_complete=False) == []
    assert [result.state.name for result in runtime.render_all(ready, history_complete=False)] == [_FAULT]
    assert request.lookback_bars == lookback_bars


def test_partial_lookback_estimate_stays_inside_datetime_range(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    window._single_pane._state.extensions = [ChartExtensionState(_BARS, {"period": 1_000_000})]
    series = OHLCVSeries(_SYMBOL, Timeframe.DAILY, [_daily(date(2026, 10, 26), 100)])
    runtime = window._single_pane._extension_runtime
    assert runtime.render_all(series, history_complete=False) == []
    pending = runtime.pending_history_start_ms
    assert pending is not None and ms_to_datetime(pending) == datetime.min.replace(tzinfo=UTC)
    assert not _guard.is_disabled(_BARS)


def test_junk_declaration_during_partial_render_with_output_safety(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, """
        import logging
        from pathlib import Path
        from unittest.mock import Mock

        from PyQt6.QtWidgets import QApplication
        from pytest import MonkeyPatch
        from pytestqt.qtbot import QtBot

        from simplechart.api import register_extension
        from test_period_runtime import (
            _BarsProbe, _LimitedDailySource, _assert_declaration_isolated, _window, controller,
        )

        assert logging.Logger.callHandlers.__module__ == "simplechart.output_safety"
        app = QApplication([])
        register_extension(_BarsProbe)
        with MonkeyPatch.context() as patch:
            patch.setattr(controller.MainWindow, "_refresh_live_bars", lambda window: None)
            window = _window(Mock(spec=QtBot), Path("probe.db"), patch, _LimitedDailySource(None))
            try:
                _assert_declaration_isolated(window, "history_lookback_days", "junk", "partial")
                app.processEvents()
                assert window._single_pane._chart.plot_manager.active_series_keys() == ["period_bars_probe_17"]
            finally:
                window.close()
        print("partial render survived", flush=True)
    """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "partial render survived"


def test_paged_5m_keeps_all_waiting_instances_when_the_short_one_renders(
    provider_registry: ProviderRegistry,
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(controller, "datetime", _PagedClock)
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [
        (_BARS, {"period": period}) for period in (8000, 9000, 3)
    ])
    window = _paged_window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = _PagedClock.now(UTC)
    recent_start = _production_recent_start(window, now)
    provider = _GatedPagedProvider(recent_start)
    route = window._selected_route
    replacement = DataRoute(
        route.registry.aggregator(route.connection, provider, window._provider_session.credential_store),
        route.connection,
        route.registry,
    )
    if window._router.fallback_route is route:
        window._router.fallback_route = replacement
    window._router.selected_route = replacement
    window._single_pane._state.symbol = "XBI"
    window._single_pane._state.timeframe = Timeframe.MIN5
    def probe_keys() -> set[str]:
        return {
            key for key in window._single_pane._chart.plot_manager.active_series_keys()
            if key.startswith(_BARS)
        }

    window._single_pane._load()
    try:
        qtbot.waitUntil(lambda: window._single_pane._load_state.phase is ChartLoadPhase.PARTIAL, timeout=10_000)
        recent = window._single_pane._current_series
        request = window._single_pane._load_state.current_request
        assert request is not None and request.lookback_bars == 9000
        assert recent is not None and len(recent.bars) < INITIAL_VISIBLE_BARS + 8000
        assert probe_keys() == {f"{_BARS}_3"}
        # Both waiting instances count. The shorter wait should trigger the next redraw.
        missing_bars = INITIAL_VISIBLE_BARS + 8000 - len(recent.bars)
        sessions = (missing_bars + 77) // 78
        days = (sessions * 7 + 4) // 5
        assert window._single_pane._extension_runtime.pending_history_start_ms == _ms(
            recent.bars[0].timestamp - timedelta(days=days),
        )
    finally:
        provider.gate.set()
    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=20_000)
    assert window._single_pane._load_state.phase is ChartLoadPhase.SETTLED
    assert window._single_pane._extension_runtime.pending_history_start_ms is None
    assert probe_keys() == {
        f"{_BARS}_3", f"{_BARS}_8000", f"{_BARS}_9000",
    }


def test_weekly_bars_lookback_counts_weeks_and_loads_in_one_phase(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _window(qtbot, tmp_path / "chart.db", monkeypatch, _LimitedDailySource(None))
    params = get_extension(_BARS).default_params()
    monkeypatch.setattr(controller, "INITIAL_EXTENSIONS", [(_BARS, params)])
    phases: list[bool] = []
    render = window._single_pane._render

    def capture(series: OHLCVSeries, history_complete: bool = True) -> None:
        phases.append(history_complete)
        render(series, history_complete)

    monkeypatch.setattr(window._single_pane, "_render", capture)
    _show(qtbot, window, Timeframe.WEEKLY)
    assert phases == [True]
    assert window._single_pane._load_state.current_request is not None
    assert window._single_pane._load_state.current_request.lookback_bars == 17
    assert f"{_BARS}_17" in window._single_pane._chart.plot_manager.active_series_keys()

    current = window._single_pane._current_series
    assert current is not None and len(current.bars) >= INITIAL_VISIBLE_BARS + 17
    window._single_pane._state.extensions = [ChartExtensionState(_BARS, params)]
    almost = OHLCVSeries(_SYMBOL, Timeframe.WEEKLY, current.bars[-(INITIAL_VISIBLE_BARS + 16):])
    runtime = window._single_pane._extension_runtime
    assert all(
        passed.state.name != _BARS for passed in runtime.render_all(almost, history_complete=False)
    )
    assert runtime.pending_history_start_ms == _ms(almost.bars[0].timestamp - timedelta(weeks=1))
    ready = OHLCVSeries(_SYMBOL, Timeframe.WEEKLY, current.bars[-(INITIAL_VISIBLE_BARS + 17):])
    assert any(
        passed.state.name == _BARS for passed in runtime.render_all(ready, history_complete=False)
    )
    assert runtime.pending_history_start_ms is None
