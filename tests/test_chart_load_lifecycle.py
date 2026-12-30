import gc
import sqlite3
import threading
import weakref
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

import app.chart_workers as chart_workers_module
import app.controller as controller_module
from app.chart_load_state import ChartLoadPhase
from app.chart_pane import ChartPane
from app.chart_workers import FetchWorker as _FetchWorker
from app.controller import MainWindow
from data import bar_sync, history_policy
from data.provider.spec import CredentialField
from data.provider.registry import ProviderRegistry
from data.aggregator import Aggregator
from data.cache import Cache
from data.models import Bar, Level1Quote, MarketSnapshot, OHLCVSeries, Timeframe
from data.trading_hours import TradingHours
from data.provider.base import DataProvider
from data.provider.routing import DataRoute
from providers.alpaca.implementation import AlpacaProvider
from provider_support import alpaca_paper_connection, startup_registry
from data.provider.credentials import CredentialStore, ProviderCredentials



def _window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MainWindow, Any]:
    production_load = ChartPane._load
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        lambda window: None,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    monkeypatch.setattr(ChartPane, "_load", production_load)
    return window, production_load


def _set_route_provider(window: MainWindow, provider: DataProvider) -> None:
    route = window._selected_route
    replacement = DataRoute(
        route.registry.aggregator(route.connection, provider, window._provider_session.credential_store),
        route.connection,
        route.registry,
    )
    if window._router.fallback_route is route:
        window._router.fallback_route = replacement
    window._router.selected_route = replacement


class _FinishedThreadStub:
    def isRunning(self) -> bool:
        return False

    def deleteLater(self) -> None:
        pass


def _finished_task_stub(request: Any, owner: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        thread=_FinishedThreadStub(),
        request=request,
        cancellation_event=threading.Event(),
        owner=owner,
        older=False,
    )


def _bar(timestamp: datetime) -> Bar:
    return Bar(timestamp, 100.0, 101.0, 99.0, 100.5, 1_000)


def test_load_never_waits_for_running_fetch(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, production_load = _window(provider_registry, qtbot, tmp_path, monkeypatch)

    class RunningThread:
        def isRunning(self) -> bool:
            return True

        def quit(self) -> None:
            pass

        def wait(self) -> None:
            raise AssertionError("GUI load path waited for a provider call")

    symbol = window._single_pane._state.symbol
    assert symbol is not None
    connection = window._selected_route.connection
    active_request = window._single_pane._make_chart_load_request(
        "XLE",
        Timeframe.DAILY,
        connection,
    )
    tasks = cast(dict[int, Any], window._chart_load_tasks)
    tasks[active_request.generation] = SimpleNamespace(
        thread=RunningThread(),
        request=active_request,
        cancellation_event=threading.Event(),
        owner=window._single_pane,
        older=False,
    )
    generation_before_load = window._single_pane._load_state.generation

    try:
        production_load(window._single_pane)

        assert window._single_pane._load_state.generation == generation_before_load + 1
        assert window._single_pane._load_state.current_request is not None
        assert window._single_pane._load_state.current_request.symbol == symbol
        assert window._single_pane._load_state.pending_request == window._single_pane._load_state.current_request
        assert window._single_pane._chart_load_timer.isActive()
        assert tasks[active_request.generation].cancellation_event.is_set()
    finally:
        window._single_pane._chart_load_timer.stop()
        window._single_pane._load_state.dispatched()
        tasks.clear()


def test_stopping_data_workers_marks_every_chart_task_cancelled(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    tasks = cast(dict[int, Any], window._chart_load_tasks)
    requests = [
        window._single_pane._make_chart_load_request(
            symbol,
            Timeframe.DAILY,
            window._selected_route.connection,
        )
        for symbol in ("XLE", "TSLA")
    ]
    events = [threading.Event(), threading.Event()]
    for index, (request, cancellation_event) in enumerate(zip(requests, events)):
        tasks[index] = SimpleNamespace(
            request=request,
            thread=_FinishedThreadStub(),
            cancellation_event=cancellation_event,
            owner=window._single_pane,
            older=False,
        )
    window._single_pane._load_state.requested(requests[0])
    started: list[Any] = []
    monkeypatch.setattr(window._single_pane, "_start_chart_load", started.append)

    window._stop_data_workers()
    window._task_pool._on_thread_finished(0)

    assert all(event.is_set() for event in events)
    assert window._single_pane._load_state.pending_request is None
    assert not window._single_pane._chart_load_timer.isActive()
    assert started == []
    tasks.clear()


def test_rapid_navigation_starts_only_latest_debounced_request(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, production_load = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    started: list[Any] = []
    monkeypatch.setattr(window._single_pane, "_start_chart_load", started.append)

    for symbol in ("XLE", "TSLA", "NVDA"):
        window._single_pane._state.symbol = symbol
        production_load(window._single_pane)

    qtbot.waitUntil(lambda: len(started) == 1, timeout=500)

    assert started[0].symbol == "NVDA"
    assert started[0].timeframe is window._single_pane._state.timeframe


def test_stale_chart_success_and_error_do_not_reach_current_ui_handlers(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    connection = window._selected_route.connection
    old_request = window._single_pane._make_chart_load_request("XLE", Timeframe.DAILY, connection)
    current_request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        connection,
    )
    window._single_pane._load_state.requested(current_request)
    window._single_pane._state.symbol = "NVDA"
    window._single_pane._state.timeframe = Timeframe.DAILY
    accepted: list[str] = []
    errors: list[str] = []
    monkeypatch.setattr(
        window._single_pane,
        "_on_fetch_done",
        lambda series: accepted.append(series.symbol),
    )
    monkeypatch.setattr(window._single_pane, "_on_fetch_error", errors.append)

    window._single_pane._on_chart_fetch_done(
        old_request,
        OHLCVSeries("XLE", Timeframe.DAILY, []),
    )
    window._single_pane._on_chart_fetch_error(old_request, "stale failure")
    window._single_pane._on_chart_fetch_done(
        current_request,
        OHLCVSeries("NVDA", Timeframe.DAILY, []),
    )

    assert accepted == ["NVDA"]
    assert errors == []


def test_terminal_chart_request_rejects_duplicate_delivery(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        window._selected_route.connection,
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._state.symbol = request.symbol
    window._single_pane._state.timeframe = request.timeframe
    accepted: list[str] = []
    errors: list[str] = []
    monkeypatch.setattr(
        window._single_pane,
        "_on_fetch_done",
        lambda series: accepted.append(series.symbol),
    )
    monkeypatch.setattr(window._single_pane, "_on_fetch_error", errors.append)
    series = OHLCVSeries(request.symbol, request.timeframe, [])

    window._single_pane._on_chart_fetch_done(request, series)
    window._single_pane._on_chart_fetch_done(request, series)
    window._single_pane._on_chart_fetch_error(request, "duplicate failure")

    assert accepted == ["NVDA"]
    assert errors == []


def test_finished_task_promotes_latest_pending_request(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    connection = window._selected_route.connection
    request = window._single_pane._make_chart_load_request("NVDA", Timeframe.DAILY, connection)
    tasks = cast(dict[int, Any], window._chart_load_tasks)
    max_tasks = controller_module._MAX_ACTIVE_CHART_LOADS
    for slot in range(1, max_tasks + 1):
        tasks[slot] = _finished_task_stub(request, owner=window._single_pane)
    window._single_pane._load_state.requested(request)
    started: list[Any] = []
    monkeypatch.setattr(window._single_pane, "_start_chart_load", started.append)

    window._single_pane._dispatch_pending_chart_load()
    assert started == []

    window._task_pool._on_thread_finished(1)

    assert started == [request]
    assert window._single_pane._load_state.pending_request is None
    for slot in range(2, max_tasks + 1):
        window._task_pool._on_thread_finished(slot)
    assert started == [request]
    assert tasks == {}


def test_finished_task_preserves_active_debounce_window(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, production_load = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    tasks = cast(dict[int, Any], window._chart_load_tasks)
    connection = window._selected_route.connection
    old_request = window._single_pane._make_chart_load_request("XLE", Timeframe.DAILY, connection)
    for slot in range(1, controller_module._MAX_ACTIVE_CHART_LOADS + 1):
        tasks[slot] = _finished_task_stub(old_request, owner=window._single_pane)
    started: list[Any] = []
    monkeypatch.setattr(window._single_pane, "_start_chart_load", started.append)

    window._single_pane._state.symbol = "NVDA"
    production_load(window._single_pane)
    assert window._single_pane._chart_load_timer.isActive()

    window._task_pool._on_thread_finished(1)
    assert started == []

    qtbot.waitUntil(lambda: len(started) == 1, timeout=500)
    assert started[0].symbol == "NVDA"
    tasks.clear()


def test_route_change_before_start_terminates_current_request(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        alpaca_paper_connection(),
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._load_state.dispatched()
    window._single_pane._state.symbol = request.symbol
    window._single_pane._state.timeframe = request.timeframe
    errors: list[str] = []
    monkeypatch.setattr(window._single_pane, "_on_fetch_error", errors.append)

    window._single_pane._start_chart_load(request)

    assert errors == ["The data source changed before the chart load started."]
    assert window._single_pane._load_state.is_terminal(request)
    assert window._chart_load_tasks == {}


def test_chart_worker_owns_resources_and_is_retained_until_thread_finishes(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    provider_thread_ids: list[int] = []
    cache_thread_ids: list[int] = []
    cleanup_thread_ids: list[int] = []
    main_thread_id = threading.get_ident()

    class BlockingProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            provider_thread_ids.append(threading.get_ident())
            started.set()
            if not release.wait(timeout=2):
                raise RuntimeError("test provider was not released")
            return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    real_cache = Cache

    def create_test_cache(db_path: str, *, registry: ProviderRegistry) -> Cache:
        cache_thread_ids.append(threading.get_ident())
        return real_cache(db_path, registry=registry)

    _set_route_provider(window, BlockingProvider())
    monkeypatch.setattr(controller_module, "Cache", create_test_cache)
    production_cleanup = window._task_pool._on_thread_finished

    def record_cleanup_thread(task_id: int) -> None:
        cleanup_thread_ids.append(threading.get_ident())
        production_cleanup(task_id)

    monkeypatch.setattr(window._task_pool, "_on_thread_finished", record_cleanup_thread)
    request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        window._selected_route.connection,
    )
    window._single_pane._load_state.requested(request)
    window._single_pane._load_state.dispatched()
    window._single_pane._state.symbol = request.symbol
    window._single_pane._state.timeframe = request.timeframe
    accepted: list[str] = []
    monkeypatch.setattr(
        window._single_pane,
        "_on_fetch_done",
        lambda series: accepted.append(series.symbol),
    )

    window._single_pane._start_chart_load(request)
    task_id = next(
        tid
        for tid, item in window._chart_load_tasks.items()
        if item.request == request
    )
    worker_reference = weakref.ref(
        window._chart_load_tasks[task_id].worker
    )
    terminal: list[bool] = []
    window._chart_load_tasks[task_id].worker.completed.connect(
        lambda: terminal.append(True)
    )
    qtbot.waitUntil(started.is_set, timeout=500)
    gc.collect()

    assert task_id in window._chart_load_tasks
    assert window._chart_load_tasks[task_id].thread.isRunning()

    release.set()
    qtbot.waitUntil(
        lambda: task_id not in window._chart_load_tasks,
        timeout=1000,
    )

    assert accepted == ["NVDA"]
    assert provider_thread_ids and provider_thread_ids[0] != main_thread_id
    assert cache_thread_ids and cache_thread_ids[0] != main_thread_id
    assert cleanup_thread_ids == [main_thread_id]
    assert terminal == [True]
    gc.collect()
    qtbot.waitUntil(lambda: worker_reference() is None, timeout=1000)


def test_cancelled_chart_worker_before_run_emits_only_completion(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.DAILY,
        window._selected_route.connection,
    )
    cancelled = threading.Event()
    cancelled.set()
    calls: list[str] = []

    class UnexpectedProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append("fetch")
            raise AssertionError("cancelled worker called provider")

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    worker = _FetchWorker(
        window._db_path,
        provider_registry.aggregator(
            request.connection, UnexpectedProvider(), window._provider_session.credential_store,
        ),
        request,
        cancelled,
        registry=provider_registry,
    )
    finished: list[object] = []
    errors: list[str] = []
    completed: list[bool] = []
    worker.finished.connect(lambda *args: finished.append(args))
    worker.error.connect(lambda _request, message: errors.append(message))
    worker.completed.connect(lambda: completed.append(True))

    worker.run()

    assert calls == []
    assert finished == []
    assert errors == []
    assert completed == [True]


@pytest.mark.parametrize("provider_fails", [False, True])
def test_cancel_during_provider_call_persists_range_then_skips_next_call(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    provider_fails: bool,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    request = window._single_pane._make_chart_load_request(
        "NVDA",
        Timeframe.MIN5,
        window._selected_route.connection,
    )
    cancelled = threading.Event()
    # Daily references and the intraday window are fetched concurrently, so
    # both provider calls are in flight when the user cancels.
    both_started = threading.Barrier(3)
    release_provider = threading.Event()
    calls: list[Timeframe] = []
    start = datetime(2026, 11, 4, 15, 0, tzinfo=UTC)
    returned_bar = Bar(start, 10.0, 11.0, 9.0, 10.5, 100)

    class BlockingProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append(timeframe)
            both_started.wait(timeout=2)
            if not release_provider.wait(timeout=2):
                raise RuntimeError("test provider was not released")
            if provider_fails:
                raise RuntimeError("provider failed after cancellation")
            return [returned_bar]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5, Timeframe.DAILY]

    worker = _FetchWorker(
        window._db_path,
        provider_registry.aggregator(
            request.connection, BlockingProvider(), window._provider_session.credential_store,
        ),
        request,
        cancelled,
        registry=provider_registry,
    )
    finished: list[object] = []
    errors: list[str] = []
    completed: list[bool] = []
    worker.finished.connect(lambda *args: finished.append(args))
    worker.error.connect(lambda _request, message: errors.append(message))
    worker.completed.connect(lambda: completed.append(True))
    thread = threading.Thread(target=worker.run)
    thread.start()
    both_started.wait(timeout=2)
    cancelled.set()
    release_provider.set()
    thread.join(timeout=3)
    qtbot.waitUntil(lambda: len(completed) == 1)

    assert not thread.is_alive()
    # Both already-started calls finish; nothing further is requested.
    assert sorted(calls) == sorted([Timeframe.DAILY, Timeframe.MIN5])
    assert finished == []
    assert errors == []
    assert completed == [True]
    with Cache(window._db_path, registry=provider_registry) as cache:
        for timeframe in (Timeframe.DAILY, Timeframe.MIN5):
            assert cache.get_bars(
                request.cache_namespace,
                request.symbol,
                timeframe,
                int(start.timestamp() * 1000),
                int(start.timestamp() * 1000),
            ) == ([] if provider_fails else [returned_bar])
            coverage = cache.get_bar_fetch_coverage(
                request.cache_namespace,
                request.symbol,
                timeframe,
            )
            assert (coverage is None) is provider_fails


def test_cancel_before_synthesized_materialization_keeps_native_cache_only(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = threading.Event()
    start = datetime(2026, 11, 4, 14, 30, tzinfo=UTC)
    end = datetime(2026, 11, 4, 18, 0, tzinfo=UTC)
    native_bar = Bar(start, 10.0, 11.0, 9.0, 10.5, 100)

    class CancellingProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            assert timeframe is Timeframe.MIN5
            cancelled.set()
            return [native_bar]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5]

    aggregator = Aggregator(CancellingProvider())
    materialization_calls: list[bool] = []

    def unexpected_materialization(
        _aggregator: Aggregator,
        _bars: list[Bar],
        _timeframe: Timeframe,
    ) -> list[Bar]:
        materialization_calls.append(True)
        raise AssertionError("cancelled request entered synthesized materialization")

    monkeypatch.setattr(
        Aggregator,
        "synthesize_cached_bars",
        unexpected_materialization,
    )
    namespace = "test-provider"
    with Cache(str(tmp_path / "cancel-synth.db"), registry=startup_registry()) as cache:
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.fetch_synthesized_series(
                aggregator,
                cache,
                namespace,
                "NVDA",
                Timeframe.MIN65,
                start,
                end,
                cancellation_event=cancelled,
            )
        assert cache.get_bars(
            namespace,
            "NVDA",
            Timeframe.MIN5,
            int(start.timestamp() * 1000),
            int(end.timestamp() * 1000),
        ) == [native_bar]
        assert cache.get_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN5,
        ) is not None
        assert cache.get_bars(
            namespace,
            "NVDA",
            Timeframe.MIN65,
            int(start.timestamp() * 1000),
            int(end.timestamp() * 1000),
        ) == []
        assert cache.get_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN65,
        ) is None
    assert materialization_calls == []


def test_cancel_after_synthesis_preserves_existing_materialized_cache(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = threading.Event()
    start = datetime(2026, 11, 4, 14, 30, tzinfo=UTC)
    end = datetime(2026, 11, 4, 18, 0, tzinfo=UTC)
    old_target_bar = Bar(start, 9.0, 10.0, 8.0, 9.5, 90)
    native_bar = Bar(start, 10.0, 11.0, 9.0, 10.5, 100)

    class Provider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            return [native_bar]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5]

    aggregator = Aggregator(Provider())
    original_synthesize = Aggregator.synthesize_cached_bars
    materialization_calls: list[bool] = []

    def cancel_after_synthesis(
        self: Aggregator,
        bars: list[Bar],
        timeframe: Timeframe,
        hours: TradingHours | None,
    ) -> list[Bar]:
        result = original_synthesize(self, bars, timeframe, hours)
        materialization_calls.append(True)
        cancelled.set()
        return result

    monkeypatch.setattr(Aggregator, "synthesize_cached_bars", cancel_after_synthesis)
    namespace = "test-provider"
    target_coverage_start = int((start + timedelta(minutes=5)).timestamp() * 1000)
    target_coverage_end = int(end.timestamp() * 1000)
    with Cache(str(tmp_path / "cancel-synth-after.db"), registry=startup_registry()) as cache:
        cache.put_bars(namespace, "NVDA", Timeframe.MIN65, [old_target_bar])
        cache.extend_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN65,
            target_coverage_start,
            target_coverage_end,
        )
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.fetch_synthesized_series(
                aggregator,
                cache,
                namespace,
                "NVDA",
                Timeframe.MIN65,
                start,
                end,
                cancellation_event=cancelled,
            )
        assert cache.get_bars(
            namespace,
            "NVDA",
            Timeframe.MIN65,
            int(start.timestamp() * 1000),
            target_coverage_end,
        ) == [old_target_bar]
        assert cache.get_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN65,
        ) == (target_coverage_start, target_coverage_end)
    assert materialization_calls == [True]


def test_cancel_between_tail_refresh_and_head_extension_skips_head(
    tmp_path: Any,
) -> None:
    cancelled = threading.Event()
    history_start = datetime(2026, 11, 4, 14, 0, tzinfo=UTC)
    coverage_start = datetime(2026, 11, 4, 15, 0, tzinfo=UTC)
    coverage_end = datetime(2026, 11, 4, 16, 0, tzinfo=UTC)
    now = datetime(2026, 11, 4, 17, 0, tzinfo=UTC)
    head_bar = Bar(history_start, 10.0, 11.0, 9.0, 10.5, 100)
    old_bar = Bar(coverage_end - timedelta(minutes=5), 11.0, 12.0, 10.0, 11.5, 100)
    calls: list[tuple[datetime, datetime]] = []

    class CancellingProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append((start, end))
            cancelled.set()
            return [head_bar]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5]

    aggregator = Aggregator(CancellingProvider())
    namespace = "test-provider"
    coverage_start_ms = int(coverage_start.timestamp() * 1000)
    coverage_end_ms = int(coverage_end.timestamp() * 1000)
    with Cache(str(tmp_path / "cancel-head-tail.db"), registry=startup_registry()) as cache:
        cache.put_bars(namespace, "NVDA", Timeframe.MIN5, [old_bar])
        cache.extend_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN5,
            coverage_start_ms,
            coverage_end_ms,
        )
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.fetch_and_cache_bars(
                aggregator,
                cache,
                namespace,
                "NVDA",
                Timeframe.MIN5,
                history_start,
                now,
                cancellation_event=cancelled,
            )
        # Wave 3 (W3-5): the tail, with its basis validation bars, is fetched
        # before older history so a basis change is seen before any write.
        assert calls == [(old_bar.timestamp, now)]
        assert cache.get_bar_fetch_coverage(
            namespace,
            "NVDA",
            Timeframe.MIN5,
        ) == (coverage_start_ms, coverage_end_ms)
        assert cache.get_bars(
            namespace,
            "NVDA",
            Timeframe.MIN5,
            int(history_start.timestamp() * 1000),
            coverage_end_ms,
        ) == [old_bar]


def test_fetch_worker_uses_completed_boundaries_for_repeat_load(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    first_now = datetime(2026, 11, 4, 15, 3, 4, tzinfo=UTC)
    second_now = datetime(2026, 11, 4, 15, 3, 8, tzinfo=UTC)
    clock = [first_now, second_now]
    calls: list[tuple[Timeframe, datetime, datetime]] = []

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            assert clock, "chart worker requested an unexpected extra current time"
            current = clock.pop(0)
            return cls(
                current.year,
                current.month,
                current.day,
                current.hour,
                current.minute,
                current.second,
                current.microsecond,
                tzinfo=current.tzinfo,
                fold=current.fold,
            )

    class EmptyProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append((timeframe, start, end))
            return []

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5, Timeframe.DAILY]

    monkeypatch.setattr(controller_module, "datetime", FixedDateTime)
    monkeypatch.setattr(chart_workers_module, "datetime", FixedDateTime)
    request = window._single_pane._make_chart_load_request(
        "AAPL",
        Timeframe.MIN5,
        window._selected_route.connection,
    )
    aggregator = provider_registry.aggregator(
        request.connection, EmptyProvider(), window._provider_session.credential_store,
    )
    results: list[OHLCVSeries] = []
    errors: list[str] = []

    for _ in range(2):
        worker = _FetchWorker(
            window._db_path,
            aggregator,
            request,
            registry=provider_registry,
        )
        worker.finished.connect(lambda _request, series: results.append(series))
        worker.error.connect(lambda _request, message: errors.append(message))
        worker.run()

    assert errors == []
    assert len(results) == 2
    assert len(calls) == 4
    # Daily references and the intraday window run concurrently: assert the
    # repeat load's exact ranges, not their order.
    assert set(calls[2:]) == {
        (
            Timeframe.DAILY,
            datetime(2026, 11, 4, 5, 0, tzinfo=UTC),
            second_now,
        ),
        (
            Timeframe.MIN5,
            datetime(2026, 11, 4, 15, 0, tzinfo=UTC),
            second_now,
        ),
    }


def test_fetch_worker_uses_complete_premarket_equity_cache(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = datetime(2026, 11, 4, 14, 8, 54, tzinfo=UTC)
    prior_daily = datetime(2026, 11, 3, 5, 0, tzinfo=UTC)
    prior_daily_settled = datetime(2026, 11, 4, 5, 0, tzinfo=UTC)
    prior_last_5m = datetime(2026, 11, 3, 20, 55, tzinfo=UTC)
    prior_settled = datetime(2026, 11, 3, 21, 5, tzinfo=UTC)
    calls: list[tuple[Timeframe, datetime, datetime]] = []

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            return cls(2026, 11, 4, 14, 8, 54, tzinfo=tz or UTC)

    class NoCallProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append((timeframe, start, end))
            raise AssertionError("complete premarket cache called the provider")

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5, Timeframe.DAILY]

    monkeypatch.setattr(controller_module, "datetime", FixedDateTime)
    monkeypatch.setattr(chart_workers_module, "datetime", FixedDateTime)
    request = window._single_pane._make_chart_load_request(
        "AAPL",
        Timeframe.MIN5,
        window._selected_route.connection,
    )
    with Cache(window._db_path, registry=provider_registry) as cache:
        cache.put_bars(
            request.cache_namespace,
            "AAPL",
            Timeframe.DAILY,
            [_bar(prior_daily)],
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            "AAPL",
            Timeframe.DAILY,
            int(datetime(2016, 1, 1, tzinfo=UTC).timestamp() * 1000),
            int(prior_daily_settled.timestamp() * 1000),
        )
        cache.put_bars(
            request.cache_namespace,
            "AAPL",
            Timeframe.MIN5,
            [_bar(prior_last_5m)],
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            "AAPL",
            Timeframe.MIN5,
            int((now - timedelta(days=600)).timestamp() * 1000),
            int(prior_settled.timestamp() * 1000),
        )

    results: list[OHLCVSeries] = []
    errors: list[str] = []
    worker = _FetchWorker(
        window._db_path,
        provider_registry.aggregator(
            request.connection, NoCallProvider(), window._provider_session.credential_store,
        ),
        request,
        registry=provider_registry,
    )
    worker.finished.connect(lambda _request, series: results.append(series))
    worker.error.connect(lambda _request, message: errors.append(message))
    worker.run()

    assert errors == []
    assert calls == []
    assert len(results) == 1
    assert results[0].bars == [_bar(prior_last_5m)]


def test_fetch_worker_repairs_stale_premarket_equity_cache(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = datetime(2026, 11, 4, 14, 8, 54, tzinfo=UTC)
    stale_daily = datetime(2026, 11, 2, 5, 0, tzinfo=UTC)
    stale_last_5m = datetime(2026, 11, 2, 20, 55, tzinfo=UTC)
    prior_daily = datetime(2026, 11, 3, 5, 0, tzinfo=UTC)
    prior_last_5m = datetime(2026, 11, 3, 20, 55, tzinfo=UTC)
    prior_close = datetime(2026, 11, 3, 21, 0, tzinfo=UTC)
    calls: list[tuple[Timeframe, datetime, datetime]] = []

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            return cls(2026, 11, 4, 14, 8, 54, tzinfo=tz or UTC)

    class RepairProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            calls.append((timeframe, start, end))
            timestamp = (
                prior_daily
                if timeframe == Timeframe.DAILY
                else prior_last_5m
            )
            return [_bar(timestamp)]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.MIN5, Timeframe.DAILY]

    monkeypatch.setattr(controller_module, "datetime", FixedDateTime)
    monkeypatch.setattr(chart_workers_module, "datetime", FixedDateTime)
    request = window._single_pane._make_chart_load_request(
        "AAPL",
        Timeframe.MIN5,
        window._selected_route.connection,
    )
    with Cache(window._db_path, registry=provider_registry) as cache:
        cache.put_bars(
            request.cache_namespace,
            "AAPL",
            Timeframe.DAILY,
            [_bar(stale_daily)],
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            "AAPL",
            Timeframe.DAILY,
            int(datetime(2016, 1, 1, tzinfo=UTC).timestamp() * 1000),
            int(prior_daily.timestamp() * 1000),
        )
        cache.put_bars(
            request.cache_namespace,
            "AAPL",
            Timeframe.MIN5,
            [_bar(stale_last_5m)],
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            "AAPL",
            Timeframe.MIN5,
            int((now - timedelta(days=600)).timestamp() * 1000),
            int(prior_close.timestamp() * 1000),
        )

    results: list[OHLCVSeries] = []
    errors: list[str] = []
    worker = _FetchWorker(
        window._db_path,
        provider_registry.aggregator(
            request.connection, RepairProvider(), window._provider_session.credential_store,
        ),
        request,
        registry=provider_registry,
    )
    worker.finished.connect(lambda _request, series: results.append(series))
    worker.error.connect(lambda _request, message: errors.append(message))
    worker.run()

    assert errors == []
    # Concurrent daily and intraday repair: exact ranges, order not asserted.
    assert len(calls) == 2
    assert set(calls) == {
        (Timeframe.DAILY, stale_daily, now),
        (Timeframe.MIN5, stale_last_5m, now),
    }
    assert len(results) == 1
    assert results[0].bars[-1] == _bar(prior_last_5m)


def test_real_alpaca_factory_worker_materializes_65m_from_cached_5m(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    now = datetime(2026, 11, 5, 14, 0, tzinfo=UTC)
    daily_bar = datetime(2026, 11, 4, 5, 0, tzinfo=UTC)
    daily_settled = datetime(2026, 11, 5, 5, 0, tzinfo=UTC)
    session_open = datetime(2026, 11, 4, 14, 30, tzinfo=UTC)
    intraday_settled = datetime(2026, 11, 4, 21, 5, tzinfo=UTC)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            return cls(2026, 11, 5, 14, 0, tzinfo=tz or UTC)

    class SyntheticCredentialStore:
        def get(self, _connection_id: str) -> ProviderCredentials | None:
            return ProviderCredentials({"api_key_id": "synthetic-id", "api_secret": "synthetic-secret"})

        def read(
            self,
            connection_id: str,
            fields: tuple[CredentialField, ...],
            display_name: str,
        ) -> ProviderCredentials | None:
            return self.get(connection_id)

        def put(
            self,
            _connection_id: str,
            _credentials: ProviderCredentials,
        ) -> None:
            raise AssertionError("chart loading must not write credentials")

        def delete(self, _connection_id: str) -> None:
            raise AssertionError("chart loading must not delete credentials")

    def unexpected_fetch(
        _provider: AlpacaProvider,
        _symbol: str,
        _timeframe: Timeframe,
        _start: datetime,
        _end: datetime,
    ) -> list[Bar]:
        raise AssertionError("complete native cache called Alpaca history")

    monkeypatch.setattr(controller_module, "datetime", FixedDateTime)
    monkeypatch.setattr(chart_workers_module, "datetime", FixedDateTime)
    monkeypatch.setattr(AlpacaProvider, "fetch_bars", unexpected_fetch)
    connection = alpaca_paper_connection()
    request = window._single_pane._make_chart_load_request(
        "QQQ",
        Timeframe.MIN65,
        connection,
    )
    base_bars = [
        _bar(session_open + timedelta(minutes=offset))
        for offset in range(0, 65, 5)
    ]
    base_bars.append(_bar(datetime(2026, 11, 4, 20, 55, tzinfo=UTC)))
    with Cache(window._db_path, registry=provider_registry) as cache:
        cache.put_bars(
            request.cache_namespace,
            request.symbol,
            Timeframe.DAILY,
            [_bar(daily_bar)],
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            request.symbol,
            Timeframe.DAILY,
            int(datetime(2016, 1, 1, tzinfo=UTC).timestamp() * 1000),
            int(daily_settled.timestamp() * 1000),
        )
        cache.put_bars(
            request.cache_namespace,
            request.symbol,
            Timeframe.MIN5,
            base_bars,
        )
        cache.extend_bar_fetch_coverage(
            request.cache_namespace,
            request.symbol,
            Timeframe.MIN5,
            int((now - timedelta(days=600)).timestamp() * 1000),
            int(intraday_settled.timestamp() * 1000),
        )

    results: list[OHLCVSeries] = []
    errors: list[str] = []
    store = SyntheticCredentialStore()
    provider = window._provider_registry.create_provider(
        connection,
        cast(CredentialStore, store),
    )
    worker = _FetchWorker(
        window._db_path,
        provider_registry.aggregator(connection, provider, cast(CredentialStore, store)),
        request,
        registry=provider_registry,
    )
    worker.finished.connect(lambda _request, series: results.append(series))
    worker.error.connect(lambda _request, message: errors.append(message))
    worker.run()

    assert errors == []
    assert len(results) == 1
    assert results[0].symbol == "QQQ"
    assert results[0].timeframe is Timeframe.MIN65
    assert [bar.timestamp for bar in results[0].bars] == [
        session_open,
        datetime(2026, 11, 4, 20, 55, tzinfo=UTC),
    ]


def test_two_real_workers_do_not_block_latest_debounced_request(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, production_load = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    started_symbols: set[str] = set()
    started_lock = threading.Lock()
    first_two_started = threading.Event()
    release_first_two = threading.Event()
    write_barrier = threading.Barrier(2)
    fetch_calls: list[str] = []
    fetch_calls_lock = threading.Lock()
    worker_successes: list[str] = []
    worker_errors: list[str] = []

    class CoordinatedProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            with fetch_calls_lock:
                fetch_calls.append(symbol)
            if symbol in {"XLE", "TSLA"}:
                with started_lock:
                    started_symbols.add(symbol)
                    if started_symbols == {"XLE", "TSLA"}:
                        first_two_started.set()
                if not release_first_two.wait(timeout=2):
                    raise RuntimeError("concurrent test providers were not released")
                write_barrier.wait(timeout=2)
            return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

        def fetch_snapshots(
            self,
            _symbols: list[str],
        ) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    _set_route_provider(window, CoordinatedProvider())
    production_done = window._single_pane._on_chart_fetch_done
    production_error = window._single_pane._on_chart_fetch_error

    def record_worker_success(request: Any, series: OHLCVSeries) -> None:
        worker_successes.append(request.symbol)
        production_done(request, series)

    def record_worker_error(request: Any, message: str) -> None:
        worker_errors.append(f"{request.symbol}: {message}")
        production_error(request, message)

    monkeypatch.setattr(window._single_pane, "_on_chart_fetch_done", record_worker_success)
    monkeypatch.setattr(window._single_pane, "_on_chart_fetch_error", record_worker_error)
    connection = window._selected_route.connection
    first_request = window._single_pane._make_chart_load_request(
        "XLE",
        Timeframe.DAILY,
        connection,
    )
    second_request = window._single_pane._make_chart_load_request(
        "TSLA",
        Timeframe.DAILY,
        connection,
    )
    window._single_pane._start_chart_load(first_request)
    window._single_pane._start_chart_load(second_request)

    qtbot.waitUntil(first_two_started.is_set, timeout=1000)
    window._single_pane._chart_load_timer.setInterval(60_000)
    accepted: list[str] = []
    current_errors: list[str] = []
    monkeypatch.setattr(
        window._single_pane,
        "_on_fetch_done",
        lambda series: accepted.append(series.symbol),
    )
    monkeypatch.setattr(window._single_pane, "_on_fetch_error", current_errors.append)
    window._single_pane._state.symbol = "NVDA"
    window._single_pane._state.timeframe = Timeframe.DAILY
    production_load(window._single_pane)

    assert len(window._chart_load_tasks) == 2
    assert window._single_pane._load_state.pending_request is not None
    assert window._single_pane._load_state.pending_request.symbol == "NVDA"
    assert window._single_pane._chart_load_timer.isActive()
    assert "NVDA" not in fetch_calls

    release_first_two.set()
    qtbot.waitUntil(
        lambda: not {
            first_request.generation,
            second_request.generation,
        }.intersection(
            task.request.generation
            for task in window._chart_load_tasks.values()
        ),
        timeout=1000,
    )

    assert window._single_pane._load_state.pending_request is not None
    assert window._single_pane._load_state.pending_request.symbol == "NVDA"
    assert "NVDA" not in fetch_calls
    assert accepted == []
    assert current_errors == []
    assert worker_successes == []
    assert worker_errors == []
    with Cache(window._db_path, registry=provider_registry) as cache:
        cache_end_ms = int(datetime.now(tz=UTC).timestamp() * 1000) + 1_000
        for symbol in ("XLE", "TSLA"):
            assert cache.get_bars(
                connection.cache_namespace,
                symbol,
                Timeframe.DAILY,
                0,
                cache_end_ms,
            )
            assert cache.get_bar_fetch_coverage(
                connection.cache_namespace,
                symbol,
                Timeframe.DAILY,
            ) is not None

    window._single_pane._chart_load_timer.setInterval(0)
    window._single_pane._chart_load_timer.start()

    qtbot.waitUntil(
        lambda: not window._chart_load_tasks and accepted == ["NVDA"],
        timeout=1500,
    )

    assert current_errors == []
    assert worker_successes == ["NVDA"]
    assert worker_errors == []
    assert fetch_calls.count("XLE") == 1
    assert fetch_calls.count("TSLA") == 1
    assert fetch_calls.count("NVDA") == 1
    with sqlite3.connect(window._db_path) as connection_check:
        assert connection_check.execute("PRAGMA integrity_check").fetchone() == (
            "ok",
        )


def test_real_alpaca_factory_and_cache_support_two_chart_workers(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    main_thread_id = threading.get_ident()
    fetch_barrier = threading.Barrier(2)
    credential_reads = 0
    fetch_thread_ids: list[int] = []
    fetch_thread_lock = threading.Lock()
    worker_successes: list[str] = []
    worker_errors: list[str] = []

    class SyntheticCredentialStore:
        def get(self, _connection_id: str) -> ProviderCredentials | None:
            nonlocal credential_reads
            credential_reads += 1
            return ProviderCredentials({"api_key_id": "synthetic-id", "api_secret": "synthetic-secret"})

        def read(
            self,
            connection_id: str,
            fields: tuple[CredentialField, ...],
            display_name: str,
        ) -> ProviderCredentials | None:
            return self.get(connection_id)

        def put(
            self,
            _connection_id: str,
            _credentials: ProviderCredentials,
        ) -> None:
            raise AssertionError("chart loading must not write credentials")

        def delete(self, _connection_id: str) -> None:
            raise AssertionError("chart loading must not delete credentials")

    def fetch_test_bars(
        _provider: AlpacaProvider,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        if timeframe is Timeframe.DAILY:
            with fetch_thread_lock:
                fetch_thread_ids.append(threading.get_ident())
            fetch_barrier.wait(timeout=2)
        return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

    production_done = window._single_pane._on_chart_fetch_done
    production_error = window._single_pane._on_chart_fetch_error

    def record_worker_success(request: Any, series: OHLCVSeries) -> None:
        worker_successes.append(request.symbol)
        production_done(request, series)

    def record_worker_error(request: Any, message: str) -> None:
        worker_errors.append(f"{request.symbol}: {message}")
        production_error(request, message)

    monkeypatch.setattr(AlpacaProvider, "fetch_bars", fetch_test_bars)
    monkeypatch.setattr(window._single_pane, "_on_chart_fetch_done", record_worker_success)
    monkeypatch.setattr(window._single_pane, "_on_chart_fetch_error", record_worker_error)
    store = SyntheticCredentialStore()
    window._provider_session.credential_store = store
    connection = alpaca_paper_connection()
    provider = provider_registry.create_provider(
        connection, cast(CredentialStore, store),
    )
    window._router.selected_route = DataRoute(
        provider_registry.aggregator(connection, provider, cast(CredentialStore, store)),
        connection,
        provider_registry,
    )
    requests = [
        window._single_pane._make_chart_load_request(symbol, Timeframe.DAILY, connection)
        for symbol in ("XLE", "TSLA")
    ]

    for request in requests:
        window._single_pane._start_chart_load(request)

    qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=3000)

    assert sorted(worker_successes) == ["TSLA", "XLE"]
    assert worker_errors == []
    assert credential_reads == 1
    assert len(fetch_thread_ids) == 2
    assert len(set(fetch_thread_ids)) == 2
    assert main_thread_id not in fetch_thread_ids


def test_two_cancelled_blocked_loads_allow_new_cached_click_to_dispatch_and_draw(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _ = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    connection = window._selected_route.connection
    now = datetime(2026, 11, 4, 15, 0, tzinfo=UTC)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "FixedDateTime":
            return cls(2026, 11, 4, 15, 0, tzinfo=tz or UTC)

    monkeypatch.setattr(controller_module, "datetime", FixedDateTime)
    monkeypatch.setattr(chart_workers_module, "datetime", FixedDateTime)
    bars = [
        Bar(now - timedelta(days=offset), 100.0, 101.0, 99.0, 100.5, 1_000)
        for offset in range(10, 0, -1)
    ]
    blocked_symbols = {"XLE", "TSLA"}
    started_blocked: set[str] = set()
    started_lock = threading.Lock()
    two_blocked = threading.Event()
    nvda_entered = threading.Event()
    release_all = threading.Event()

    class BlockingProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            if symbol in blocked_symbols:
                with started_lock:
                    started_blocked.add(symbol)
                    if started_blocked == blocked_symbols:
                        two_blocked.set()
            elif symbol == "NVDA":
                nvda_entered.set()
            if not release_all.wait(timeout=3.0):
                raise RuntimeError("provider was not released")
            return list(bars)

        def fetch_snapshots(self, _symbols: list[str]) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    provider = BlockingProvider()
    _set_route_provider(window, provider)
    aggregator = window._selected_route.aggregator
    history_end = history_policy.history_end(Timeframe.DAILY, aggregator, now)
    history_start = history_policy.history_start(
        Timeframe.DAILY, aggregator, history_end, aggregator.trading_hours("NVDA"),
    )
    window._cache.put_bars(connection.cache_namespace, "NVDA", Timeframe.DAILY, bars)
    window._cache.replace_bar_fetch_coverage(
        connection.cache_namespace,
        "NVDA",
        Timeframe.DAILY,
        int(history_start.timestamp() * 1000),
        int(history_end.timestamp() * 1000),
    )

    try:
        for symbol in ("XLE", "TSLA"):
            req = window._single_pane._make_chart_load_request(symbol, Timeframe.DAILY, connection)
            window._single_pane._start_chart_load(req)
        qtbot.waitUntil(two_blocked.is_set, timeout=1500)

        window._single_pane._state.timeframe = Timeframe.DAILY
        window._single_pane._chart_load_timer.setInterval(0)
        window._on_symbol_changed("NVDA")

        # Both earlier loads are still blocked and cancelled, yet NVDA dispatches
        # immediately and draws its cached bars while its own network refresh blocks.
        qtbot.waitUntil(
            lambda: window._single_pane._load_state.phase is ChartLoadPhase.CACHED
            and window._single_pane._current_series is not None
            and window._single_pane._current_series.symbol == "NVDA",
            timeout=1500,
        )
        qtbot.waitUntil(nvda_entered.is_set, timeout=1500)
        assert len(window._chart_load_tasks) == 3
    finally:
        release_all.set()
        qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=2000)


def test_ninth_chart_load_waits_until_an_active_slot_finishes(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, production_load = _window(provider_registry, qtbot, tmp_path, monkeypatch)
    connection = window._selected_route.connection
    max_slots = controller_module._MAX_ACTIVE_CHART_LOADS
    assert max_slots == 8
    gates = {f"SYM{i}": threading.Event() for i in range(max_slots)}
    started: set[str] = set()
    started_lock = threading.Lock()
    all_eight_started = threading.Event()
    ninth_started = threading.Event()

    class GatedProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            if symbol in gates:
                with started_lock:
                    started.add(symbol)
                    if len(started) == max_slots:
                        all_eight_started.set()
                assert gates[symbol].wait(timeout=3.0)
            elif symbol == "NINTH":
                ninth_started.set()
            return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

        def fetch_snapshots(self, _symbols: list[str]) -> dict[str, MarketSnapshot]:
            return {}

        def fetch_level1(self, symbol: str) -> Level1Quote | None:
            return None

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY]

    _set_route_provider(window, GatedProvider())
    try:
        for symbol in gates:
            req = window._single_pane._make_chart_load_request(symbol, Timeframe.DAILY, connection)
            window._single_pane._start_chart_load(req)
        qtbot.waitUntil(all_eight_started.is_set, timeout=2000)
        assert len(window._chart_load_tasks) == max_slots

        window._single_pane._state.symbol = "NINTH"
        window._single_pane._state.timeframe = Timeframe.DAILY
        window._single_pane._chart_load_timer.setInterval(0)
        production_load(window._single_pane)
        qtbot.waitUntil(lambda: not window._single_pane._chart_load_timer.isActive(), timeout=500)

        assert window._single_pane._load_state.pending_request is not None
        assert window._single_pane._load_state.pending_request.symbol == "NINTH"
        assert not ninth_started.is_set()
        assert len(window._chart_load_tasks) == max_slots

        gates["SYM0"].set()
        qtbot.waitUntil(ninth_started.is_set, timeout=1500)
        assert window._single_pane._load_state.pending_request is None
    finally:
        for gate in gates.values():
            gate.set()
        qtbot.waitUntil(lambda: not window._chart_load_tasks, timeout=2000)


def test_cancelled_same_symbol_worker_does_not_reset_bars_or_rewrite_coverage(
    tmp_path: Any,
) -> None:
    namespace = "test-provider"
    symbol = "NVDA"
    base_day = datetime(2026, 11, 2, 14, 30, tzinfo=UTC)
    now = datetime(2026, 11, 6, 21, 0, tzinfo=UTC)
    existing_daily = [
        Bar(base_day + timedelta(days=i), 100.0, 102.0, 98.0, 100.0, 1_000)
        for i in range(4)
    ]
    split_daily = [
        Bar(base_day + timedelta(days=i), 50.0, 51.0, 49.0, 50.0, 2_000)
        for i in range(4)
    ]
    cov_start_ms = int(base_day.timestamp() * 1000)
    cov_end_ms = int(datetime(2026, 11, 6, 5, 0, tzinfo=UTC).timestamp() * 1000)

    # 1. Cancelled during tail refresh when provider returns a split: must not reset bars.
    basis_cancel = threading.Event()

    class SplitOnCancelProvider(DataProvider):
        def fetch_bars(
            self,
            symbol: str,
            timeframe: Timeframe,
            start: datetime,
            end: datetime,
        ) -> list[Bar]:
            basis_cancel.set()
            return list(split_daily)

        def native_timeframes(self) -> list[Timeframe]:
            return [Timeframe.DAILY, Timeframe.WEEKLY, Timeframe.MIN5]

    with Cache(str(tmp_path / "cancel-writes.db"), registry=startup_registry()) as cache:
        cache.put_bars(namespace, symbol, Timeframe.DAILY, existing_daily)
        cache.replace_bar_fetch_coverage(
            namespace, symbol, Timeframe.DAILY, cov_start_ms, cov_end_ms,
        )
        agg = Aggregator(SplitOnCancelProvider())
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.fetch_and_cache_bars(
                agg,
                cache,
                namespace,
                symbol,
                Timeframe.DAILY,
                base_day,
                now,
                cancellation_event=basis_cancel,
            )
        assert cache.get_bars(
            namespace, symbol, Timeframe.DAILY, 0, int(now.timestamp() * 1000),
        ) == existing_daily
        assert cache.get_bar_fetch_coverage(namespace, symbol, Timeframe.DAILY) == (
            cov_start_ms,
            cov_end_ms,
        )

        # 2. Cancelled during single-range replace_coverage write: coverage untouched.
        replace_cancel = threading.Event()
        newer_cov = (cov_start_ms, int(now.timestamp() * 1000))
        cache.replace_bar_fetch_coverage(
            namespace, symbol, Timeframe.MIN5, newer_cov[0], newer_cov[1],
        )

        class ReplaceCancelProvider(DataProvider):
            def fetch_bars(
                self,
                symbol: str,
                timeframe: Timeframe,
                start: datetime,
                end: datetime,
            ) -> list[Bar]:
                replace_cancel.set()
                return [Bar(start, 10.0, 11.0, 9.0, 10.5, 100)]

            def native_timeframes(self) -> list[Timeframe]:
                return [Timeframe.MIN5]

        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.fetch_bar_range(
                Aggregator(ReplaceCancelProvider()),
                cache,
                namespace,
                symbol,
                Timeframe.MIN5,
                now - timedelta(days=1),
                now,
                replace_coverage=True,
                cancellation_event=replace_cancel,
            )
        assert cache.get_bar_fetch_coverage(namespace, symbol, Timeframe.MIN5) == newer_cov

        # 3. Cancelled before rewind_symbol_history on non-Monday weekly bars: bars kept.
        tuesday_bar = Bar(datetime(2026, 11, 3, 5, 0, tzinfo=UTC), 10.0, 11.0, 9.0, 10.5, 100)
        cache.put_bars(namespace, symbol, Timeframe.WEEKLY, [tuesday_bar])
        rewind_cancel = threading.Event()
        original_timestamps = cache.bar_timestamps

        def timestamps_then_cancel(*args: Any, **kwargs: Any) -> list[int]:
            result = original_timestamps(*args, **kwargs)
            rewind_cancel.set()
            return result

        cache.bar_timestamps = timestamps_then_cancel  # type: ignore[method-assign]
        try:
            with pytest.raises(bar_sync.SyncCancelled):
                bar_sync.fetch_and_cache_bars(
                    agg,
                    cache,
                    namespace,
                    symbol,
                    Timeframe.WEEKLY,
                    base_day,
                    now,
                    cancellation_event=rewind_cancel,
                )
        finally:
            cache.bar_timestamps = original_timestamps  # type: ignore[method-assign]
        assert cache.get_bars(
            namespace, symbol, Timeframe.WEEKLY, 0, int(now.timestamp() * 1000),
        ) == [tuesday_bar]

        # 4. Cancelled before materialize_older_cached_history / materialize_synthesized_history.
        synth_cancel = threading.Event()
        synth_cancel.set()
        synth_start = datetime(2026, 11, 4, 14, 30, tzinfo=UTC)
        synth_bar = Bar(synth_start, 20.0, 21.0, 19.0, 20.5, 500)
        synth_cov = (int(synth_start.timestamp() * 1000), int(now.timestamp() * 1000))
        cache.put_bars(namespace, symbol, Timeframe.MIN65, [synth_bar])
        cache.replace_bar_fetch_coverage(
            namespace, symbol, Timeframe.MIN65, synth_cov[0], synth_cov[1],
        )
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.materialize_older_cached_history(
                agg,
                cache,
                namespace,
                symbol,
                Timeframe.MIN65,
                synth_start,
                now,
                cancellation_event=synth_cancel,
            )
        with pytest.raises(bar_sync.SyncCancelled):
            bar_sync.materialize_synthesized_history(
                agg,
                cache,
                namespace,
                symbol,
                Timeframe.MIN65,
                cov_start_ms,
                cancellation_event=synth_cancel,
            )
        assert cache.get_bar_fetch_coverage(namespace, symbol, Timeframe.MIN65) == synth_cov
