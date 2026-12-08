from __future__ import annotations

import gc
import threading
import weakref
from types import SimpleNamespace
from typing import Any, cast

from PyQt6.QtCore import QObject, pyqtSignal

from app.chart_load_state import ChartLoadRequest, ChartLoadState
from app.chart_task_pool import MAX_ACTIVE_CHART_LOADS, ChartTaskPool, ChartWorker
from data.models import Timeframe
from data.provider.config import ProviderConnection

_ALPACA = ProviderConnection(
    connection_id="alpaca-paper",
    display_name="Alpaca Paper",
    provider_name="alpaca",
    options=(),
    cache_namespace="alpaca:paper",
)
_YAHOO = ProviderConnection(
    connection_id="yahoo",
    display_name="Yahoo Finance",
    provider_name="yfinance",
    options=(),
    cache_namespace="yfinance",
)


class _GatedWorker(QObject):
    completed: pyqtSignal = pyqtSignal()

    def __init__(self, cancellation_event: threading.Event) -> None:
        super().__init__()
        self.cancellation_event = cancellation_event
        self.started = threading.Event()
        self.release = threading.Event()
        self.run_thread_id: int | None = None

    def run(self) -> None:
        self.run_thread_id = threading.get_ident()
        self.started.set()
        self.release.wait(timeout=5.0)
        self.completed.emit()


def _request(
    state: ChartLoadState,
    symbol: str = "TSLA",
    timeframe: Timeframe = Timeframe.DAILY,
    connection: ProviderConnection = _ALPACA,
) -> ChartLoadRequest:
    return ChartLoadRequest(state.next_generation(), symbol, timeframe, connection)


def _launch_gated(
    pool: ChartTaskPool,
    owner: object,
    request: ChartLoadRequest,
    *,
    older: bool = False,
) -> tuple[int, _GatedWorker, threading.Event]:
    cancel = threading.Event()
    worker = _GatedWorker(cancel)
    task_id = pool.launch(owner, request, cast(ChartWorker, worker), cancel, older=older)
    return task_id, worker, cancel


def test_shared_generation_counter_and_distinct_task_ids_across_owners(qtbot: Any) -> None:
    main_thread_id = threading.get_ident()
    finished_snapshots: list[tuple[int, int, bool]] = []
    pool = ChartTaskPool(
        on_task_finished=lambda: finished_snapshots.append(
            (threading.get_ident(), len(pool.tasks), pool.busy),
        ),
    )
    left_owner = object()
    right_owner = object()
    left_state = ChartLoadState(pool.next_generation)
    right_state = ChartLoadState(pool.next_generation)

    req_left = _request(left_state, "TSLA", Timeframe.DAILY)
    req_right = _request(right_state, "TSLA", Timeframe.MIN30)
    req_left_2 = _request(left_state, "NVDA", Timeframe.DAILY)

    assert [req_left.generation, req_right.generation, req_left_2.generation] == [1, 2, 3]
    assert left_state.generation == 3
    assert right_state.generation == 2

    workers: list[_GatedWorker] = []
    try:
        tid_left, w_left, _ = _launch_gated(pool, left_owner, req_left)
        tid_right, w_right, _ = _launch_gated(pool, right_owner, req_right)
        # Reusing an existing request generation (like older-history/live-refresh)
        # still receives a distinct monotonic task_id.
        tid_left_older, w_left_older, _ = _launch_gated(
            pool, left_owner, req_left, older=True,
        )
        workers.extend([w_left, w_right, w_left_older])

        assert [tid_left, tid_right, tid_left_older] == [1, 2, 3]
        assert pool.tasks[tid_left].owner is left_owner
        assert pool.tasks[tid_right].owner is right_owner
        assert pool.tasks[tid_left_older].owner is left_owner
        assert pool.tasks[tid_left_older].older is True
        assert pool.busy is True
        assert len(pool.tasks) == 3

        worker_refs = [weakref.ref(w) for w in workers]
        for worker in workers:
            qtbot.waitUntil(worker.started.is_set, timeout=2000)
            assert worker.run_thread_id != main_thread_id

        while workers:
            workers.pop().release.set()
        del w_left, w_right, w_left_older, worker

        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)
        assert pool.tasks == {}
        assert [tid for tid, _, _ in finished_snapshots] == [main_thread_id] * 3
        assert [count for _, count, _ in finished_snapshots] == [2, 1, 0]
        assert [busy for _, _, busy in finished_snapshots] == [True, True, False]

        gc.collect()
        qtbot.waitUntil(lambda: all(ref() is None for ref in worker_refs), timeout=2000)
    finally:
        for worker in workers:
            worker.release.set()
        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)


def test_chart_load_state_preserves_generation_bookkeeping() -> None:
    standalone = ChartLoadState()
    assert standalone.generation == 0
    assert standalone.next_generation() == 1
    assert standalone.generation == 1
    assert standalone.requested(ChartLoadRequest(10, "TSLA", Timeframe.DAILY, _ALPACA))
    assert standalone.generation == 10
    assert standalone.next_generation() == 11
    assert standalone.generation == 11

    pool = ChartTaskPool()
    shared_a = ChartLoadState(pool.next_generation)
    shared_b = ChartLoadState(pool.next_generation)
    assert shared_a.generation == 0
    assert shared_b.generation == 0
    assert shared_a.next_generation() == 1
    assert shared_b.next_generation() == 2
    assert shared_a.requested(ChartLoadRequest(20, "TSLA", Timeframe.DAILY, _ALPACA))
    assert shared_a.generation == 20
    # Injected counter stays authoritative for issued generations while state.generation
    # never regresses below a previously requested generation.
    assert shared_a.next_generation() == 3
    assert shared_a.generation == 20


def test_cancel_owner_cancels_only_target_owner_tasks(qtbot: Any) -> None:
    pool = ChartTaskPool()
    # Two distinct SimpleNamespace instances compare equal (==) but have distinct identity.
    left_owner = SimpleNamespace()
    right_owner = SimpleNamespace()
    state_left = ChartLoadState(pool.next_generation)
    state_right = ChartLoadState(pool.next_generation)

    workers: list[_GatedWorker] = []
    try:
        _, w_left_1, c_left_1 = _launch_gated(
            pool, left_owner, _request(state_left, "TSLA", Timeframe.DAILY),
        )
        _, w_left_2, c_left_2 = _launch_gated(
            pool, left_owner, _request(state_left, "TSLA", Timeframe.WEEKLY),
        )
        _, w_right, c_right = _launch_gated(
            pool, right_owner, _request(state_right, "TSLA", Timeframe.MIN30),
        )
        workers.extend([w_left_1, w_left_2, w_right])
        for worker in workers:
            qtbot.waitUntil(worker.started.is_set, timeout=2000)

        pool.cancel_owner(right_owner)

        assert c_right.is_set()
        assert not c_left_1.is_set()
        assert not c_left_2.is_set()
    finally:
        for worker in workers:
            worker.release.set()
        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)


def test_cancel_symbol_and_cancel_all_across_owners(qtbot: Any) -> None:
    pool = ChartTaskPool()
    left_owner = object()
    right_owner = object()
    state = ChartLoadState(pool.next_generation)

    workers: list[_GatedWorker] = []
    try:
        _, w_left_tsla, c_left_tsla = _launch_gated(
            pool, left_owner, _request(state, "TSLA", Timeframe.DAILY, _ALPACA),
        )
        _, w_right_tsla, c_right_tsla = _launch_gated(
            pool, right_owner, _request(state, "TSLA", Timeframe.MIN30, _ALPACA),
        )
        _, w_yahoo_tsla, c_yahoo_tsla = _launch_gated(
            pool, left_owner, _request(state, "TSLA", Timeframe.DAILY, _YAHOO),
        )
        _, w_right_nvda, c_right_nvda = _launch_gated(
            pool, right_owner, _request(state, "NVDA", Timeframe.MIN30, _ALPACA),
        )
        workers.extend([w_left_tsla, w_right_tsla, w_yahoo_tsla, w_right_nvda])
        for worker in workers:
            qtbot.waitUntil(worker.started.is_set, timeout=2000)

        pool.cancel_symbol(_ALPACA.cache_namespace, "TSLA")

        assert c_left_tsla.is_set()
        assert c_right_tsla.is_set()
        assert not c_yahoo_tsla.is_set()
        assert not c_right_nvda.is_set()

        pool.cancel_all()

        assert c_yahoo_tsla.is_set()
        assert c_right_nvda.is_set()
    finally:
        for worker in workers:
            worker.release.set()
        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)

    assert pool.busy is False
    assert pool.tasks == {}
    assert pool.loading_symbols() == set()


def test_cap_counts_tasks_across_owners(qtbot: Any) -> None:
    assert MAX_ACTIVE_CHART_LOADS == 8

    at_capacity_in_callback: list[bool] = []
    pool = ChartTaskPool(
        on_task_finished=lambda: at_capacity_in_callback.append(pool.at_capacity),
        max_active=3,
    )
    left_owner = object()
    right_owner = object()
    state = ChartLoadState(pool.next_generation)

    workers: list[_GatedWorker] = []
    try:
        _, w1, _ = _launch_gated(pool, left_owner, _request(state, "SYM1"))
        _, w2, _ = _launch_gated(pool, left_owner, _request(state, "SYM2"))
        workers.extend([w1, w2])
        assert len(pool.tasks) == 2
        assert pool.at_capacity is False

        _, w3, _ = _launch_gated(pool, right_owner, _request(state, "SYM3"))
        workers.append(w3)
        assert len(pool.tasks) == 3
        assert pool.at_capacity is True

        for worker in workers:
            qtbot.waitUntil(worker.started.is_set, timeout=2000)

        w1.release.set()
        qtbot.waitUntil(lambda: len(pool.tasks) == 2, timeout=2000)
        assert pool.at_capacity is False
        assert at_capacity_in_callback == [False]
    finally:
        for worker in workers:
            worker.release.set()
        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)


def test_symbol_and_older_queries_span_owners_and_namespaces(qtbot: Any) -> None:
    pool = ChartTaskPool()
    left_owner = object()
    right_owner = object()
    state = ChartLoadState(pool.next_generation)
    ns_alpaca = _ALPACA.cache_namespace
    ns_yahoo = _YAHOO.cache_namespace

    workers: list[_GatedWorker] = []
    try:
        _, w_left, _ = _launch_gated(
            pool, left_owner, _request(state, "TSLA", Timeframe.DAILY, _ALPACA),
        )
        workers.append(w_left)
        qtbot.waitUntil(w_left.started.is_set, timeout=2000)

        assert pool.has_task_for_symbol(ns_alpaca, "TSLA") is True
        assert pool.has_task_for_symbol(ns_yahoo, "TSLA") is False
        assert pool.has_task_for_symbol(ns_alpaca, "NVDA") is False
        assert pool.older_running_for_symbol(ns_alpaca, "TSLA") is False
        assert pool.loading_symbols() == {(ns_alpaca, "TSLA")}

        _, w_right_older, _ = _launch_gated(
            pool,
            right_owner,
            _request(state, "TSLA", Timeframe.MIN30, _ALPACA),
            older=True,
        )
        _, w_right_other, _ = _launch_gated(
            pool,
            right_owner,
            _request(state, "NVDA", Timeframe.DAILY, _YAHOO),
        )
        workers.extend([w_right_older, w_right_other])
        qtbot.waitUntil(w_right_older.started.is_set, timeout=2000)
        qtbot.waitUntil(w_right_other.started.is_set, timeout=2000)

        assert pool.older_running_for_symbol(ns_alpaca, "TSLA") is True
        assert pool.older_running_for_symbol(ns_yahoo, "TSLA") is False
        assert pool.older_running_for_symbol(ns_yahoo, "NVDA") is False
        assert pool.has_task_for_symbol(ns_yahoo, "NVDA") is True
        assert pool.loading_symbols() == {(ns_alpaca, "TSLA"), (ns_yahoo, "NVDA")}

        w_right_older.release.set()
        qtbot.waitUntil(lambda: len(pool.tasks) == 2, timeout=2000)
        assert pool.older_running_for_symbol(ns_alpaca, "TSLA") is False
        assert pool.has_task_for_symbol(ns_alpaca, "TSLA") is True
        assert pool.loading_symbols() == {(ns_alpaca, "TSLA"), (ns_yahoo, "NVDA")}
    finally:
        for worker in workers:
            worker.release.set()
        qtbot.waitUntil(lambda: not pool.busy, timeout=2000)

    assert pool.has_task_for_symbol(ns_alpaca, "TSLA") is False
    assert pool.older_running_for_symbol(ns_alpaca, "TSLA") is False
    assert pool.loading_symbols() == set()


def test_unknown_task_id_finish_does_not_fire_callback() -> None:
    calls: list[int] = []
    pool = ChartTaskPool(on_task_finished=lambda: calls.append(1))

    pool._on_thread_finished(999)

    assert calls == []
    assert pool.busy is False
