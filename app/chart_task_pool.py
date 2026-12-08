"""
app/chart_task_pool.py

Shared worker-task registry, request-generation counter, and cancellation
controls for chart loads, older-history paging, and live-bar refreshes.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from PyQt6.QtCore import QThread

from app.chart_load_state import ChartLoadRequest
from app.chart_workers import (
    ChartLoadTask,
    FetchWorker,
    LiveRefreshWorker,
    OlderHistoryWorker,
)

MAX_ACTIVE_CHART_LOADS = 8

type ChartWorker = FetchWorker | OlderHistoryWorker | LiveRefreshWorker


class ChartTaskPool:
    """Owns active chart worker tasks across panes and enforces shared limits."""

    def __init__(
        self,
        on_task_finished: Callable[[], None] | None = None,
        *,
        max_active: int = MAX_ACTIVE_CHART_LOADS,
    ) -> None:
        self._tasks: dict[int, ChartLoadTask] = {}
        self._next_task_id = 0
        self._next_generation_id = 0
        self._max_active = max_active
        self._on_task_finished = on_task_finished

    @property
    def tasks(self) -> dict[int, ChartLoadTask]:
        return self._tasks

    @property
    def at_capacity(self) -> bool:
        return len(self._tasks) >= self._max_active

    @property
    def busy(self) -> bool:
        return bool(self._tasks)

    def next_generation(self) -> int:
        self._next_generation_id += 1
        return self._next_generation_id

    def launch(
        self,
        owner: object,
        request: ChartLoadRequest,
        worker: ChartWorker,
        cancellation_event: threading.Event,
        *,
        older: bool = False,
    ) -> int:
        self._next_task_id += 1
        task_id = self._next_task_id
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        thread.finished.connect(
            lambda tid=task_id: self._on_thread_finished(tid),
        )
        self._tasks[task_id] = ChartLoadTask(
            request,
            thread,
            worker,
            cancellation_event,
            owner,
            older=older,
        )
        thread.start()
        return task_id

    def cancel_owner(self, owner: object) -> None:
        for task in tuple(self._tasks.values()):
            if task.owner is owner:
                task.cancellation_event.set()

    def cancel_symbol(self, cache_namespace: str, symbol: str) -> None:
        key = (cache_namespace, symbol)
        for task in tuple(self._tasks.values()):
            if (task.request.cache_namespace, task.request.symbol) == key:
                task.cancellation_event.set()

    def cancel_all(self) -> None:
        for task in tuple(self._tasks.values()):
            task.cancellation_event.set()

    def has_task_for_symbol(
        self,
        cache_namespace: str,
        symbol: str,
        *,
        excluding: object | None = None,
    ) -> bool:
        key = (cache_namespace, symbol)
        return any(
            (task.request.cache_namespace, task.request.symbol) == key
            and (excluding is None or task.owner is not excluding)
            for task in self._tasks.values()
        )

    def has_task_for_owner(
        self,
        owner: object,
        cache_namespace: str,
        symbol: str,
    ) -> bool:
        key = (cache_namespace, symbol)
        return any(
            task.owner is owner
            and (task.request.cache_namespace, task.request.symbol) == key
            for task in self._tasks.values()
        )

    def older_running_for_symbol(self, cache_namespace: str, symbol: str) -> bool:
        key = (cache_namespace, symbol)
        return any(
            task.older
            and (task.request.cache_namespace, task.request.symbol) == key
            for task in self._tasks.values()
        )

    def loading_symbols(self) -> set[tuple[str, str]]:
        return {
            (task.request.cache_namespace, task.request.symbol)
            for task in self._tasks.values()
        }

    def _on_thread_finished(self, task_id: int) -> None:
        task = self._tasks.pop(task_id, None)
        if task is None:
            return
        task.thread.deleteLater()
        if self._on_task_finished is not None:
            self._on_task_finished()
