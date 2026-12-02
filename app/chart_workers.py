"""
app/chart_workers.py

Background Qt workers and request/task records for chart history loading,
on-demand older-history paging, and live-bar polling.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from app.bar_comparison import ProviderFactory
from app.errors import ErrorContext, report_error
from app.load_timing import LoadTimingLog
from data import bar_sync, history_policy
from data.aggregator import Aggregator
from data.bar_sync import BasisReset, SyncCancelled, check_cancelled
from data.cache import Cache
from data.models import OHLCVSeries, Timeframe
from data.provider.base import background_requests
from data.provider.config import ProviderConnection
from data.provider.credentials import CredentialStore
from data.provider.registry import ProviderRegistry
from data.session import daily_read_end
from data.timestamps import datetime_to_ms
from simplechart.api import series_arrays

_LOGGER = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


@dataclass(frozen=True)
class ChartLoadRequest:
    generation: int
    symbol: str
    timeframe: Timeframe
    connection: ProviderConnection
    # time.monotonic() at the user action; only for the opt-in timing log.
    requested_at: float = field(default=0.0, compare=False)
    # Longest history lookback (chart bars) among the chart's extensions;
    # widens the first fetch of a two-phase load.
    lookback_bars: int = field(default=0, compare=False)
    # History start a symbol refresh rewound this chart's timeframe to; None
    # reads the clock.
    history_start: datetime | None = None

    @property
    def cache_namespace(self) -> str:
        return self.connection.cache_namespace


@dataclass(frozen=True)
class SymbolRefresh:
    cache_namespace: str
    symbol: str
    aggregator: Aggregator


@dataclass(frozen=True)
class RefreshReload:
    """The on-screen reload of a refreshed symbol, until it ends."""

    request: ChartLoadRequest
    rewound_at: datetime


@dataclass
class ChartLoadTask:
    request: ChartLoadRequest
    thread: QThread
    worker: "FetchWorker | OlderHistoryWorker | LiveRefreshWorker"
    cancellation_event: threading.Event
    # An older-history load for the displayed request, not a chart load.
    older: bool = False


class FetchWorker(QObject):
    """
    Fetches one chart request and reports UI results separately from cleanup.

    Success and error signals include the request and are suppressed after
    cancellation. completed fires exactly once on every terminal path.
    """

    recent_ready: pyqtSignal = pyqtSignal(object, object)
    # (request, earliest contiguous cached bar timestamp in UTC ms) after each
    # committed backfill chunk; carries no bars.
    history_progress: pyqtSignal = pyqtSignal(object, object)
    finished: pyqtSignal = pyqtSignal(object, object)
    error: pyqtSignal = pyqtSignal(object, str)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        db_path: str,
        credential_store: CredentialStore,
        request: ChartLoadRequest,
        cancellation_event: threading.Event | None = None,
        load_timing: LoadTimingLog | None = None,
        *,
        provider_factory: ProviderFactory,
        registry: ProviderRegistry,
        clock: Callable[[], datetime] = _utc_now,
        cache_factory: Callable[..., Cache] = Cache,
    ) -> None:
        super().__init__()
        self._db_path = db_path
        self._registry = registry
        self._credential_store = credential_store
        self._provider_factory = provider_factory
        self._request = request
        self._cancellation_event = cancellation_event or threading.Event()
        self._load_timing = load_timing or LoadTimingLog(None)
        self._clock = clock
        self._cache_factory = cache_factory

    def _record_daily_done(self) -> None:
        self._record_step("daily refs done")

    def _emit_history_progress(self, earliest_ms: int) -> None:
        if not self._cancellation_event.is_set():
            self.history_progress.emit(self._request, earliest_ms)

    def _record_step(self, step: str) -> None:
        self._load_timing.record(
            self._request.generation,
            self._request.symbol,
            self._request.timeframe.value,
            step,
            self._request.requested_at,
        )

    def run(self) -> None:
        try:
            self._record_step("worker started")
            check_cancelled(self._cancellation_event)
            provider = self._provider_factory(
                self._request.connection,
                self._credential_store,
            )
            self._record_step("provider ready")
            aggregator = self._registry.aggregator(self._request.connection, provider)
            now = self._clock()
            with self._cache_factory(self._db_path, registry=self._registry) as cache:
                try:
                    series = self._fetch_chart_series(aggregator, cache, now)
                except BasisReset:
                    # Paged timeframe reset for a new adjustment basis: cold reload recent-first.
                    series = self._fetch_chart_series(aggregator, cache, now)
            check_cancelled(self._cancellation_event)
            # Built off the UI thread; rendering reuses the cached arrays.
            series_arrays(series)
            self._record_step("history fetched")
            self.finished.emit(self._request, series)
        except SyncCancelled:
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                request = self._request
                context = ErrorContext(
                    f"Loading {request.symbol} {request.timeframe.value} history",
                )
                self.error.emit(request, report_error(_LOGGER, exc, context))
        finally:
            self.completed.emit()

    def _fetch_chart_series(
        self,
        aggregator: Aggregator,
        cache: Cache,
        now: datetime,
    ) -> OHLCVSeries:
        symbol = self._request.symbol
        timeframe = self._request.timeframe
        cache_namespace = self._request.cache_namespace
        hours = aggregator.trading_hours(symbol)
        history_end = history_policy.history_end(timeframe, aggregator, now)
        history_start = (
            self._request.history_start
            if self._request.history_start is not None
            else history_policy.history_start(timeframe, aggregator, history_end, hours)
        )
        recent_start = history_policy.recent_history_start(
            timeframe,
            history_start,
            history_end,
            self._request.lookback_bars,
            hours=hours,
        )
        if history_policy.needs_history_backfill(
            aggregator,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            history_start,
            recent_start,
        ):
            recent = bar_sync.fetch_series_with_concurrent_references(
                aggregator,
                self._db_path,
                cache,
                cache_namespace,
                symbol,
                timeframe,
                now,
                history_start=recent_start,
                cancellation_event=self._cancellation_event,
                on_references_done=self._record_daily_done,
                cache_factory=self._cache_factory,
            )
            check_cancelled(self._cancellation_event)
            self._record_step("recent fetched")
            if recent.bars:
                series_arrays(recent)
                self.recent_ready.emit(self._request, recent)
            with background_requests(self._cancellation_event):
                return bar_sync.fetch_series(
                    aggregator,
                    cache,
                    cache_namespace,
                    symbol,
                    timeframe,
                    now,
                    history_start=history_start,
                    cancellation_event=self._cancellation_event,
                    on_history_progress=self._emit_history_progress,
                )
        return bar_sync.fetch_series_with_concurrent_references(
            aggregator,
            self._db_path,
            cache,
            cache_namespace,
            symbol,
            timeframe,
            now,
            history_start=history_start,
            cancellation_event=self._cancellation_event,
            on_references_done=self._record_daily_done,
            cache_factory=self._cache_factory,
        )


class OlderHistoryWorker(QObject):
    """Loads history older than the displayed series at background priority."""

    finished: pyqtSignal = pyqtSignal(object, object, str)
    error: pyqtSignal = pyqtSignal(object, str)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        db_path: str,
        credential_store: CredentialStore,
        request: ChartLoadRequest,
        displayed_start: datetime,
        displayed_end: datetime,
        bars_wanted: int,
        cancellation_event: threading.Event,
        *,
        provider_factory: ProviderFactory,
        registry: ProviderRegistry,
        clock: Callable[[], datetime] = _utc_now,
        cache_factory: Callable[..., Cache] = Cache,
    ) -> None:
        super().__init__()
        self._db_path = db_path
        self._registry = registry
        self._credential_store = credential_store
        self._provider_factory = provider_factory
        self._request = request
        self._displayed_start = displayed_start
        self._displayed_end = displayed_end
        self._bars_wanted = bars_wanted
        self._cancellation_event = cancellation_event
        self._clock = clock
        self._cache_factory = cache_factory

    def run(self) -> None:
        request = self._request
        try:
            check_cancelled(self._cancellation_event)
            aggregator = self._registry.aggregator(
                request.connection,
                self._provider_factory(request.connection, self._credential_store),
            )
            with background_requests(self._cancellation_event), self._cache_factory(
                self._db_path, registry=self._registry
            ) as cache:
                series, outcome = bar_sync.fetch_older_history(
                    aggregator,
                    cache,
                    request.cache_namespace,
                    request.symbol,
                    request.timeframe,
                    self._displayed_start,
                    self._displayed_end,
                    self._bars_wanted,
                    self._clock(),
                    self._cancellation_event,
                )
            check_cancelled(self._cancellation_event)
            if series is not None:
                series_arrays(series)
            self.finished.emit(request, series, outcome)
        except SyncCancelled:
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                context = ErrorContext(
                    f"Loading older {request.symbol} {request.timeframe.value} history",
                )
                self.error.emit(request, report_error(_LOGGER, exc, context))
        finally:
            self.completed.emit()


class LiveRefreshWorker(QObject):
    """Polls the displayed chart's newest bars while keeping older panned history."""

    finished: pyqtSignal = pyqtSignal(object, object, object)
    error: pyqtSignal = pyqtSignal(object, object)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        db_path: str,
        credential_store: CredentialStore,
        request: ChartLoadRequest,
        displayed: OHLCVSeries,
        cancellation_event: threading.Event,
        log_errors: bool,
        *,
        provider_factory: ProviderFactory,
        registry: ProviderRegistry,
        clock: Callable[[], datetime] = _utc_now,
        cache_factory: Callable[..., Cache] = Cache,
    ) -> None:
        super().__init__()
        self._db_path = db_path
        self._registry = registry
        self._credential_store = credential_store
        self._provider_factory = provider_factory
        self._request = request
        self._displayed = displayed
        self._cancellation_event = cancellation_event
        self._log_errors = log_errors
        self._clock = clock
        self._cache_factory = cache_factory

    def run(self) -> None:
        request = self._request
        displayed_start = self._displayed.bars[0].timestamp
        try:
            check_cancelled(self._cancellation_event)
            aggregator = self._registry.aggregator(
                request.connection,
                self._provider_factory(request.connection, self._credential_store),
            )
            now = self._clock()
            with background_requests(self._cancellation_event), self._cache_factory(
                self._db_path, registry=self._registry
            ) as cache:
                try:
                    series: OHLCVSeries | None = bar_sync.fetch_series_with_concurrent_references(
                        aggregator,
                        self._db_path,
                        cache,
                        request.cache_namespace,
                        request.symbol,
                        request.timeframe,
                        now,
                        cancellation_event=self._cancellation_event,
                        cache_factory=self._cache_factory,
                    )
                except BasisReset:
                    series = None
                displayed_start_ms = datetime_to_ms(displayed_start)
                if series is not None and (
                    not series.bars or series.bars[0].timestamp != displayed_start
                ):
                    coverage = cache.get_bar_fetch_coverage(
                        request.cache_namespace,
                        request.symbol,
                        request.timeframe,
                    )
                    if coverage is None or coverage[0] > displayed_start_ms:
                        series = None
                    else:
                        history_end = history_policy.history_end(
                            request.timeframe, aggregator, now,
                        )
                        if not request.timeframe.is_intraday:
                            history_end = daily_read_end(
                                aggregator.trading_hours(request.symbol), history_end,
                            )
                        series = aggregator.series(
                            request.symbol,
                            request.timeframe,
                            cache.get_bars(
                                request.cache_namespace,
                                request.symbol,
                                request.timeframe,
                                displayed_start_ms,
                                datetime_to_ms(history_end),
                            ),
                        )
            check_cancelled(self._cancellation_event)
            if series is not None:
                series_arrays(series)
            self.finished.emit(request, self._displayed, series)
        except SyncCancelled:
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                if self._log_errors:
                    context = ErrorContext(
                        f"Refreshing the newest {request.symbol} "
                        f"{request.timeframe.value} bars",
                    )
                    report_error(_LOGGER, exc, context)
                self.error.emit(request, self._displayed)
        finally:
            self.completed.emit()
