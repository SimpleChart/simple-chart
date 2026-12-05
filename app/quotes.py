"""
app/quotes.py

Watchlist snapshot and Level 1 quote polling with per-route stale-response
filtering and cached company-name reference resolution.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal

from app.errors import ErrorContext, report_error
from data.aggregator import Aggregator
from data.bar_sync import SyncCancelled, check_cancelled
from data.cache import Cache
from data.models import Level1Quote, MarketSnapshot
from data.provider.base import RequestCancelledError, cancellable_requests
from data.provider.config import ProviderConnection
from data.provider.registry import ProviderRegistry
from data.provider.routing import CapabilityRouter, DataRoute
from data.provider.spec import Capability

_LOGGER = logging.getLogger(__name__)

SNAPSHOT_REFRESH_MS = 60_000
ASSET_REFERENCE_MAX_AGE = timedelta(days=30)
ASSET_REFERENCE_RETRY_DELAY = timedelta(hours=1)


def _utc_now() -> datetime:
    return datetime.now(tz=timezone.utc)


@dataclass(frozen=True)
class SnapshotBatch:
    aggregator: Aggregator
    symbols: list[str]


@dataclass(frozen=True)
class QuoteRouteIdentity:
    connection: ProviderConnection
    generation: int


@dataclass(frozen=True)
class SnapshotRequest:
    membership_revision: int
    routes: tuple[tuple[str, QuoteRouteIdentity], ...]


@dataclass(frozen=True)
class Level1Request:
    symbol: str
    symbol_generation: int
    route: QuoteRouteIdentity


def resolve_company_name(
    cache: Cache,
    company_name_aggregator: Aggregator,
    symbol: str,
    now: datetime,
    refresh_reference: bool,
    known_reference_name: str | None = None,
    *,
    source: str | None = None,
    cancellation_event: threading.Event | None = None,
) -> str | None:
    reference = cache.get_asset_reference(symbol, source=source)
    if (
        reference is not None
        and reference.refreshed_at >= now - ASSET_REFERENCE_MAX_AGE
    ):
        return reference.company_name
    if not refresh_reference:
        return (
            reference.company_name
            if reference is not None
            else normalized_company_name(known_reference_name)
        )

    company_name = normalized_company_name(known_reference_name)
    if company_name is None:
        company_name = normalized_company_name(
            company_name_aggregator.fetch_company_name(symbol)
        )
    check_cancelled(cancellation_event)
    if company_name is not None:
        cache.put_asset_reference(symbol, company_name, now, source=source)
        return company_name
    return None if reference is None else reference.company_name


def asset_reference_refresh_due(
    cache: Cache,
    symbol: str,
    now: datetime,
    last_attempt: datetime | None,
    *,
    source: str | None = None,
) -> bool:
    reference = cache.get_asset_reference(symbol, source=source)
    if (
        reference is not None
        and reference.refreshed_at >= now - ASSET_REFERENCE_MAX_AGE
    ):
        return False
    return (
        last_attempt is None
        or last_attempt <= now - ASSET_REFERENCE_RETRY_DELAY
    )


def normalized_company_name(name: str | None) -> str | None:
    if name is None:
        return None
    normalized = name.strip()
    return normalized or None


class SnapshotWorker(QObject):
    finished: pyqtSignal = pyqtSignal(object, object)
    error: pyqtSignal = pyqtSignal(object, str)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        batches: list[SnapshotBatch],
        request: SnapshotRequest,
        cancellation_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._batches = list(batches)
        self._request = request
        self._cancellation_event = cancellation_event or threading.Event()

    def run(self) -> None:
        try:
            snapshots: dict[str, MarketSnapshot] = {}
            for batch in self._batches:
                check_cancelled(self._cancellation_event)
                snapshots.update(batch.aggregator.fetch_snapshots(batch.symbols))
            check_cancelled(self._cancellation_event)
            self.finished.emit(self._request, snapshots)
        except SyncCancelled:
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                context = ErrorContext("Loading watchlist quotes")
                self.error.emit(self._request, report_error(_LOGGER, exc, context))
        finally:
            self.completed.emit()


class Level1Worker(QObject):
    finished: pyqtSignal = pyqtSignal(object, object)
    error: pyqtSignal = pyqtSignal(object, str)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        aggregator: Aggregator,
        company_name_aggregator: Aggregator,
        db_path: str,
        request: Level1Request,
        refresh_reference: bool,
        now: datetime,
        cancellation_event: threading.Event | None = None,
        *,
        registry: ProviderRegistry,
        company_name_source: str | None = None,
        cache_factory: Callable[..., Cache] = Cache,
    ) -> None:
        super().__init__()
        self._aggregator = aggregator
        self._company_name_aggregator = company_name_aggregator
        self._company_name_source = company_name_source
        self._db_path = db_path
        self._registry = registry
        self._request = request
        self._refresh_reference = refresh_reference
        self._now = now
        self._cancellation_event = cancellation_event or threading.Event()
        self._cache_factory = cache_factory

    def run(self) -> None:
        try:
            check_cancelled(self._cancellation_event)
            with (
                cancellable_requests(self._cancellation_event),
                self._cache_factory(self._db_path, registry=self._registry) as cache,
            ):
                check_cancelled(self._cancellation_event)
                quote = self._aggregator.fetch_level1(self._request.symbol)
                check_cancelled(self._cancellation_event)
                if quote is not None:
                    known_reference_name = (
                        quote.company_name
                        if self._aggregator is self._company_name_aggregator
                        else None
                    )
                    company_name = resolve_company_name(
                        cache,
                        self._company_name_aggregator,
                        self._request.symbol,
                        self._now,
                        self._refresh_reference,
                        known_reference_name,
                        source=self._company_name_source,
                        cancellation_event=self._cancellation_event,
                    )
                    check_cancelled(self._cancellation_event)
                    if company_name != quote.company_name:
                        quote = replace(quote, company_name=company_name)
            self.finished.emit(self._request, quote)
        except (SyncCancelled, RequestCancelledError):
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                request = self._request
                context = ErrorContext(f"Loading the {request.symbol} quote")
                self.error.emit(request, report_error(_LOGGER, exc, context))
        finally:
            self.completed.emit()


class QuoteFeed(QObject):
    """
    Coordinates periodic and on-demand watchlist snapshots and Level 1 quotes.
    Implements _BackgroundComponent (busy, idle, stop).
    """

    snapshots_ready: pyqtSignal = pyqtSignal(dict)
    level1_ready: pyqtSignal = pyqtSignal(object)
    status_message: pyqtSignal = pyqtSignal(str, int)
    idle: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        db_path: str,
        cache: Cache,
        router: CapabilityRouter,
        registry: ProviderRegistry,
        *,
        get_watchlist_symbols: Callable[[], list[str]],
        get_active_symbol: Callable[[], str | None],
        clock: Callable[[], datetime] = _utc_now,
        cache_factory: Callable[..., Cache] = Cache,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._db_path = db_path
        self._cache = cache
        self._router = router
        self._registry = registry
        self._get_watchlist_symbols = get_watchlist_symbols
        self._get_active_symbol = get_active_symbol
        self._clock = clock
        self._cache_factory = cache_factory
        self._stopped = False

        self._snapshot_thread: QThread | None = None
        self._snapshot_worker: SnapshotWorker | None = None
        self._snapshot_request: SnapshotRequest | None = None
        self._snapshot_cancellation_event: threading.Event | None = None
        self._snapshot_refresh_pending = False
        self._watchlist_membership_revision = 0

        self._level1_thread: QThread | None = None
        self._level1_worker: Level1Worker | None = None
        self._level1_request: Level1Request | None = None
        self._level1_cancellation_event: threading.Event | None = None
        self._level1_refresh_pending = False
        self._level1_symbol: str | None = None
        self._level1_symbol_generation = 0
        self._quote_route_generation = 0
        self._asset_reference_refresh_attempts: dict[tuple[ProviderConnection, str], datetime] = {}
        self._level1_reference_attempt: tuple[tuple[ProviderConnection, str], datetime] | None = None
        self._details_quote: tuple[Level1Request, Level1Quote] | None = None

        self._timer = QTimer(self)
        self._timer.setInterval(SNAPSHOT_REFRESH_MS)
        self._timer.timeout.connect(self.refresh_snapshots)
        self._timer.timeout.connect(self.refresh_level1)

    @property
    def busy(self) -> bool:
        return self._snapshot_thread is not None or self._level1_thread is not None

    @property
    def current_symbol(self) -> str | None:
        return self._level1_symbol

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._stopped = True
        self._snapshot_refresh_pending = False
        self._level1_refresh_pending = False
        if self._timer.isActive():
            self._timer.stop()
        if self._snapshot_cancellation_event is not None:
            self._snapshot_cancellation_event.set()
        if self._level1_cancellation_event is not None:
            self._level1_cancellation_event.set()

    def note_watchlist_changed(self) -> None:
        self._watchlist_membership_revision += 1

    def note_route_committed(
        self,
        symbol: str | None,
        previous_quote: DataRoute | None,
        previous_name: DataRoute | None,
    ) -> bool:
        """Advance route generation; return True if company-name route changed for symbol."""
        self._quote_route_generation += 1
        if symbol is None:
            return False
        quote_route = self._router.route(Capability.LEVEL1, symbol)
        name_route = self._router.route(Capability.COMPANY_NAME, symbol)
        if quote_route is not previous_quote or name_route is not previous_name:
            self._level1_symbol_generation += 1
            if self._level1_cancellation_event is not None:
                self._level1_cancellation_event.set()
        return name_route is not previous_name

    def clear_stale_details_quote(self) -> bool:
        """Drop cached details quote when it no longer matches the active symbol/route."""
        if self._details_quote is not None and not self.is_current_level1_request(self._details_quote[0]):
            self._details_quote = None
            return True
        return False

    def current_details_quote(self) -> Level1Quote | None:
        latest = self._details_quote
        if latest is not None and self.is_current_level1_request(latest[0]):
            return latest[1]
        return None

    def route_identity(
        self, symbol: str, capability: Capability = Capability.LEVEL1,
    ) -> QuoteRouteIdentity:
        route = self._router.route(capability, symbol)
        return QuoteRouteIdentity(
            route.connection,
            0 if route is self._router.fallback_route else self._quote_route_generation,
        )

    def make_snapshot_request(self) -> SnapshotRequest:
        return SnapshotRequest(
            self._watchlist_membership_revision,
            tuple(
                (symbol, self.route_identity(symbol, Capability.SNAPSHOTS))
                for symbol in sorted(self._get_watchlist_symbols())
            ),
        )

    def is_current_level1_request(self, request: Level1Request) -> bool:
        return (
            not self._stopped
            and request.symbol == self._get_active_symbol()
            and request.symbol_generation == self._level1_symbol_generation
            and request.route == self.route_identity(request.symbol)
        )

    def refresh_snapshots(self) -> None:
        if self._stopped:
            return
        request = self.make_snapshot_request()
        if self._snapshot_thread is not None:
            if request != self._snapshot_request:
                self._snapshot_refresh_pending = True
            return
        self._snapshot_refresh_pending = False
        symbols = self._get_watchlist_symbols()
        if not symbols:
            return

        symbols_by_namespace: dict[str, tuple[Aggregator, list[str]]] = {}
        for symbol in symbols:
            route = self._router.route(Capability.SNAPSHOTS, symbol)
            existing = symbols_by_namespace.get(route.cache_namespace)
            if existing is None:
                symbols_by_namespace[route.cache_namespace] = (route.aggregator, [symbol])
            else:
                existing[1].append(symbol)
        cancellation_event = threading.Event()
        worker = SnapshotWorker(
            [
                SnapshotBatch(aggregator, batch_symbols)
                for aggregator, batch_symbols in symbols_by_namespace.values()
            ],
            request,
            cancellation_event,
        )
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self.on_snapshots)
        worker.error.connect(self.on_snapshot_error)
        worker.completed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        thread.finished.connect(self._on_snapshot_thread_finished)

        self._snapshot_request = request
        self._snapshot_thread = thread
        self._snapshot_worker = worker
        self._snapshot_cancellation_event = cancellation_event
        thread.start()

    def on_snapshots(
        self,
        request: SnapshotRequest,
        snapshots: dict[str, MarketSnapshot],
    ) -> None:
        if (
            self._stopped
            or request.membership_revision != self._watchlist_membership_revision
        ):
            return
        current_symbols = set(self._get_watchlist_symbols())
        routes = dict(request.routes)
        filtered = {
            symbol: snapshot.change_percent
            for symbol, snapshot in snapshots.items()
            if symbol in current_symbols
            and routes.get(symbol) == self.route_identity(symbol, Capability.SNAPSHOTS)
        }
        self.snapshots_ready.emit(filtered)

    def on_snapshot_error(self, request: SnapshotRequest, message: str) -> None:
        if self._stopped or request != self.make_snapshot_request():
            return
        self.status_message.emit(f"Watchlist quotes unavailable: {message}", 5000)

    def refresh_level1(self) -> None:
        if self._stopped:
            return
        symbol = self._get_active_symbol()
        if symbol != self._level1_symbol:
            self._level1_symbol = symbol
            self._level1_symbol_generation += 1
            if self._level1_cancellation_event is not None:
                self._level1_cancellation_event.set()
        if symbol is None:
            return
        request = Level1Request(
            symbol, self._level1_symbol_generation, self.route_identity(symbol),
        )
        if self._level1_thread is not None:
            if request != self._level1_request:
                self._level1_refresh_pending = True
            return
        self._level1_refresh_pending = False
        route = self._router.route(Capability.LEVEL1, symbol)
        company_name_route = self._router.route(Capability.COMPANY_NAME, symbol)
        company_name_source = company_name_route.connection.provider_name
        now = self._clock()
        reference_key = (company_name_route.connection, symbol)
        last_attempt = self._asset_reference_refresh_attempts.get(reference_key)
        refresh_reference = asset_reference_refresh_due(
            self._cache, symbol, now, last_attempt, source=company_name_source,
        )
        self._level1_reference_attempt = (reference_key, now) if refresh_reference else None
        cancellation_event = threading.Event()
        worker = Level1Worker(
            route.aggregator,
            company_name_route.aggregator,
            self._db_path,
            request,
            refresh_reference,
            now,
            cancellation_event,
            registry=self._registry,
            company_name_source=company_name_source,
            cache_factory=self._cache_factory,
        )
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self.on_level1)
        worker.error.connect(self.on_level1_error)
        worker.completed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        thread.finished.connect(self._on_level1_thread_finished)

        self._level1_request = request
        self._level1_thread = thread
        self._level1_worker = worker
        self._level1_cancellation_event = cancellation_event
        thread.start()

    def on_level1(self, request: Level1Request, quote: Level1Quote | None) -> None:
        if (
            not self.is_current_level1_request(request)
            or quote is None
            or quote.symbol != request.symbol
        ):
            return
        self._details_quote = (request, quote)
        self.level1_ready.emit(quote)

    def on_level1_error(self, request: Level1Request, message: str) -> None:
        if not self.is_current_level1_request(request):
            return
        self.status_message.emit(f"Quote unavailable: {message}", 5000)

    def _on_snapshot_thread_finished(self) -> None:
        thread = self._snapshot_thread
        assert thread is not None
        thread.deleteLater()
        self._snapshot_thread = None
        self._snapshot_worker = None
        self._snapshot_request = None
        self._snapshot_cancellation_event = None
        if self._snapshot_refresh_pending and not self._stopped:
            self.refresh_snapshots()
        if not self.busy:
            self.idle.emit()

    def _on_level1_thread_finished(self) -> None:
        thread = self._level1_thread
        assert thread is not None
        thread.deleteLater()
        self._level1_thread = None
        self._level1_worker = None
        self._level1_request = None
        if (
            self._level1_reference_attempt is not None
            and self._level1_cancellation_event is not None
            and not self._level1_cancellation_event.is_set()
        ):
            key, attempted_at = self._level1_reference_attempt
            self._asset_reference_refresh_attempts[key] = attempted_at
        self._level1_reference_attempt = None
        self._level1_cancellation_event = None
        if self._level1_refresh_pending and not self._stopped:
            self.refresh_level1()
        if not self.busy:
            self.idle.emit()
