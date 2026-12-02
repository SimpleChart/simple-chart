"""
app/provider_session.py

Startup provider routing, credential preflight availability, asynchronous
connection validation, and runtime provider route switching.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from app.bar_comparison import BarComparisonService
from app.errors import ErrorContext, report_error
from data.bar_sync import SyncCancelled, check_cancelled
from data.cache import Cache
from data.provider import ProviderAvailability, ProviderConfigurationError
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.credentials import (
    CredentialStore,
    CredentialStoreAccess,
    initialize_keyring_credential_store,
)
from data.provider.registry import ProviderRegistry
from data.provider.routing import CapabilityRouter, DataRoute
from data.provider.spec import Capability

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartupRoutes:
    selected: DataRoute
    fallback: DataRoute
    fallback_reason: str | None


def provider_availability_by_name(
    connections: Iterable[ProviderConnection],
    credential_access: CredentialStoreAccess,
    registry: ProviderRegistry,
) -> dict[str, ProviderAvailability]:
    return {
        connection.provider_name: registry.provider_availability(
            connection.provider_name,
            credential_access,
        )
        for connection in connections
    }


def build_startup_routes(
    cache: Cache,
    connection_id: str,
    credential_store: CredentialStore,
    availability_by_name: Mapping[str, ProviderAvailability],
    registry: ProviderRegistry,
) -> StartupRoutes:
    selected_connection = cache.get_provider_connection(connection_id)
    if selected_connection is None:
        raise ValueError(f"Unknown provider connection: {connection_id}")

    fallback_connection = cache.get_provider_connection(registry.fallback_connection_id)
    if fallback_connection is None:
        raise RuntimeError(
            f"The {registry.fallback_provider.display_name} connection is not configured."
        )
    fallback_availability = availability_by_name.get(fallback_connection.provider_name)
    if fallback_availability is None or not fallback_availability.available:
        reason = (
            "Provider availability was not checked."
            if fallback_availability is None
            else fallback_availability.reason
        )
        raise ProviderConfigurationError(
            f"{fallback_connection.display_name} is unavailable: {reason}"
        )

    fallback_route = DataRoute(
        registry.aggregator(
            fallback_connection,
            registry.create_provider(fallback_connection, credential_store),
        ),
        fallback_connection,
        registry,
    )
    if selected_connection.connection_id == registry.fallback_connection_id:
        return StartupRoutes(fallback_route, fallback_route, None)

    selected_availability = availability_by_name.get(selected_connection.provider_name)
    if selected_availability is None or not selected_availability.available:
        reason = (
            "Provider availability was not checked."
            if selected_availability is None
            else selected_availability.reason
        )
        return StartupRoutes(
            fallback_route,
            fallback_route,
            f"{selected_connection.display_name} is unavailable: {reason}",
        )

    try:
        selected_provider = registry.create_provider(
            selected_connection, credential_store,
        )
    except ProviderConfigurationError as exc:
        context = ErrorContext(f"Connecting to {selected_connection.display_name}")
        return StartupRoutes(
            fallback_route,
            fallback_route,
            report_error(_LOGGER, exc, context),
        )
    return StartupRoutes(
        DataRoute(
            registry.aggregator(selected_connection, selected_provider),
            selected_connection,
            registry,
        ),
        fallback_route,
        None,
    )


class ProviderValidationWorker(QObject):
    finished: pyqtSignal = pyqtSignal()
    error: pyqtSignal = pyqtSignal(str)
    completed: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        provider: DataProvider,
        provider_name: str,
        cancellation_event: threading.Event | None = None,
    ) -> None:
        super().__init__()
        self._provider = provider
        self._provider_name = provider_name
        self._cancellation_event = cancellation_event or threading.Event()

    def run(self) -> None:
        try:
            check_cancelled(self._cancellation_event)
            self._provider.check_connection()
            check_cancelled(self._cancellation_event)
            self.finished.emit()
        except SyncCancelled:
            pass
        except Exception as exc:
            if not self._cancellation_event.is_set():
                context = ErrorContext(f"Testing {self._provider_name}")
                self.error.emit(report_error(_LOGGER, exc, context))
        finally:
            self.completed.emit()


class ProviderSession(QObject):
    """
    Owns the active CapabilityRouter, credential preflight state, and async
    provider connection validation. Implements _BackgroundComponent.
    """

    route_committed: pyqtSignal = pyqtSignal(object)
    activation_failed: pyqtSignal = pyqtSignal(str, str)
    status_message: pyqtSignal = pyqtSignal(str, int)
    status_cleared: pyqtSignal = pyqtSignal()
    idle: pyqtSignal = pyqtSignal()

    def __init__(
        self,
        cache: Cache,
        registry: ProviderRegistry,
        provider_connection_id: str | None = None,
        *,
        credential_initializer: object = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._cache = cache
        self._registry = registry
        self._stopped = False

        connection_id = (
            provider_connection_id
            if provider_connection_id is not None
            else cache.get_active_provider_connection_id()
        )
        if (
            provider_connection_id is None
            and cache.get_provider_connection(connection_id) is None
        ):
            connection_id = registry.fallback_connection_id

        initializer = (
            initialize_keyring_credential_store
            if credential_initializer is None
            else credential_initializer
        )
        assert callable(initializer)
        self.credential_access: CredentialStoreAccess = initializer(registry=registry)
        self.credential_store: CredentialStore = self.credential_access.store
        self.availability: dict[str, ProviderAvailability] = provider_availability_by_name(
            cache.get_provider_connections(),
            self.credential_access,
            registry,
        )
        startup_routes = build_startup_routes(
            cache,
            connection_id,
            self.credential_store,
            self.availability,
            registry,
        )
        self.router = CapabilityRouter(startup_routes.selected, startup_routes.fallback)
        self.startup_fallback_reason = startup_routes.fallback_reason

        self._validation_thread: QThread | None = None
        self._validation_worker: ProviderValidationWorker | None = None
        self._validation_cancellation_event: threading.Event | None = None
        self._pending_route: DataRoute | None = None

    @property
    def selected_route(self) -> DataRoute:
        return self.router.selected_route

    @property
    def busy(self) -> bool:
        return self._validation_thread is not None

    @property
    def validating(self) -> bool:
        return self._validation_thread is not None

    def route_for_symbol(self, symbol: str) -> DataRoute:
        return self.router.route(Capability.BARS, symbol)

    def make_comparison_service(self) -> BarComparisonService:
        return BarComparisonService(
            self.credential_store,
            self._cache.get_provider_connections(),
            self.availability,
            provider_factory=self._registry.create_provider,
            registry=self._registry,
            preferred_connection_id=self.selected_route.connection.connection_id,
        )

    def request_activation(self, connection_id: str) -> None:
        if self._stopped or self._validation_thread is not None:
            return
        connection = self._cache.get_provider_connection(connection_id)
        if connection is None:
            raise RuntimeError(f"Unknown provider connection: {connection_id}")

        if connection.connection_id == self._registry.fallback_connection_id:
            self.route_committed.emit(self.router.fallback_route)
            return

        availability = self.availability.get(connection.provider_name)
        if availability is None or not availability.available:
            reason = (
                "Provider availability was not checked."
                if availability is None
                else availability.reason
            )
            self.status_message.emit(
                f"Could not activate {connection.display_name}: {reason}",
                10_000,
            )
            return

        try:
            provider = self._registry.create_provider(connection, self.credential_store)
        except Exception as exc:
            context = ErrorContext(f"Configuring {connection.display_name}")
            message = report_error(_LOGGER, exc, context)
            self.activation_failed.emit(
                connection.display_name,
                f"Could not configure {connection.display_name}.\n\n{message}",
            )
            return

        self._pending_route = DataRoute(
            self._registry.aggregator(connection, provider),
            connection,
            self._registry,
        )
        cancellation_event = threading.Event()
        worker = ProviderValidationWorker(
            provider,
            connection.display_name,
            cancellation_event,
        )
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_validation_done)
        worker.error.connect(self._on_validation_error)
        worker.completed.connect(thread.quit)
        worker.completed.connect(worker.deleteLater)
        thread.finished.connect(self._on_validation_thread_finished)

        self._validation_thread = thread
        self._validation_worker = worker
        self._validation_cancellation_event = cancellation_event
        self.status_message.emit(f"Testing {connection.display_name}...", 0)
        thread.start()

    def stop(self) -> None:
        self._stopped = True
        if self._validation_cancellation_event is not None:
            self._validation_cancellation_event.set()
        if self._validation_thread is None:
            self._pending_route = None

    def _on_validation_done(self) -> None:
        if self._stopped:
            return
        route = self._pending_route
        self._pending_route = None
        if route is not None:
            self.route_committed.emit(route)

    def _on_validation_error(self, message: str) -> None:
        if self._stopped:
            return
        route = self._pending_route
        self._pending_route = None
        self.status_cleared.emit()
        display_name = (
            route.connection.display_name
            if route is not None
            else "the selected provider"
        )
        self.activation_failed.emit(
            display_name,
            f"Could not activate {display_name}.\n\n{message}",
        )

    def _on_validation_thread_finished(self) -> None:
        thread = self._validation_thread
        if thread is None:
            return
        thread.deleteLater()
        self._validation_thread = None
        self._validation_worker = None
        self._validation_cancellation_event = None
        if self._stopped:
            self._pending_route = None
        self.idle.emit()
