from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
import logging
from statistics import median
from typing import Literal

from data.aggregator import SYNTHESIZED_TIMEFRAMES
from data.calendar import bar_session_key
from data.errors import describe
from data.models import Bar, Timeframe
from data.provider import (
    ProviderAvailability,
    ProviderConfigurationError,
)
from data.provider.base import (
    DataProvider,
    MarketDataEntitlementError,
    UnsupportedTimeframeError,
)
from data.provider.config import ProviderConnection
from data.provider.credentials import CredentialStore
from data.provider.registry import ProviderRegistry
from data.provider.spec import Capability, NamespaceSpec, ProviderSpec
from data.session import daily_date_start, first_session_open_at_or_after
from data.trading_hours import TradingHours


BarField = Literal["open", "high", "low", "close", "volume"]
ProviderFactory = Callable[[ProviderConnection, CredentialStore], DataProvider]

_PRICE_FIELDS: tuple[BarField, ...] = ("open", "high", "low", "close")
_BAR_FIELDS: tuple[BarField, ...] = (*_PRICE_FIELDS, "volume")
_LOGGER = logging.getLogger(__name__)
_CELL_RELATIVE_TOLERANCE = 0.0001
_CELL_ABSOLUTE_TOLERANCE = 0.01
_CORROBORATION_RELATIVE_TOLERANCE = 0.01
_CORROBORATION_DIRECTION_RATIO = 3.0


def _never_cancel() -> bool:
    return False


class BarComparisonRowKind(StrEnum):
    CACHED_ORIGIN = "cached_origin"
    REFRESHED_ORIGIN = "refreshed_origin"
    CORROBORATION = "corroboration"


@dataclass(frozen=True)
class BarComparisonRow:
    source_namespace: str
    label: str
    kind: BarComparisonRowKind
    bar: Bar | None
    error: str | None = None
    adjustment_basis_difference: bool = False


@dataclass(frozen=True)
class BarFieldSuggestion:
    field: BarField
    cached_value: float | int
    refreshed_value: float | int
    corroborating_sources: tuple[str, ...]


@dataclass(frozen=True)
class BarComparisonResult:
    rows: tuple[BarComparisonRow, ...]
    suggestions: tuple[BarFieldSuggestion, ...]
    origin_unchanged: bool


@dataclass(frozen=True)
class _SourceRequest:
    namespace: str
    label: str
    connection: ProviderConnection | None
    kind: BarComparisonRowKind


class BarComparisonService:
    def __init__(
        self,
        credential_store: CredentialStore,
        provider_connections: Sequence[ProviderConnection],
        provider_availability: Mapping[str, ProviderAvailability],
        provider_factory: ProviderFactory | None = None,
        preferred_connection_id: str | None = None,
        *,
        registry: ProviderRegistry,
    ) -> None:
        self._registry = registry
        self._credential_store = credential_store
        self._connections = {
            connection.connection_id: connection for connection in provider_connections
        }
        self._availability = dict(provider_availability)
        self._provider_factory = registry.create_provider if provider_factory is None else provider_factory
        self._preferred_connection_id = preferred_connection_id

    def compare(
        self,
        origin_namespace: str,
        symbol: str,
        timeframe: Timeframe,
        cached_bar: Bar,
        should_cancel: Callable[[], bool] = _never_cancel,
    ) -> BarComparisonResult:
        if timeframe in SYNTHESIZED_TIMEFRAMES:
            raise ValueError(
                f"{timeframe.value} bars are synthesized and cannot be compared "
                "directly with provider bars."
            )

        origin_label = self._registry.namespace_label(origin_namespace)
        origin_hours = self._registry.trading_hours_for_namespace(origin_namespace, symbol)
        target_key = bar_session_key(cached_bar.timestamp, timeframe, origin_hours)
        requests = self._source_requests(origin_namespace, origin_label, symbol)
        rows: list[BarComparisonRow] = [
            BarComparisonRow(
                origin_namespace,
                f"Cached {origin_label}",
                BarComparisonRowKind.CACHED_ORIGIN,
                cached_bar,
            )
        ]
        for request in requests:
            if should_cancel():
                raise InterruptedError
            rows.append(
                self._fetch_source(request, symbol, timeframe, cached_bar.timestamp, target_key)
            )

        refreshed_bar = next(
            row.bar
            for row in rows
            if row.kind == BarComparisonRowKind.REFRESHED_ORIGIN
        )
        reference = cached_bar if refreshed_bar is None else refreshed_bar
        for index, row in enumerate(rows):
            if row.kind != BarComparisonRowKind.CORROBORATION or row.bar is None:
                continue
            rows[index] = replace(
                row,
                adjustment_basis_difference=_has_adjustment_basis_difference(
                    reference,
                    row.bar,
                ),
            )

        suggestions = (
            ()
            if refreshed_bar is None
            else _build_suggestions(cached_bar, refreshed_bar, rows)
        )
        return BarComparisonResult(
            rows=tuple(rows),
            suggestions=suggestions,
            origin_unchanged=refreshed_bar is not None and not suggestions,
        )

    def _source_requests(
        self, origin_namespace: str, origin_label: str, symbol: str,
    ) -> list[_SourceRequest]:
        origin_connection = None
        corroboration: list[_SourceRequest] = []
        for spec in self._registry.providers.values():
            if Capability.BARS not in spec.capabilities or not spec.serves_symbol(symbol):
                continue
            namespaces = [
                namespace for namespace in spec.namespaces
                if namespace.comparable or namespace.namespace == origin_namespace
            ]
            if not namespaces:
                continue
            origin = next(
                (namespace for namespace in namespaces if namespace.namespace == origin_namespace),
                None,
            )
            connection = self._comparison_connection(spec, origin)
            if connection is None:
                continue
            for namespace in namespaces:
                variant = self._registry.connection_variant(connection, namespace)
                if namespace is origin:
                    origin_connection = variant
                else:
                    corroboration.append(_SourceRequest(
                        namespace.namespace,
                        namespace.label,
                        variant,
                        BarComparisonRowKind.CORROBORATION,
                    ))

        return [
            _SourceRequest(
                origin_namespace,
                f"Refreshed {origin_label}",
                origin_connection,
                BarComparisonRowKind.REFRESHED_ORIGIN,
            ),
            *corroboration,
        ]

    def _comparison_connection(
        self, spec: ProviderSpec, origin: NamespaceSpec | None,
    ) -> ProviderConnection | None:
        availability = self._availability.get(spec.name)
        if availability is None or not availability.available:
            return None
        candidates = [
            self._connections[template.connection_id]
            for template in spec.connections
            if template.connection_id in self._connections
        ]
        # A connection that can refresh the origin takes priority over one that cannot.
        candidates.sort(key=lambda connection: (
            origin is not None and self._registry.connection_variant(connection, origin) is None,
            connection.connection_id != self._preferred_connection_id,
        ))
        for connection in candidates:
            if not spec.requires_credentials:
                return connection
            try:
                credentials = self._registry.credentials_for(
                    connection.connection_id, self._credential_store,
                )
            except RuntimeError:
                return None
            if credentials is not None:
                return connection
        return None

    def _fetch_source(
        self,
        request: _SourceRequest,
        symbol: str,
        timeframe: Timeframe,
        timestamp: datetime,
        target_key: int | date,
    ) -> BarComparisonRow:
        if request.connection is None:
            return _failed_row(request, "This data source is unavailable.")
        try:
            provider = self._provider_factory(
                request.connection,
                self._credential_store,
            )
            aggregator = self._registry.aggregator(request.connection, provider, self._credential_store)
            hours = aggregator.trading_hours(symbol)
            earliest = aggregator.earliest_history_start(timeframe, datetime.now(UTC))
            if earliest is not None and timeframe.is_intraday:
                earliest = first_session_open_at_or_after(earliest, hours)
            if earliest is not None and timestamp < earliest:
                return _failed_row(
                    request,
                    "This bar is older than the source provides.",
                )
            start, end = _request_window(timestamp, timeframe, target_key, hours)
            bars = aggregator.fetch_bars(symbol, timeframe, start, end)
        except MarketDataEntitlementError:
            return _failed_row(
                request,
                "Market-data entitlement does not permit this request.",
            )
        except UnsupportedTimeframeError:
            return _failed_row(
                request,
                "This source does not provide the selected timeframe.",
            )
        except ProviderConfigurationError:
            return _failed_row(request, "This data source is unavailable.")
        except Exception as exc:
            _LOGGER.warning("Comparison provider request failed: %s", describe(exc))
            return _failed_row(request, "The provider request failed.")

        try:
            matching = [
                bar
                for bar in bars
                if bar_session_key(bar.timestamp, timeframe, hours) == target_key
            ]
        except ValueError:
            return _failed_row(request, "The provider returned an invalid timestamp.")
        if not matching:
            return _failed_row(request, "No matching bar was returned.")
        if len(matching) > 1:
            return _failed_row(request, "Multiple matching bars were returned.")
        return BarComparisonRow(
            request.namespace,
            request.label,
            request.kind,
            matching[0],
        )


def _request_window(
    timestamp: datetime,
    timeframe: Timeframe,
    key: int | date,
    hours: TradingHours | None,
) -> tuple[datetime, datetime]:
    if isinstance(key, date):
        days = 7 if timeframe == Timeframe.WEEKLY else 1
        return daily_date_start(key, hours), daily_date_start(key + timedelta(days=days), hours)
    minutes = 1 if timeframe == Timeframe.MIN1 else timeframe.minutes
    if minutes is None:
        raise ValueError(f"No request duration exists for {timeframe.value}.")
    duration = timedelta(minutes=minutes)
    target = timestamp.astimezone(UTC)
    return (target - duration, target + duration * 2)


def _build_suggestions(
    cached_bar: Bar,
    refreshed_bar: Bar,
    rows: Sequence[BarComparisonRow],
) -> tuple[BarFieldSuggestion, ...]:
    suggestions: list[BarFieldSuggestion] = []
    for field in _BAR_FIELDS:
        cached_value = _field_value(cached_bar, field)
        refreshed_value = _field_value(refreshed_bar, field)
        changed = (
            cached_value != refreshed_value
            if field == "volume"
            else _prices_differ(float(cached_value), float(refreshed_value))
        )
        if not changed:
            continue
        corroborating_sources: tuple[str, ...] = ()
        if field != "volume":
            corroborating_sources = tuple(
                row.source_namespace
                for row in rows
                if row.kind == BarComparisonRowKind.CORROBORATION
                and row.bar is not None
                and not row.adjustment_basis_difference
                and _directionally_corroborates(
                    float(cached_value),
                    float(refreshed_value),
                    float(_field_value(row.bar, field)),
                )
            )
        suggestions.append(
            BarFieldSuggestion(
                field,
                cached_value,
                refreshed_value,
                corroborating_sources,
            )
        )
    return tuple(suggestions)


def _prices_differ(origin: float, candidate: float) -> bool:
    tolerance = max(
        _CELL_ABSOLUTE_TOLERANCE,
        abs(origin) * _CELL_RELATIVE_TOLERANCE,
    )
    return abs(candidate - origin) > tolerance


def _directionally_corroborates(
    cached: float,
    refreshed: float,
    candidate: float,
) -> bool:
    refreshed_distance = abs(candidate - refreshed)
    cached_distance = abs(candidate - cached)
    near_tolerance = max(
        _CELL_ABSOLUTE_TOLERANCE,
        abs(refreshed) * _CORROBORATION_RELATIVE_TOLERANCE,
    )
    return (
        refreshed_distance <= near_tolerance
        and cached_distance
        >= _CORROBORATION_DIRECTION_RATIO * refreshed_distance
    )


def _has_adjustment_basis_difference(reference: Bar, candidate: Bar) -> bool:
    reference_prices = tuple(
        float(_field_value(reference, field)) for field in _PRICE_FIELDS
    )
    candidate_prices = tuple(
        float(_field_value(candidate, field)) for field in _PRICE_FIELDS
    )
    if any(value <= 0 for value in (*reference_prices, *candidate_prices)):
        return False
    ratios = tuple(
        candidate_value / reference_value
        for reference_value, candidate_value in zip(
            reference_prices,
            candidate_prices,
        )
    )
    ratio_midpoint = median(ratios)
    if abs(ratio_midpoint - 1.0) <= _CELL_RELATIVE_TOLERANCE:
        return False
    return all(
        abs(ratio / ratio_midpoint - 1.0) <= _CELL_RELATIVE_TOLERANCE
        for ratio in ratios
    )


def _field_value(bar: Bar, field: BarField) -> float | int:
    if field == "open":
        return bar.open
    if field == "high":
        return bar.high
    if field == "low":
        return bar.low
    if field == "close":
        return bar.close
    return bar.volume


def _failed_row(request: _SourceRequest, error: str) -> BarComparisonRow:
    return BarComparisonRow(
        request.namespace,
        request.label,
        request.kind,
        None,
        error,
    )
