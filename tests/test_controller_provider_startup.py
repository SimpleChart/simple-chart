from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PyQt6.QtWidgets import QDialog, QPushButton, QSizeGrip

import app.controller as controller_module
from app.application_settings import ApplicationSettingsDialog, ConnectionDialog
from app.bar_comparison import BarComparisonService
from app.chart_pane import ChartPane
from app.controller import MainWindow
from app.provider_session import build_startup_routes as _build_startup_routes
from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.spec import CredentialField
from data.provider.registry import (
    FALLBACK_PROVIDER as YFINANCE_CONNECTION_ID,
    ProviderRegistry,
    discover_providers,
)
from data.cache import Cache
from data.models import Bar, BarCorrection, OHLCVSeries, Timeframe
from data.provider import ProviderAvailability
from providers.alpaca import (
    ALPACA_LIVE_CONNECTION_ID,
    ALPACA_PAPER_CONNECTION_ID,
    PROVIDER as ALPACA_PROVIDER,
)
from providers.yahoo import PROVIDER as YAHOO_PROVIDER
from data.provider.credentials import (
    CredentialStore,
    CredentialStoreAccess,
    ProviderCredentials,
    UnavailableCredentialStore,
)



class _MemoryCredentialStore:
    def __init__(self) -> None:
        self.credentials: dict[str, ProviderCredentials] = {}

    def get(self, connection_id: str) -> ProviderCredentials | None:
        return self.credentials.get(connection_id)

    def read(
        self,
        connection_id: str,
        fields: tuple[CredentialField, ...],
        display_name: str,
    ) -> ProviderCredentials | None:
        return self.get(connection_id)

    def put(
        self,
        connection_id: str,
        credentials: ProviderCredentials,
    ) -> None:
        self.credentials[connection_id] = credentials

    def delete(self, connection_id: str) -> None:
        self.credentials.pop(connection_id, None)


def test_main_window_preflights_once_and_passes_result_to_settings(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = "The operating-system credential store is unavailable."
    access = CredentialStoreAccess(
        UnavailableCredentialStore(reason),
        False,
        reason,
    )
    preflight_calls = 0
    settings_arguments: dict[str, object] = {}

    def initialize_store(*, registry: ProviderRegistry) -> CredentialStoreAccess:
        nonlocal preflight_calls
        preflight_calls += 1
        return access

    def skip_load(pane: ChartPane, *args: object, **kwargs: object) -> None:
        pass

    def skip_snapshots(window: MainWindow) -> None:
        pass

    class SettingsDialog:
        def __init__(
            self,
            cache: Cache,
            credential_store: CredentialStore,
            availability: Mapping[str, ProviderAvailability],
            parent: object | None = None,
            active_connection_id: str | None = None,
            current_cache_namespace: str | None = None,
            current_symbol: str | None = None,
            current_timeframe: Timeframe | None = None,
            comparison_service: object | None = None,
            symbol_refresh: object | None = None,
            theme_names: object | None = None,
        ) -> None:
            settings_arguments["credential_store"] = credential_store
            settings_arguments["availability"] = availability
            settings_arguments["active_connection_id"] = active_connection_id
            settings_arguments["current_cache_namespace"] = (
                current_cache_namespace
            )
            settings_arguments["current_symbol"] = current_symbol
            settings_arguments["current_timeframe"] = current_timeframe
            settings_arguments["comparison_service"] = comparison_service

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

        def bars_changed(self) -> bool:
            return False

        def configured_connections(self) -> frozenset[str]:
            return frozenset()

    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        initialize_store,
    )
    monkeypatch.setattr(ChartPane, "_load", skip_load)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        skip_snapshots,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", skip_snapshots)
    monkeypatch.setattr(
        controller_module,
        "ApplicationSettingsDialog",
        SettingsDialog,
    )

    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._on_application_settings()
    window._on_application_settings()

    assert preflight_calls == 1
    assert not window._provider_availability["alpaca"].available
    assert settings_arguments["credential_store"] is access.store
    assert settings_arguments["availability"] is window._provider_availability
    assert settings_arguments["active_connection_id"] == YFINANCE_CONNECTION_ID
    assert settings_arguments["current_cache_namespace"] == "yfinance"
    assert settings_arguments["current_symbol"] == "SPY"
    assert settings_arguments["current_timeframe"] == Timeframe.DAILY
    assert isinstance(
        settings_arguments["comparison_service"],
        BarComparisonService,
    )


def test_main_window_opens_resizable_application_settings(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialogs: list[ApplicationSettingsDialog] = []

    def skip_load(pane: ChartPane, *args: object, **kwargs: object) -> None:
        pass

    def skip_snapshots(window: MainWindow) -> None:
        pass

    def capture_exec(
        dialog: ApplicationSettingsDialog,
    ) -> QDialog.DialogCode:
        dialogs.append(dialog)
        dialog.reject()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ChartPane, "_load", skip_load)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        skip_snapshots,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", skip_snapshots)
    monkeypatch.setattr(
        ApplicationSettingsDialog,
        "exec",
        capture_exec,
    )

    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._on_application_settings()

    assert len(dialogs) == 1
    dialog = dialogs[0]
    assert dialog.isSizeGripEnabled()
    assert dialog.findChild(QSizeGrip) is not None
    resized_width = dialog.width() + 100
    resized_height = dialog.height() + 100
    dialog.resize(resized_width, resized_height)
    assert (dialog.width(), dialog.height()) == (resized_width, resized_height)


def test_settings_bar_change_reloads_chart_when_dialog_is_cancelled(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reload_calls: list[tuple[bool, bool]] = []

    class SettingsDialog:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def exec(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

        def bars_changed(self) -> bool:
            return True

        def configured_connections(self) -> frozenset[str]:
            return frozenset()

    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        lambda window: None,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    monkeypatch.setattr(
        ChartPane,
        "_reload_extensions",
        lambda window, *, draw_bars=True, preserve_view=True: reload_calls.append(
            (draw_bars, preserve_view)
        ),
    )
    monkeypatch.setattr(
        controller_module,
        "ApplicationSettingsDialog",
        SettingsDialog,
    )

    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._on_application_settings()

    assert reload_calls == [(True, True)]


def test_extension_only_reload_reuses_existing_correction_notice(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notice_calls: list[OHLCVSeries] = []
    timestamp = datetime(2026, 8, 28, 14, 30, tzinfo=timezone.utc)
    series = OHLCVSeries(
        "SPY",
        Timeframe.DAILY,
        [Bar(timestamp, 100.0, 110.0, 90.0, 100.0, 1_000)],
    )
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        lambda window: None,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    monkeypatch.setattr(
        ChartPane,
        "_update_bar_correction_notice",
        lambda window, current: notice_calls.append(current),
    )

    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    window._single_pane._load_state.replace_displayed_series(series)
    monkeypatch.setattr(
        window._single_pane._extension_runtime,
        "render_all",
        lambda current, history_complete=True: [],
    )
    monkeypatch.setattr(
        window._single_pane._extensions,
        "remove_stale_renders",
        lambda render_passes: None,
    )
    monkeypatch.setattr(
        window._single_pane._chart.plot_manager,
        "refresh",
        lambda *, preserve_view: None,
    )

    window._single_pane._reload_extensions(draw_bars=False)

    assert notice_calls == []


def test_fetch_completion_surfaces_conflicted_bar_correction_notice(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(
        MainWindow,
        "_refresh_watchlist_snapshots",
        lambda window: None,
    )
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    monkeypatch.setattr(ChartPane, "_render", lambda window, series, history_complete=True: None)

    window = MainWindow(str(tmp_path / "test.db"), provider_registry=provider_registry)
    qtbot.addWidget(window)
    timestamp = datetime(2026, 8, 28, 14, 30, tzinfo=timezone.utc)
    namespace = window._selected_route.cache_namespace
    window._cache.put_bars(
        namespace,
        "SPY",
        Timeframe.DAILY,
        [Bar(timestamp, 100.0, 110.0, 90.0, 100.0, 1_000)],
    )
    window._cache.put_bar_correction(
        BarCorrection(
            namespace,
            "SPY",
            Timeframe.DAILY,
            timestamp,
            low=95.0,
        )
    )
    window._cache.put_bars(
        namespace,
        "SPY",
        Timeframe.DAILY,
        [Bar(timestamp, 80.0, 90.0, 70.0, 80.0, 1_000)],
    )
    bars = window._cache.get_bars(
        namespace,
        "SPY",
        Timeframe.DAILY,
        int(timestamp.timestamp() * 1000),
        int(timestamp.timestamp() * 1000),
    )

    window._single_pane._on_fetch_done(OHLCVSeries("SPY", Timeframe.DAILY, bars))

    status_bar = window.statusBar()
    assert status_bar is not None
    assert status_bar.currentMessage() == (
        "1 bar correction needs review in Settings > Data Quality."
    )

    window._cache.delete_bar_correction(
        namespace,
        "SPY",
        Timeframe.DAILY,
        timestamp,
    )
    window._single_pane._on_fetch_done(
        OHLCVSeries(
            "SPY",
            Timeframe.DAILY,
            window._cache.get_bars(
                namespace,
                "SPY",
                Timeframe.DAILY,
                int(timestamp.timestamp() * 1000),
                int(timestamp.timestamp() * 1000),
            ),
        )
    )

    assert status_bar.currentMessage() == ""


def test_startup_uses_yahoo_when_saved_alpaca_dependency_is_unavailable(
    provider_registry: ProviderRegistry,
    tmp_path: Path,
) -> None:
    availability = {
        "yfinance": ProviderAvailability(True, None),
        "alpaca": ProviderAvailability(
            False,
            "Required package 'alpaca-py' is not installed.",
        ),
    }
    with Cache(str(tmp_path / "test.db"), registry=provider_registry) as cache:
        cache.set_active_provider_connection_id(ALPACA_PAPER_CONNECTION_ID)

        routes = _build_startup_routes(
            cache,
            ALPACA_PAPER_CONNECTION_ID,
            _MemoryCredentialStore(),
            availability,
            registry=provider_registry,
        )

        assert routes.selected.connection.connection_id == YFINANCE_CONNECTION_ID
        assert routes.fallback.connection.connection_id == YFINANCE_CONNECTION_ID
        assert routes.fallback_reason is not None
        assert "alpaca-py" in routes.fallback_reason
        assert (
            cache.get_active_provider_connection_id()
            == ALPACA_PAPER_CONNECTION_ID
        )


def test_startup_uses_yahoo_when_saved_alpaca_credentials_are_missing(
    provider_registry: ProviderRegistry,
    tmp_path: Path,
) -> None:
    availability = {
        "yfinance": ProviderAvailability(True, None),
        "alpaca": ProviderAvailability(True, None),
    }
    with Cache(str(tmp_path / "test.db"), registry=provider_registry) as cache:
        cache.set_active_provider_connection_id(ALPACA_PAPER_CONNECTION_ID)

        routes = _build_startup_routes(
            cache,
            ALPACA_PAPER_CONNECTION_ID,
            _MemoryCredentialStore(),
            availability,
            registry=provider_registry,
        )

        assert routes.selected.connection.connection_id == YFINANCE_CONNECTION_ID
        assert routes.fallback_reason == (
            "Alpaca Paper credentials are not configured."
        )
        assert (
            cache.get_active_provider_connection_id()
            == ALPACA_PAPER_CONNECTION_ID
        )


def _offline_alpaca_registry() -> ProviderRegistry:
    def create(
        connection: ProviderConnection,
        credentials: ProviderCredentials | None,
    ) -> DataProvider:
        return YAHOO_PROVIDER.factory(connection, None)

    module = ModuleType("offline_alpaca")
    setattr(
        module,
        "PROVIDER",
        replace(ALPACA_PROVIDER, factory=create, required_modules=()),
    )
    return discover_providers(("providers.yahoo", module))


def _alpaca_active_window(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MainWindow, list[str]]:
    registry = _offline_alpaca_registry()
    store = _MemoryCredentialStore()
    for connection_id in (ALPACA_PAPER_CONNECTION_ID, ALPACA_LIVE_CONNECTION_ID):
        store.put(
            connection_id,
            ProviderCredentials({"api_key_id": "key", "api_secret": "secret"}),
        )
    db_path = tmp_path / "test.db"
    with Cache(str(db_path), registry=registry) as cache:
        cache.set_active_provider_connection_id(ALPACA_PAPER_CONNECTION_ID)

    activations: list[str] = []
    monkeypatch.setattr(
        controller_module,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(store, True, None),
    )
    monkeypatch.setattr(ChartPane, "_load", lambda pane, *args, **kwargs: None)
    monkeypatch.setattr(MainWindow, "_refresh_watchlist_snapshots", lambda window: None)
    monkeypatch.setattr(MainWindow, "_refresh_level1", lambda window: None)
    monkeypatch.setattr(
        MainWindow,
        "_request_provider_activation",
        lambda window, connection_id: activations.append(connection_id),
    )

    window = MainWindow(str(db_path), provider_registry=registry)
    qtbot.addWidget(window)
    assert window._selected_route.connection.connection_id == ALPACA_PAPER_CONNECTION_ID
    return window, activations


def _run_settings(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    *,
    accepted: bool,
    configure_connection_id: str | None = None,
    editor_accepted: bool = True,
) -> None:
    def exec_connection(dialog: ConnectionDialog) -> int:
        if editor_accepted:
            dialog.accept()
            return int(QDialog.DialogCode.Accepted)
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    def exec_settings(dialog: ApplicationSettingsDialog) -> int:
        if configure_connection_id is not None:
            button = dialog.findChild(
                QPushButton,
                f"configure_{configure_connection_id}",
            )
            assert button is not None
            button.click()
        if accepted:
            dialog.accept()
            return int(QDialog.DialogCode.Accepted)
        dialog.reject()
        return int(QDialog.DialogCode.Rejected)

    monkeypatch.setattr(ConnectionDialog, "exec", exec_connection)
    monkeypatch.setattr(ApplicationSettingsDialog, "exec", exec_settings)
    window._on_application_settings()


def test_settings_configure_active_then_cancel_activates_on_next_ok_until_committed(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, activations = _alpaca_active_window(qtbot, tmp_path, monkeypatch)

    _run_settings(
        window,
        monkeypatch,
        accepted=False,
        configure_connection_id=ALPACA_PAPER_CONNECTION_ID,
        editor_accepted=True,
    )
    assert activations == []

    _run_settings(window, monkeypatch, accepted=True)
    assert activations == [ALPACA_PAPER_CONNECTION_ID]

    window._commit_provider_route(window._selected_route)
    _run_settings(window, monkeypatch, accepted=True)
    assert activations == [ALPACA_PAPER_CONNECTION_ID]


def test_settings_failed_activation_retries_on_next_ok(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, activations = _alpaca_active_window(qtbot, tmp_path, monkeypatch)

    _run_settings(
        window,
        monkeypatch,
        accepted=True,
        configure_connection_id=ALPACA_PAPER_CONNECTION_ID,
        editor_accepted=True,
    )
    assert activations == [ALPACA_PAPER_CONNECTION_ID]

    _run_settings(window, monkeypatch, accepted=True)
    assert activations == [ALPACA_PAPER_CONNECTION_ID, ALPACA_PAPER_CONNECTION_ID]

    window._commit_provider_route(window._selected_route)
    _run_settings(window, monkeypatch, accepted=True)
    assert activations == [ALPACA_PAPER_CONNECTION_ID, ALPACA_PAPER_CONNECTION_ID]


def test_settings_configure_active_editor_rejected_activates_on_ok(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, activations = _alpaca_active_window(qtbot, tmp_path, monkeypatch)

    _run_settings(
        window,
        monkeypatch,
        accepted=True,
        configure_connection_id=ALPACA_PAPER_CONNECTION_ID,
        editor_accepted=False,
    )
    assert activations == [ALPACA_PAPER_CONNECTION_ID]


def test_settings_configure_non_active_connection_does_not_activate_on_ok(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, activations = _alpaca_active_window(qtbot, tmp_path, monkeypatch)

    _run_settings(
        window,
        monkeypatch,
        accepted=True,
        configure_connection_id=ALPACA_LIVE_CONNECTION_ID,
        editor_accepted=True,
    )
    assert activations == []


def test_settings_plain_ok_with_nothing_configured_does_not_activate(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, activations = _alpaca_active_window(qtbot, tmp_path, monkeypatch)

    _run_settings(window, monkeypatch, accepted=True)
    assert activations == []
