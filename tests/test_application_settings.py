import sqlite3
from contextlib import closing
import logging
from pathlib import Path
from typing import Any

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QLineEdit,
    QPushButton,
    QSizeGrip,
    QTabWidget,
    QTableWidget,
    QToolButton,
    QWidget,
)

import app.application_settings as application_settings_module
from app.application_settings import (
    ConnectionDialog,
    ApplicationSettingsDialog,
)
from app.dialogs import _FRAME_WIDTH
from data.provider.spec import CredentialField
from data.provider.registry import ProviderRegistry
from data.cache import Cache
from data.provider import ProviderAvailability
from data.provider.registry import FALLBACK_PROVIDER as YFINANCE_CONNECTION_ID
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID, MarketDataFeed
from data.provider.credentials import (
    ProviderCredentials,
    initialize_keyring_credential_store,
)
from realistic_errors import SECRET, SecretLeakingKeyring, assert_secret_absent
from ui_text import capture_message_dialogs, widget_text
from provider_support import startup_registry


_AVAILABLE_PROVIDERS = {
    "yfinance": ProviderAvailability(True, None),
    "alpaca": ProviderAvailability(True, None),
    "combined": ProviderAvailability(True, None),
}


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


def test_application_settings_has_fixed_connections_and_ui_tabs(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        dialog = ApplicationSettingsDialog(
            cache,
            _MemoryCredentialStore(),
            _AVAILABLE_PROVIDERS,
        )
        qtbot.addWidget(dialog)

        tabs = dialog.findChild(QTabWidget, "applicationSettingsTabs")
        table = dialog.findChild(QTableWidget, "providerConnections")
        theme = dialog.findChild(QComboBox, "theme")
        title_bar = dialog.findChild(QFrame, "dialogTitleBar")
        size_grip = dialog.findChild(QSizeGrip)

        assert tabs is not None
        assert [tabs.tabText(index) for index in range(tabs.count())] == [
            "UI",
            "Connections",
            "Data Quality",
        ]
        assert tabs.tabText(tabs.currentIndex()) == "UI"
        assert table is not None
        assert table.rowCount() == 4
        connection_names: list[str] = []
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            assert item is not None
            connection_names.append(item.text())
        assert connection_names == [
            "Yahoo Finance",
            "Alpaca Paper",
            "Alpaca Live",
            "Combined (Yahoo + Alpaca)",
        ]
        assert theme is not None
        assert theme.isEnabled()
        assert dialog.objectName() == "applicationSettingsDialog"
        assert "background:" in dialog.styleSheet()
        assert f"border: {_FRAME_WIDTH}px solid" in dialog.styleSheet()
        assert title_bar is not None
        assert "QFrame#dialogTitleBar" in dialog.styleSheet()
        assert "border-bottom: 1px solid" in dialog.styleSheet()
        assert dialog.isSizeGripEnabled()
        assert size_grip is not None


def test_application_settings_returns_configured_source_without_persisting_it(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    store = _MemoryCredentialStore()
    store.put(
        ALPACA_PAPER_CONNECTION_ID,
        ProviderCredentials({"api_key_id": "paper-key", "api_secret": "paper-secret"}),
    )
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        dialog = ApplicationSettingsDialog(cache, store, _AVAILABLE_PROVIDERS)
        qtbot.addWidget(dialog)
        active = dialog.findChild(QComboBox, "activeDataSource")
        assert active is not None
        active.setCurrentIndex(active.findData(ALPACA_PAPER_CONNECTION_ID))

        dialog.accept()

        assert dialog.selected_connection_id() == ALPACA_PAPER_CONNECTION_ID
        assert cache.get_active_provider_connection_id() == YFINANCE_CONNECTION_ID


def test_application_settings_disables_unavailable_credential_provider(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = "Required package 'alpaca-py' is not installed."
    explanations: list[tuple[str, str]] = []

    def capture_explanation(
        parent: QWidget | None,
        title: str,
        message: str,
    ) -> None:
        explanations.append((title, message))

    monkeypatch.setattr(
        application_settings_module,
        "show_information",
        capture_explanation,
    )
    availability = {
        "yfinance": ProviderAvailability(True, None),
        "alpaca": ProviderAvailability(False, reason),
    }
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        cache.set_active_provider_connection_id(ALPACA_PAPER_CONNECTION_ID)
        dialog = ApplicationSettingsDialog(
            cache,
            _MemoryCredentialStore(),
            availability,
        )
        qtbot.addWidget(dialog)

        active = dialog.findChild(QComboBox, "activeDataSource")
        table = dialog.findChild(QTableWidget, "providerConnections")
        configure = dialog.findChild(
            QPushButton,
            f"configure_{ALPACA_PAPER_CONNECTION_ID}",
        )
        info = dialog.findChild(
            QToolButton,
            f"unavailable_{ALPACA_PAPER_CONNECTION_ID}",
        )

        assert active is not None
        assert active.currentData() == YFINANCE_CONNECTION_ID
        model = active.model()
        assert model is not None
        paper_index = active.findData(ALPACA_PAPER_CONNECTION_ID)
        assert not (
            model.flags(model.index(paper_index, 0))
            & Qt.ItemFlag.ItemIsEnabled
        )
        assert active.itemData(paper_index, Qt.ItemDataRole.ToolTipRole) == reason
        assert table is not None
        credential_status = table.item(1, 3)
        assert credential_status is not None
        assert credential_status.text() == "Unavailable"
        assert credential_status.toolTip() == reason
        assert configure is not None
        assert not configure.isEnabled()
        assert configure.toolTip() == reason
        assert info is not None
        assert info.toolTip() == reason
        info.click()
        assert explanations == [
            ("Provider Unavailable", f"Alpaca Paper\n\n{reason}")
        ]


def test_application_settings_rejects_programmatic_unavailable_selection(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    availability = {
        "yfinance": ProviderAvailability(True, None),
        "alpaca": ProviderAvailability(False, "Secure storage unavailable."),
    }
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        dialog = ApplicationSettingsDialog(
            cache,
            _MemoryCredentialStore(),
            availability,
        )
        qtbot.addWidget(dialog)
        active = dialog.findChild(QComboBox, "activeDataSource")
        assert active is not None
        active.setCurrentIndex(active.findData(ALPACA_PAPER_CONNECTION_ID))

        dialog.accept()

        assert dialog.result() != QDialog.DialogCode.Accepted
        with pytest.raises(RuntimeError, match="not accepted"):
            dialog.selected_connection_id()


def test_alpaca_connection_dialog_masks_and_saves_credentials(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    store = _MemoryCredentialStore()
    db_path = tmp_path / "test.db"
    with Cache(str(db_path), registry=startup_registry()) as cache:
        connection = cache.get_provider_connection(ALPACA_PAPER_CONNECTION_ID)
        assert connection is not None
        dialog = ConnectionDialog(connection, cache, store)
        qtbot.addWidget(dialog)
        title_bar = dialog.findChild(QFrame, "dialogTitleBar")
        key_id = dialog.findChild(QLineEdit, "credential_api_key_id")
        secret = dialog.findChild(QLineEdit, "credential_api_secret")
        feed = dialog.findChild(QComboBox, "option_feed")
        assert key_id is not None
        assert secret is not None
        assert feed is not None
        assert dialog.objectName() == "connectionDialog"
        assert dialog.windowFlags() & Qt.WindowType.FramelessWindowHint
        assert "background:" in dialog.styleSheet()
        assert f"border: {_FRAME_WIDTH}px solid" in dialog.styleSheet()
        assert title_bar is not None
        assert "QFrame#dialogTitleBar" in dialog.styleSheet()
        assert "border-bottom: 1px solid" in dialog.styleSheet()
        assert [feed.itemText(index) for index in range(feed.count())] == [
            "IEX (real-time)",
            "SIP (15-minute delayed)",
            "SIP (real-time, subscription required)",
        ]
        assert key_id.echoMode() == QLineEdit.EchoMode.Password
        assert secret.echoMode() == QLineEdit.EchoMode.Password

        key_id.setText("paper-key")
        secret.setText("paper-secret")
        feed.setCurrentIndex(feed.findData(MarketDataFeed.DELAYED_SIP.value))
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Accepted

        stored = store.get(ALPACA_PAPER_CONNECTION_ID)
        assert stored is not None
        assert stored.get("api_key_id") == "paper-key"
        assert stored.get("api_secret") == "paper-secret"
        updated = cache.get_provider_connection(ALPACA_PAPER_CONNECTION_ID)
        assert updated is not None
        assert dict(updated.options)["feed"] == MarketDataFeed.DELAYED_SIP

        with closing(sqlite3.connect(db_path)) as database:
            database_text = "\n".join(database.iterdump())
        for value in ("paper-key", "paper-secret"):
            assert value not in database_text

    for path in tmp_path.glob("test.db*"):
        contents = path.read_bytes()
        assert b"paper-key" not in contents
        assert b"paper-secret" not in contents


def test_alpaca_connection_dialog_keeps_stored_credentials_when_blank(
    qtbot: Any,
    tmp_path: Path,
) -> None:
    stored = ProviderCredentials({"api_key_id": "paper-key", "api_secret": "paper-secret"})
    store = _MemoryCredentialStore()
    store.put(ALPACA_PAPER_CONNECTION_ID, stored)
    with Cache(str(tmp_path / "test.db"), registry=startup_registry()) as cache:
        connection = cache.get_provider_connection(ALPACA_PAPER_CONNECTION_ID)
        assert connection is not None
        dialog = ConnectionDialog(connection, cache, store)
        qtbot.addWidget(dialog)
        key_id = dialog.findChild(QLineEdit, "credential_api_key_id")
        secret = dialog.findChild(QLineEdit, "credential_api_secret")
        assert key_id is not None
        assert secret is not None
        assert key_id.text() == ""
        assert secret.text() == ""

        dialog.accept()

        assert store.get(ALPACA_PAPER_CONNECTION_ID) == stored


@pytest.mark.parametrize(
    ("store_available", "reason"),
    [
        (True, "Unable to save provider credentials in the OS keyring."),
        (False, "The operating-system credential store is unavailable."),
    ],
)
def test_alpaca_connection_dialog_credential_save_error_is_shielded(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    store_available: bool,
    reason: str,
) -> None:
    shown = capture_message_dialogs(monkeypatch)
    access = initialize_keyring_credential_store(
        SecretLeakingKeyring(SECRET, available=store_available),
        registry=provider_registry,
    )
    credentials = ProviderCredentials({"api_key_id": f"AK{SECRET}", "api_secret": SECRET})
    with pytest.raises(RuntimeError) as raised:
        access.store.put(ALPACA_PAPER_CONNECTION_ID, credentials)
    with Cache(str(tmp_path / "test.db"), registry=provider_registry) as cache:
        connection = cache.get_provider_connection(ALPACA_PAPER_CONNECTION_ID)
        assert connection is not None
        dialog = ConnectionDialog(connection, cache, access.store)
        qtbot.addWidget(dialog)
        key_id = dialog.findChild(QLineEdit, "credential_api_key_id")
        secret = dialog.findChild(QLineEdit, "credential_api_secret")
        assert key_id is not None
        assert secret is not None
        key_id.setText(credentials.get("api_key_id"))
        secret.setText(credentials.get("api_secret"))
        caplog.clear()
        caplog.set_level(logging.DEBUG)

        dialog.accept()

        assert dialog.result() != QDialog.DialogCode.Accepted

    assert [(item.title, item.message) for item in shown] == [
        ("Credential Store Error", reason),
    ]
    # The typed fields legitimately hold the secret; the message and log never.
    for text in (shown[0].all_text, caplog.text):
        assert_secret_absent(text)
        if raised.value.__cause__ is not None:
            assert str(raised.value.__cause__) not in text
    assert "CredentialStoreUnavailableError" in caplog.text


@pytest.mark.parametrize(
    ("store_available", "reason"),
    [
        (True, "Unable to read provider credentials from the OS keyring."),
        (False, "The operating-system credential store is unavailable."),
    ],
)
def test_application_settings_credential_read_error_is_shielded(
    provider_registry: ProviderRegistry,
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    store_available: bool,
    reason: str,
) -> None:
    shown = capture_message_dialogs(monkeypatch)
    access = initialize_keyring_credential_store(
        SecretLeakingKeyring(SECRET, available=store_available),
        registry=provider_registry,
    )
    with pytest.raises(RuntimeError) as raised:
        access.store.get(ALPACA_PAPER_CONNECTION_ID)
    with Cache(str(tmp_path / "test.db"), registry=provider_registry) as cache:
        dialog = ApplicationSettingsDialog(cache, access.store, _AVAILABLE_PROVIDERS)
        qtbot.addWidget(dialog)
        active = dialog.findChild(QComboBox, "activeDataSource")
        assert active is not None
        active.setCurrentIndex(active.findData(ALPACA_PAPER_CONNECTION_ID))
        caplog.clear()
        caplog.set_level(logging.DEBUG)

        dialog.accept()

        assert dialog.result() != QDialog.DialogCode.Accepted
        texts = [widget_text(dialog), caplog.text]

    assert [(item.title, item.message) for item in shown] == [
        ("Credential Store Error", reason),
    ]
    for text in (*texts, shown[0].all_text):
        assert_secret_absent(text)
        if raised.value.__cause__ is not None:
            assert str(raised.value.__cause__) not in text
