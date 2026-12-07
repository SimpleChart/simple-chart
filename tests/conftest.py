import functools
import logging
import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterator

import pytest
from PyQt6.QtCore import qInstallMessageHandler
from PyQt6.QtWidgets import QApplication, QWidget
from pytestqt.qtbot import QtBot

from data.provider.registry import ProviderRegistry
from provider_support import startup_registry
from simplechart.extensions import _guard

# Tests never open windows on the desktop; set QT_QPA_PLATFORM to watch them.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session", autouse=True)
def provider_registry() -> ProviderRegistry:
    return startup_registry()


@pytest.fixture(autouse=True)
def isolated_credentials(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if request.node.get_closest_marker("real_credentials") is not None:
        return
    import app.controller as controller
    from data.provider.credentials import CredentialStoreAccess, UnavailableCredentialStore

    monkeypatch.setattr(
        controller,
        "initialize_keyring_credential_store",
        lambda *, registry: CredentialStoreAccess(UnavailableCredentialStore("test"), False, "test"),
    )


def _hook_identity(hook: object) -> object:
    # pytest-qt reinstalls its excepthook and Qt message capture for each
    # test phase as a new partial or bound method around the same function.
    if isinstance(hook, functools.partial):
        return hook.func
    return getattr(hook, "__func__", hook)


def _current_qt_message_handler() -> object:
    previous = qInstallMessageHandler(None)
    qInstallMessageHandler(previous)
    return previous


def _process_output_state() -> tuple[object, ...]:
    return (
        _hook_identity(sys.excepthook),
        _hook_identity(threading.excepthook),
        _hook_identity(sys.unraisablehook),
        _hook_identity(warnings.showwarning),
        logging.Logger.callHandlers,
        logging.lastResort,
        logging.raiseExceptions,
        tuple(logging.getLogger().handlers),
    )


@pytest.fixture(autouse=True)
def _process_output_hooks_restored() -> Iterator[None]:
    # Production output hooks are installed only in subprocess tests; an
    # in-process test must leave every hook and root handler as it found it.
    before = _process_output_state()
    yield
    assert _process_output_state() == before
    # pytest-qt installs its Qt message capture only for parts of each test
    # phase, so the Qt handler is checked for the production one instead.
    qt_handler = _hook_identity(_current_qt_message_handler())
    assert getattr(qt_handler, "__module__", None) != "simplechart.output_safety"


def _reset_extension_guard() -> None:
    _guard.set_disable_handler(None)
    _guard._disabled.clear()
    _guard._failed_owners.clear()
    _guard._notices.clear()


@pytest.fixture(autouse=True)
def _extension_guard_reset() -> Iterator[None]:
    # Turned-off extensions, queued notices and the window's cleanup handler
    # are session state; no test may inherit another's.
    _reset_extension_guard()
    yield
    _reset_extension_guard()


@pytest.fixture(autouse=True)
def _main_window_finishes_close_before_deletion(monkeypatch: pytest.MonkeyPatch) -> None:
    # pytest-qt closes each registered widget and schedules its deletion
    # before fixture teardown runs. A MainWindow defers its close until its
    # background threads finish; deleting it sooner destroys the objects
    # those threads report back to, and their completion is lost.
    add_widget = QtBot.addWidget

    def add(
        qtbot: QtBot,
        widget: QWidget,
        *,
        before_close_func: Callable[[QWidget], None] | None = None,
    ) -> None:
        controller = sys.modules.get("app.controller")
        if before_close_func is None and controller is not None and isinstance(widget, controller.MainWindow):
            def finish_close(window: QWidget) -> None:
                window.close()
                qtbot.waitUntil(lambda: window._close_finalized, timeout=5000)  # type: ignore[attr-defined]

            before_close_func = finish_close
        add_widget(qtbot, widget, before_close_func=before_close_func)

    monkeypatch.setattr(QtBot, "addWidget", add)


@pytest.fixture(autouse=True)
def _no_live_polling(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The chart polls its newest bars on a wall-clock timer during the
    # regular session; tests that build a MainWindow must not depend on the
    # time of day. Tests marked @pytest.mark.live_polling opt back in.
    if request.node.get_closest_marker("live_polling") is not None:
        return
    controller = sys.modules.get("app.controller")
    if controller is not None:
        monkeypatch.setattr(controller.MainWindow, "_refresh_live_bars", lambda _window: None)


@pytest.fixture(autouse=True)
def _no_live_earnings_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    from yfinance import Ticker

    def empty_calendar(_ticker: Ticker) -> dict[str, object]:
        return {}

    monkeypatch.setattr(Ticker, "get_calendar", empty_calendar)


_BASE_STYLE: list[str] = []


@pytest.fixture(autouse=True)
def _theme_state_restored(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    # A MainWindow applies its theme to the whole QApplication, and tests
    # must not read the real ~/.simplechart/themes. Put the application's
    # style, palette, stylesheet and active theme back after every test.
    controller = sys.modules.get("app.controller")
    if controller is not None:
        monkeypatch.setattr(controller, "PROJECT_THEMES_DIR", tmp_path_factory.mktemp("project-themes"))
        monkeypatch.setattr(controller, "USER_THEMES_DIR", tmp_path_factory.mktemp("user-themes"))
    app = QApplication.instance()
    if isinstance(app, QApplication) and not _BASE_STYLE:
        current_style = app.style()
        if current_style is not None:
            _BASE_STYLE.append(current_style.objectName())  # first test: no stylesheet yet
    style = _BASE_STYLE[0] if _BASE_STYLE else ""
    palette = app.palette() if isinstance(app, QApplication) else None
    sheet = app.styleSheet() if isinstance(app, QApplication) else ""
    from app import theme

    active = theme._active
    platform_theme = theme._platform_theme
    yield
    theme._active = active
    theme._platform_theme = platform_theme
    app = QApplication.instance()
    if isinstance(app, QApplication):
        if style and app.styleSheet():
            app.setStyleSheet("")  # a stylesheet hides the base style's name
        current_style = app.style()
        if style and current_style is not None and current_style.objectName() != style:
            app.setStyle(style)
        if palette is not None and app.palette() != palette:
            app.setPalette(palette)
        if app.styleSheet() != sheet:
            app.setStyleSheet(sheet)
