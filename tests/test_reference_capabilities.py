"""
Reference-capability routing (search, profile, news, earnings, dividends) and
close-time draining across all background jobs on MainWindow.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

import pytest
import yfinance as yf
from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QLabel, QLineEdit
from pytestqt.qtbot import QtBot

from app.controller import MainWindow
from data.models import NewsArticle, SymbolMatch, SymbolProfile, Timeframe
from data.provider.registry import ProviderRegistry
from providers.alpaca import ALPACA_PAPER_CONNECTION_ID
from simplechart.api import MarkerRender
from test_symbol_refresh import (
    _Gate,
    _LAST_SESSION,
    _SYMBOL,
    _SourceProvider,
    _open_symbol_details,
    _show,
    _window,
)


def test_close_dismisses_search_popup_and_waits_for_all_five_jobs(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _SourceProvider(Timeframe.MIN5, paged=False)
    gates = {name: _Gate() for name in ("upcoming", "history", "profile", "news", "search")}
    threads: dict[str, QThread] = {}
    finished: list[str] = []

    def hold(name: str) -> None:
        gate = gates[name]
        thread = QThread.currentThread()
        assert thread is not None
        threads[name] = thread
        gate.entered.set()
        gate.release.wait(20)

    def assert_all_started() -> None:
        assert [name for name, gate in gates.items() if not gate.entered.is_set()] == []

    def upcoming(_symbol: str) -> None:
        hold("upcoming")

    def history(_symbol: str) -> tuple[date, ...]:
        hold("history")
        return ()

    def profile(_symbol: str) -> None:
        hold("profile")

    def news(_symbol: str) -> None:
        hold("news")

    def search(query: str) -> tuple[SymbolMatch, ...]:
        if query == "Held":
            hold("search")
        return (SymbolMatch("TEST", "Test company", "NYSE"),)

    monkeypatch.setattr(provider, "fetch_upcoming_earnings", upcoming)
    monkeypatch.setattr(provider, "fetch_past_earnings", history)
    monkeypatch.setattr(provider, "fetch_profile", profile)
    monkeypatch.setattr(provider, "fetch_news", news)
    monkeypatch.setattr(provider, "search_symbols", search)
    window, _ = _window(
        provider_registry, qtbot, tmp_path / "all-jobs-close.db", monkeypatch, provider,
    )
    window._cache.set_chart_event_visibility(True, False)
    window.show()
    bar = window._symbol_bar
    field = bar.findChild(QLineEdit, "symbolInput")
    popup = bar._completer.popup()
    assert field is not None and popup is not None
    try:
        _show(qtbot, window, Timeframe.DAILY)
        dialog = _open_symbol_details(window)
        window.activateWindow()
        field.setFocus()
        qtbot.waitUntil(field.hasSelectedText)
        qtbot.keyClicks(field, "Test")  # type: ignore[no-untyped-call]
        qtbot.waitUntil(popup.isVisible)
        # Keep the displayed popup open while its next real request is in flight.
        bar._search.edit("Held")
        qtbot.waitUntil(assert_all_started)

        assert popup.isVisible() and dialog.isVisible()
        window.close()
        assert not popup.isVisible()
        assert not dialog.isVisible()
        assert not window._close_finalized
        for name in ("upcoming", "profile", "news", "search"):
            threads[name].finished.connect(partial(finished.append, name))
            gates[name].release.set()
            qtbot.waitUntil(lambda: name in finished)
            qtbot.wait(0)
            assert not window._close_finalized
        gates["history"].release.set()
        qtbot.waitUntil(lambda: window._close_finalized)
    finally:
        for gate in gates.values():
            gate.release.set()
        window.close()
        qtbot.waitUntil(lambda: window._close_finalized)


class _ReferenceProvider(_SourceProvider):
    def __init__(self) -> None:
        super().__init__(Timeframe.MIN5, paged=False)
        self.reference_calls: list[tuple[str, str]] = []

    def search_symbols(self, query: str) -> tuple[SymbolMatch, ...]:
        self.reference_calls.append(("search_symbols", query))
        return (SymbolMatch("XBI", "Reference listing", "NYSE"),)

    def fetch_profile(self, symbol: str) -> SymbolProfile:
        self.reference_calls.append(("fetch_profile", symbol))
        return SymbolProfile(description="Reference profile")

    def fetch_news(self, symbol: str) -> tuple[NewsArticle, ...]:
        self.reference_calls.append(("fetch_news", symbol))
        return (
            NewsArticle(
                "Reference headline", "Publisher", datetime(2026, 8, 14, 1, 30, tzinfo=UTC), None,
            ),
            NewsArticle("Year-one headline", "Archive", datetime(1, 1, 1, tzinfo=UTC), None),
        )

    def fetch_upcoming_earnings(self, symbol: str) -> tuple[date, date]:
        self.reference_calls.append(("fetch_upcoming_earnings", symbol))
        return date(2026, 10, 26), date(2026, 10, 26)

    def fetch_past_earnings(self, symbol: str) -> tuple[date, ...]:
        self.reference_calls.append(("fetch_past_earnings", symbol))
        return (_LAST_SESSION,)

    def fetch_dividend_dates(self, symbol: str) -> tuple[date, ...]:
        self.reference_calls.append(("fetch_dividend_dates", symbol))
        return (_LAST_SESSION,)


_REFERENCE_METHODS = (
    "search_symbols", "fetch_profile", "fetch_news", "fetch_upcoming_earnings",
    "fetch_past_earnings", "fetch_dividend_dates",
)


@pytest.fixture
def reference_routes(
    provider_registry: ProviderRegistry,
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[MainWindow, _SourceProvider, _ReferenceProvider, list[str]]]:
    market = _SourceProvider(Timeframe.MIN5, paged=False)
    reference = _ReferenceProvider()
    unexpected: list[str] = []

    def reject_call(name: str) -> Callable[..., None]:
        def reject(*args: object, **kwargs: object) -> None:
            unexpected.append(name)
            raise AssertionError(f"Unexpected reference call to {name}")

        return reject

    for method in _REFERENCE_METHODS:
        monkeypatch.setattr(market, method, reject_call(f"market.{method}"), raising=False)
    monkeypatch.setattr(yf, "Ticker", reject_call("yfinance.Ticker"))
    monkeypatch.setattr(yf, "Search", reject_call("yfinance.Search"))

    window, _ = _window(
        provider_registry,
        qtbot, tmp_path / "reference-routes.db", monkeypatch, market,
        ALPACA_PAPER_CONNECTION_ID, reference_provider=reference,
    )
    window.show()
    try:
        yield window, market, reference, unexpected
    finally:
        window.close()
        qtbot.waitUntil(lambda: window._close_finalized, timeout=5_000)


def test_main_window_uses_reference_provider_for_all_six_capabilities(
    qtbot: QtBot,
    reference_routes: tuple[MainWindow, _SourceProvider, _ReferenceProvider, list[str]],
) -> None:
    window, market, reference, unexpected = reference_routes
    window._cache.set_chart_event_visibility(True, True)
    _show(qtbot, window, Timeframe.DAILY)

    bar = window._symbol_bar
    field = bar.findChild(QLineEdit, "symbolInput")
    assert field is not None
    field.setFocus()
    qtbot.waitUntil(field.hasSelectedText)
    with qtbot.waitSignal(bar.search_idle, timeout=5_000):
        qtbot.keyClicks(field, "Biotech")  # type: ignore[no-untyped-call]
    match = bar._result_model.index(0, 0)
    suggestions = match.data()
    bar.stop_search()

    dialog = _open_symbol_details(window)
    qtbot.waitUntil(lambda: not window._symbol_details.busy and not window._earnings.busy)

    assert sorted(reference.reference_calls) == sorted(
        (method, "Biotech" if method == "search_symbols" else _SYMBOL)
        for method in _REFERENCE_METHODS
    )
    assert unexpected == []
    assert market.calls and reference.calls == []
    assert suggestions == "XBI  ·  Reference listing  ·  NYSE"
    assert "Reference profile" in dialog._profile.toPlainText()
    assert "Reference headline" in dialog._news.toPlainText()
    banner = window._app_header.findChild(QLabel, "level1Quote")
    assert banner is not None and ">Oct 26</span>" in banner.text()
    plot = window._single_pane._chart.plot_manager
    marker_key, = plot.active_marker_keys()
    assert plot._drawn[marker_key][MarkerRender].item.toPlainText() == "E D"


def test_reference_provider_news_renders_utc_as_et_and_omits_year_one_time(
    qtbot: QtBot,
    reference_routes: tuple[MainWindow, _SourceProvider, _ReferenceProvider, list[str]],
) -> None:
    window, _, _, unexpected = reference_routes
    _show(qtbot, window, Timeframe.DAILY)
    dialog = _open_symbol_details(window)
    qtbot.waitUntil(lambda: not window._symbol_details.busy and not window._earnings.busy)

    assert dialog._news.toPlainText().splitlines() == [
        "Reference headline", "Publisher · Aug 13, 2026 · 21:30 ET",
        "Year-one headline", "Archive",
    ]
    assert unexpected == []
