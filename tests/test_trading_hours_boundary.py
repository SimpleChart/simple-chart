import ast
import re
from dataclasses import replace
from pathlib import Path
from types import ModuleType

from pytestqt.qtbot import QtBot

from data.provider.registry import discover_providers
from data.trading_hours import US_EQUITY
from providers.alpaca import PROVIDER as ALPACA
from fixtures.providers.fakesource.implementation import TEST_TOKEN
from test_data_provider_integration import ProviderWindow, _save_and_activate
from test_data_provider_integration import provider_window  # noqa: F401


def test_symbol_spelling_rules_stay_in_providers() -> None:
    root = Path(__file__).resolve().parents[1]
    spelling_methods = {"endswith", "startswith", "fullmatch", "match", "search", "split", "rsplit", "len"}
    symbol_name = re.compile(r"\b(?:\w*_)?(?:symbol|ticker)(?:_\w*)?\b")
    violations: list[str] = []
    for layer in ("app", "data", "simplechart", "chart", "indicators", "tools"):
        for path in (root / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Call):
                    method = (
                        node.func.attr if isinstance(node.func, ast.Attribute)
                        else node.func.id if isinstance(node.func, ast.Name) else ""
                    )
                    if method not in spelling_methods or not symbol_name.search(ast.unparse(node)):
                        continue
                elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                    if not symbol_name.fullmatch(ast.unparse(node.value).rsplit(".", 1)[-1]):
                        continue
                elif not (
                    isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and (node.value in {"=F", "=X"} or node.value.startswith(("[A-Z]{1,5}", "[A-Z0-9]+-")))
                ):
                    continue
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not violations, violations


def test_registry_skips_invalid_trading_hours_declaration() -> None:
    from typing import Any

    module = ModuleType("invalid_hours")

    def bad_hours(_symbol: str) -> Any:
        return "09:30-16:00"

    setattr(module, "PROVIDER", replace(ALPACA, trading_hours=bad_hours))
    notices: list[str] = []
    registry = discover_providers(("providers.yahoo", module), notify=notices.append)
    assert tuple(registry.providers) == ("yfinance",)
    assert notices == ["Plugin 'invalid_hours' could not be loaded and was skipped."]


def test_chart_series_hours_follow_the_bars_connection(
    provider_window: ProviderWindow, qtbot: QtBot,  # noqa: F811
) -> None:
    window = provider_window.window
    symbol = "GC=F"
    window._symbol_bar.symbol_changed.emit(symbol)
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    yahoo_series = window._single_pane._current_series
    assert yahoo_series is not None and yahoo_series.symbol == symbol
    assert yahoo_series.hours is not None and yahoo_series.hours.open_previous_day

    _save_and_activate(window, TEST_TOKEN, qtbot)
    qtbot.waitUntil(lambda: window._single_pane._load_state.pending_request is None and not window._data_workers_busy())
    selected_series = window._single_pane._current_series
    assert selected_series is not None and selected_series.symbol == symbol and selected_series.bars
    assert selected_series.hours == US_EQUITY

    window._single_pane._reload_extensions()
    assert window._single_pane._current_series is not None and window._single_pane._current_series.hours == US_EQUITY
