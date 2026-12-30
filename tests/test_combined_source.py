import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import NoReturn, cast
from weakref import ref

import pytest
from alpaca.data.enums import DataFeed

from data.aggregator import Aggregator
from data.bar_sync import SyncCancelled
from data.cache import Cache
from data.models import Timeframe
from data.provider import spec as provider_spec
from data.provider.base import DataProvider, ProviderConfigurationError
from data.provider.credentials import (
    CredentialStore, KeyringCredentialStore, ProviderCredentials, UnavailableCredentialStore,
)
from data.provider.registry import ProviderRegistry, discover_providers
from data.provider.spec import Capability, ConnectionTemplate, NamespaceSpec
from data.trading_hours import US_EQUITY, TradingHours
from providers.alpaca import PROVIDER as ALPACA
from providers.alpaca import MarketDataFeed
from providers.alpaca import implementation as alpaca
from providers.yahoo import PROVIDER as YAHOO
from providers.yahoo.implementation import YFinanceProvider
from test_alpaca_provider import _PooledFakeClient
from test_data_provider_integration import MemoryKeyring
from realistic_errors import assert_secret_absent


def test_combined_declaration(provider_registry: ProviderRegistry) -> None:
    spec = provider_registry.providers["combined"]
    connection = provider_registry.build_connection("combined")
    provider = provider_registry.create_provider(connection, UnavailableCredentialStore("offline"))
    assert connection.provider_name == "combined"
    assert connection.cache_namespace == "combined"
    assert connection.display_name == spec.display_name == "Combined (Yahoo + Alpaca)"
    assert spec.namespaces == (NamespaceSpec("combined", connection.display_name, (), False),)
    assert not spec.requires_credentials
    assert "combined" not in provider_registry.legacy_dividend_adjusted_namespaces
    assert isinstance(provider, YFinanceProvider)
    assert provider._display_name == "Yahoo Finance"


def test_startup_combined_route_defers_alpaca_and_filters_eligibility(tmp_path: Path) -> None:
    script = """
import sys
from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

class BlockAlpaca(MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname == "alpaca" or fullname.startswith(("alpaca.", "providers.alpaca.implementation")):
            raise AssertionError(f"Unexpected import: {fullname}")
        return None

sys.meta_path.insert(0, BlockAlpaca())
from app.provider_session import build_startup_routes
from data.cache import Cache
from data.models import Timeframe
from data.provider.credentials import KeyringCredentialStore
from data.provider.registry import ProviderAvailability
from simplechart.bootstrap import bootstrap

class NoReads:
    def get_password(self, service: str, username: str) -> str | None:
        raise AssertionError("Unexpected keyring read")

registry = bootstrap(user_plugin_dir=None)
store = KeyringCredentialStore(NoReads(), registry=registry)
available = ProviderAvailability(True, None)
with Cache(sys.argv[1], registry=registry) as cache:
    routes = build_startup_routes(
        cache, "combined", store, {"combined": available, "yfinance": available}, registry,
    )
assert routes.selected.connection.connection_id == "combined"
assert routes.selected.cache_namespace == "combined"
assert routes.fallback_reason is None
for tf in (Timeframe.MIN5, Timeframe.MIN15, Timeframe.MIN30, Timeframe.MIN39, Timeframe.MIN65):
    assert callable(routes.selected.aggregator.older_source("SPY", tf))
    assert routes.fallback.aggregator.older_source("SPY", tf) is None
    for symbol in ("ES=F", "BTC-USD", "^GSPC", "BRK-B", "7203.T"):
        assert routes.selected.aggregator.older_source(symbol, tf) is None
for tf in (Timeframe.DAILY, Timeframe.WEEKLY):
    assert routes.selected.aggregator.older_source("SPY", tf) is None
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path / "startup.db")],
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("older_hours", [US_EQUITY, None], ids=["different", "unknown"])
def test_older_source_requires_matching_trading_hours(older_hours: TradingHours | None) -> None:
    from data import aggregator as aggregator_module

    def open_source() -> NoReturn:
        pytest.fail("Checking eligibility must not open the source.")

    older = aggregator_module.OlderSource(lambda _symbol: True, lambda _symbol: older_hours, open_source)
    aggregator = Aggregator(DataProvider(), lambda _symbol: None, older=older)
    assert aggregator.older_source("SPY", Timeframe.MIN5) is None


@pytest.mark.parametrize("exit_error", [None, RuntimeError, SyncCancelled], ids=["success", "error", "cancel"])
def test_opening_reads_current_paper_keys_and_closes_on_exit(
    exit_error: type[Exception] | None, provider_registry: ProviderRegistry,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    registry = provider_registry
    store = KeyringCredentialStore(MemoryKeyring(), registry=registry)
    provider_refs: list[ref[alpaca.AlpacaProvider]] = []
    clients: list[_PooledFakeClient] = []
    expected_keys: tuple[str, str]
    paper_id = "alpaca-paper"

    class RecordingProvider(alpaca.AlpacaProvider):
        def __init__(
            self, api_key_id: str, api_secret: str, feed: MarketDataFeed,
            *, display_name: str,
        ) -> None:
            if (api_key_id, api_secret) != expected_keys:
                pytest.fail("Alpaca received the wrong credentials.")
            assert feed is MarketDataFeed.DELAYED_SIP
            assert display_name == "Alpaca Paper"
            super().__init__(api_key_id, api_secret, feed, display_name=display_name)
            provider_refs.append(ref(self))

    def create_client(_key: str, _secret: str) -> _PooledFakeClient:
        client = _PooledFakeClient()
        clients.append(client)
        return client

    monkeypatch.setattr(alpaca, "AlpacaProvider", RecordingProvider)
    monkeypatch.setattr(alpaca, "_create_stock_historical_data_client", create_client)
    db_path = tmp_path / "chart.db"
    with Cache(str(db_path), registry=registry) as cache:
        cache.set_provider_connection_options(paper_id, {"feed": "iex"})
        paper = cache.get_provider_connection(paper_id)
        assert paper is not None
        assert dict(paper.options)["feed"] == "iex"
        combined = registry.build_connection("combined")
        primary = registry.create_provider(combined, store)
        aggregator = registry.aggregator(combined, primary, store)
        opener = aggregator.older_source("SPY", Timeframe.MIN5)
        assert opener is not None
        assert not provider_refs

        for revision in range(2):
            expected_keys = (f"offline-fixture-id-{revision}", f"offline-fixture-secret-{revision}")
            store.put(paper_id, ProviderCredentials(dict(zip(("api_key_id", "api_secret"), expected_keys, strict=True))))
            start = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
            try:
                with opener() as older:
                    assert older.older_source("SPY", Timeframe.MIN5) is None
                    older.fetch_bars("SPY", Timeframe.MIN5, start, start + timedelta(minutes=5))
                    assert clients[-1].bar_requests[0].feed is DataFeed.SIP
                    assert not clients[-1]._session.closed
                    if exit_error is not None:
                        raise exit_error()
            except (RuntimeError, SyncCancelled) as exc:
                assert type(exc) is exit_error
            assert len(clients) == len(provider_refs) == revision + 1
            assert clients[-1]._session.closed
            for secret in expected_keys:
                for output in (caplog.text, repr(registry), repr(aggregator), repr(opener), repr(older)):
                    assert_secret_absent(output, secret)
                for path in (db_path, db_path.with_suffix(".db-wal")):
                    if path.exists():
                        assert_secret_absent(path.read_bytes().decode("latin1"), secret)
            del older
            assert provider_refs[-1]() is None


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("keys", "Alpaca Paper credentials are not configured"),
        ("sdk", "Required package 'alpaca-py' is not installed"),
        ("store", "The operating-system credential store is unavailable"),
    ],
)
def test_older_source_reports_configuration_errors_only_when_opened(
    failure: str, message: str, provider_registry: ProviderRegistry, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = provider_registry
    store: CredentialStore = KeyringCredentialStore(MemoryKeyring(), registry=registry)
    if failure == "store":
        store = UnavailableCredentialStore("The operating-system credential store is unavailable.")
    if failure == "sdk":
        monkeypatch.setitem(sys.modules, "alpaca", None)

    connection = registry.build_connection("combined")
    aggregator = registry.aggregator(connection, registry.create_provider(connection, store), store)
    opener = aggregator.older_source("SPY", Timeframe.MIN5)
    assert opener is not None
    with pytest.raises(ProviderConfigurationError, match=message), opener():
        pytest.fail("An unavailable provider must not be yielded.")


@pytest.mark.parametrize("reverse", [False, True], ids=["declaring-first", "target-first"])
@pytest.mark.parametrize(
    "violation",
    [
        "missing-connection", "own-connection", "declaring-no-bars", "target-no-bars",
        "nested-history", "unknown-option", "bad-choice", "fixed-option", "duplicate-option",
        "invalid-declaration", "invalid-options",
    ],
)
def test_discovery_rejects_invalid_older_history(violation: str, reverse: bool) -> None:
    declaring, target = ModuleType("primary"), ModuleType("alpaca")
    older = provider_spec.OlderHistorySource("alpaca-paper")
    target_spec = ALPACA
    capabilities = frozenset((Capability.BARS,))
    if violation == "missing-connection":
        older = replace(older, connection_id="alpaca-unknown")
    elif violation == "own-connection":
        older = replace(older, connection_id="primary")
    elif violation == "declaring-no-bars":
        capabilities = frozenset((Capability.LEVEL1,))
    elif violation == "target-no-bars":
        target_spec = replace(
            ALPACA, capabilities=frozenset((Capability.LEVEL1,)), legacy_dividend_adjusted_timeframes=(),
        )
    elif violation == "nested-history":
        target_spec = replace(ALPACA, older_history=provider_spec.OlderHistorySource("yfinance"))
    elif violation == "unknown-option":
        older = replace(older, options=(("unknown", "value"),))
    elif violation == "bad-choice":
        older = replace(older, options=(("feed", "unknown"),))
    elif violation == "fixed-option":
        older = replace(older, options=(("environment", "live"),))
    elif violation == "duplicate-option":
        older = replace(older, options=(("feed", "iex"), ("feed", "sip")))
    elif violation == "invalid-declaration":
        older = cast(provider_spec.OlderHistorySource, "alpaca-paper")
    elif violation == "invalid-options":
        older = replace(older, options=cast(tuple[tuple[str, str], ...], {"feed": "iex"}))
    setattr(declaring, "PROVIDER", replace(
        YAHOO, name="primary", capabilities=capabilities,
        connections=(ConnectionTemplate("primary", "Primary"),),
        namespaces=(NamespaceSpec("primary", "Primary", (), False),),
        legacy_dividend_adjusted_timeframes=(), older_history=older,
    ))
    setattr(target, "PROVIDER", target_spec)
    sources = (target, declaring) if reverse else (declaring, target)
    notices: list[str] = []
    registry = discover_providers((*sources, "providers.yahoo"), notify=notices.append)
    assert set(registry.providers) == {"alpaca", "yfinance"}
    assert "primary" not in registry.connection_ids
    assert registry.namespace_label("primary") == "primary"
    assert notices == ["Plugin 'primary' could not be loaded and was skipped."]
