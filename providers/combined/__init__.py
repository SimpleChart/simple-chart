from dataclasses import replace

from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.credentials import ProviderCredentials
from data.provider.spec import ConnectionTemplate, NamespaceSpec, OlderHistorySource, ProviderSpec
from providers.yahoo import PROVIDER as YAHOO


_NAME = "combined"
_DISPLAY_NAME = "Combined (Yahoo + Alpaca)"


def _create_provider(
    connection: ProviderConnection, credentials: ProviderCredentials | None,
) -> DataProvider:
    from providers.yahoo.implementation import YFinanceProvider

    return YFinanceProvider(display_name="Yahoo Finance")


PROVIDER: ProviderSpec = replace(
    YAHOO,
    name=_NAME,
    display_name=_DISPLAY_NAME,
    connections=(ConnectionTemplate(_NAME, _DISPLAY_NAME),),
    namespaces=(NamespaceSpec(_NAME, _DISPLAY_NAME, (), False),),
    factory=_create_provider,
    older_history=OlderHistorySource("alpaca-paper", (("feed", "delayed_sip"),)),
    legacy_dividend_adjusted_timeframes=(),
)
