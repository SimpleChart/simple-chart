from datetime import time
from zoneinfo import ZoneInfo

from data.provider.base import DataProvider
from data.provider.config import ProviderConnection
from data.provider.credentials import ProviderCredentials
from data.provider.spec import (
    Capability,
    ConnectionTemplate,
    NamespaceSpec,
    ProviderSpec,
)
from data.trading_hours import TradingHours


SIX_DAY_TIMEZONE = ZoneInfo("Asia/Dubai")
SIX_DAY_HOURS = TradingHours(
    timezone=SIX_DAY_TIMEZONE,
    open=time(22, 0),
    close=time(19, 0),
    open_previous_day=True,
    weekdays=frozenset({0, 1, 2, 3, 4, 5}),
    rollover=time(22, 0),
    core=(time(8, 0), time(16, 0)),
    regular_session_only=False,
    stock_session=False,
)


def trading_hours(symbol: str) -> TradingHours | None:
    return SIX_DAY_HOURS if symbol.strip() else None


def _create_provider(
    connection: ProviderConnection, credentials: ProviderCredentials | None,
) -> DataProvider:
    del connection, credentials
    from .implementation import SixDaySource

    return SixDaySource()


PROVIDER: ProviderSpec = ProviderSpec(
    name="sixday",
    display_name="Six-Day Exchange",
    connections=(ConnectionTemplate("sixday", "Six-Day Exchange"),),
    capabilities=frozenset({Capability.BARS}),
    namespaces=(NamespaceSpec("sixday", "Six-Day Exchange", (), True),),
    factory=_create_provider,
    trading_hours=trading_hours,
)
