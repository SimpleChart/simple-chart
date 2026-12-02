"""Compatibility imports for application code using provider types."""

from data.provider.base import (
    DataProvider as DataProvider,
    ProviderConfigurationError as ProviderConfigurationError,
)
from data.provider.config import ProviderConnection as ProviderConnection
from data.provider.credentials import CredentialStore as CredentialStore
from data.provider.registry import (
    ProviderAvailability as ProviderAvailability,
    ProviderRegistry as ProviderRegistry,
)
