"""External sports-data provider interfaces and implementations.

The rest of the application depends on :class:`SportsDataProvider` (the neutral
interface) and :class:`SportsDataManager` (provider selection + graceful
degradation), never on a concrete provider. New providers are added by
registering a builder in :data:`providers.manager.PROVIDER_REGISTRY`.
"""

from providers.api_football import APIFootballProvider, build_api_football_provider
from providers.base import SportsDataProvider, SportsProviderError
from providers.cache import PollingConfig, ProviderTTLConfig, TTLCache
from providers.manager import (
    PROVIDER_REGISTRY,
    SportsDataManager,
    build_sports_context,
)
from providers.scheduler import AdaptivePoller

__all__ = [
    "PROVIDER_REGISTRY",
    "APIFootballProvider",
    "AdaptivePoller",
    "PollingConfig",
    "ProviderTTLConfig",
    "SportsDataManager",
    "SportsDataProvider",
    "SportsProviderError",
    "TTLCache",
    "build_api_football_provider",
    "build_sports_context",
]
