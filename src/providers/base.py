"""Provider-neutral sports data interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from providers.models import (
    Injuries,
    LiveMatch,
    MatchEvents,
    MatchLineups,
    MatchStatistics,
    TeamForm,
)


class SportsProviderError(Exception):
    """Raised when an external sports provider cannot fulfill a request."""

    def __init__(self, provider: str, message: str, status_code: int | None = None):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"{provider}: {message}")


class SportsDataProvider(ABC):
    """Abstract provider API consumed by the rest of the application."""

    name: str

    @abstractmethod
    def get_live_match(self, match_id: str) -> LiveMatch | None:
        """Return match metadata/status, or None when unavailable."""

    @abstractmethod
    def get_lineups(self, match_id: str) -> MatchLineups | None:
        """Return current/announced lineups, or None when unavailable."""

    @abstractmethod
    def get_match_statistics(self, match_id: str) -> MatchStatistics | None:
        """Return provider-normalized match statistics, or None when unavailable."""

    @abstractmethod
    def get_events(self, match_id: str) -> MatchEvents | None:
        """Return match events, or None when unavailable."""

    @abstractmethod
    def get_injuries(self, match_id: str) -> Injuries | None:
        """Return match injuries, or None when unavailable."""

    @abstractmethod
    def get_team_form(
        self, team_id: str, *, league_id: str | None = None, season: int | None = None
    ) -> TeamForm | None:
        """Return recent/season team form, or None when unavailable."""

    def find_fixture(
        self,
        *,
        home_team: str | None = None,
        away_team: str | None = None,
        date: str | None = None,
    ) -> str | None:
        """Resolve a provider match id from team names and an ISO date.

        Concrete by default (returns ``None``) so providers that cannot search
        fixtures are not forced to implement it. Used to bridge an external
        market (e.g. a Kalshi matchup) to this provider's id space.
        """
        return None
