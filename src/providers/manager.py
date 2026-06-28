"""Provider selection, graceful degradation, and context assembly.

This is the single seam the rest of the application depends on for external
sports data. It owns:

* a *registry* of provider builders keyed by name, ordered by priority, so new
  providers (Sportmonks, Sportradar, The Odds API, weather, ...) can be added by
  registering a builder without touching business logic;
* *graceful degradation* — every provider call is wrapped so a misbehaving or
  unavailable provider yields ``None`` plus a human-readable warning instead of
  crashing the app;
* a shared :class:`~providers.cache.TTLCache` injected into every provider so all
  pages reuse cached responses instead of issuing duplicate requests;
* a :class:`~providers.models.SportsContext` builder that normalizes provider
  data into the recommendation engine's neutral input shape.

Kalshi remains the primary data source for pricing/portfolio/trading; these
providers only *augment* analysis and never feed Kelly sizing directly.
"""

from __future__ import annotations

from typing import Any, Callable

from providers.api_football import build_api_football_provider
from providers.base import SportsDataProvider, SportsProviderError
from providers.cache import TTLCache
from providers.models import (
    Injuries,
    LiveMatch,
    MatchEvents,
    MatchLineups,
    MatchStatistics,
    SportsContext,
    TeamForm,
    TeamRef,
    TeamStatistics,
)

# Builder signature: (shared_cache) -> (provider | None, warning | None).
ProviderBuilder = Callable[[TTLCache[Any] | None], tuple[SportsDataProvider | None, str | None]]

# Priority order. Kalshi is the primary application data source (handled outside
# this package); these are *secondary* sports providers, highest priority first.
# Register additional providers here to extend the application without touching
# any recommendation or trading logic.
PROVIDER_REGISTRY: list[tuple[str, ProviderBuilder]] = [
    ("api-football", build_api_football_provider),
]


class SportsDataManager:
    """Aggregates enabled sports providers behind the neutral provider API.

    Provider methods are tried in priority order; the first provider returning a
    non-``None`` result wins. Provider errors are swallowed and recorded in
    :attr:`warnings` so callers can surface a banner and keep using Kalshi data.
    """

    def __init__(
        self,
        providers: list[SportsDataProvider] | None = None,
        *,
        warnings: list[str] | None = None,
    ) -> None:
        self.providers = providers or []
        self.warnings = warnings or []
        # Errors observed since the last reset, keyed by provider name, for UI.
        self.runtime_warnings: list[str] = []

    @classmethod
    def from_env(
        cls,
        *,
        cache: TTLCache[Any] | None = None,
        registry: list[tuple[str, ProviderBuilder]] | None = None,
    ) -> "SportsDataManager":
        """Build the manager from environment configuration, never raising.

        A shared cache is injected into every provider so cached responses are
        reused across pages. Providers that are disabled simply do not appear;
        providers enabled but misconfigured contribute a startup warning.
        """
        shared_cache = cache or TTLCache()
        providers: list[SportsDataProvider] = []
        warnings: list[str] = []
        for _name, builder in registry or PROVIDER_REGISTRY:
            try:
                provider, warning = builder(shared_cache)
            except Exception as exc:  # never let provider wiring crash the app
                providers_name = getattr(builder, "__name__", "provider")
                warnings.append(f"{providers_name}: failed to initialize ({exc}).")
                continue
            if warning:
                warnings.append(warning)
            if provider is not None:
                providers.append(provider)
        return cls(providers, warnings=warnings)

    @property
    def available(self) -> bool:
        """True when at least one secondary sports provider is enabled."""
        return bool(self.providers)

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self.providers]

    def reset_runtime_warnings(self) -> None:
        self.runtime_warnings = []

    # -- delegating accessors -------------------------------------------------

    def get_live_match(self, match_id: str) -> LiveMatch | None:
        return self._first("get_live_match", match_id)

    def get_lineups(self, match_id: str) -> MatchLineups | None:
        return self._first("get_lineups", match_id)

    def get_match_statistics(self, match_id: str) -> MatchStatistics | None:
        return self._first("get_match_statistics", match_id)

    def get_events(self, match_id: str) -> MatchEvents | None:
        return self._first("get_events", match_id)

    def get_injuries(self, match_id: str) -> Injuries | None:
        return self._first("get_injuries", match_id)

    def get_team_form(
        self, team_id: str, *, league_id: str | None = None, season: int | None = None
    ) -> TeamForm | None:
        for provider in self.providers:
            try:
                result = provider.get_team_form(
                    team_id, league_id=league_id, season=season
                )
            except SportsProviderError as exc:
                self._record(exc)
                continue
            except Exception as exc:  # defensive: unexpected provider bug
                self._record_unexpected(provider, exc)
                continue
            if result is not None:
                return result
        return None

    def resolve_fixture(
        self,
        *,
        home_team: str | None = None,
        away_team: str | None = None,
        date: str | None = None,
    ) -> str | None:
        """Resolve a provider match id from team names + ISO date, gracefully."""
        for provider in self.providers:
            try:
                fixture_id = provider.find_fixture(
                    home_team=home_team, away_team=away_team, date=date
                )
            except SportsProviderError as exc:
                self._record(exc)
                continue
            except Exception as exc:  # defensive: unexpected provider bug
                self._record_unexpected(provider, exc)
                continue
            if fixture_id:
                return fixture_id
        return None

    def _first(self, method: str, match_id: str) -> Any:
        for provider in self.providers:
            try:
                result = getattr(provider, method)(match_id)
            except SportsProviderError as exc:
                self._record(exc)
                continue
            except Exception as exc:  # defensive: unexpected provider bug
                self._record_unexpected(provider, exc)
                continue
            if result is not None:
                return result
        return None

    def _record(self, exc: SportsProviderError) -> None:
        message = str(exc)
        if message not in self.runtime_warnings:
            self.runtime_warnings.append(message)

    def _record_unexpected(self, provider: SportsDataProvider, exc: Exception) -> None:
        message = f"{provider.name}: unexpected error ({exc})."
        if message not in self.runtime_warnings:
            self.runtime_warnings.append(message)

    # -- context assembly -----------------------------------------------------

    def build_sports_context(
        self, match_id: str, backed_team: str | None
    ) -> SportsContext | None:
        """Assemble a neutral :class:`SportsContext` for the backed side.

        ``backed_team`` may be a provider team id or a (case-insensitive) team
        name; when it cannot be resolved to home/away, ``home`` is treated as the
        backed side so partial signals are still surfaced. Returns ``None`` only
        when no provider yields any match data at all.
        """
        if not self.available:
            return None
        live = self.get_live_match(match_id)
        stats = self.get_match_statistics(match_id)
        events = self.get_events(match_id)
        injuries = self.get_injuries(match_id)
        lineups = self.get_lineups(match_id)
        if live is None and stats is None and events is None and lineups is None:
            return None
        return build_sports_context(
            match_id,
            backed_team,
            live=live,
            stats=stats,
            events=events,
            injuries=injuries,
            lineups=lineups,
        )


def _team_matches(team: TeamRef | None, backed_team: str | None) -> bool:
    if team is None or not backed_team:
        return False
    needle = str(backed_team).strip().lower()
    if not needle:
        return False
    if team.id is not None and str(team.id).strip().lower() == needle:
        return True
    if team.name is not None and needle in team.name.strip().lower():
        return True
    return False


def _count_events_by_team(
    events: MatchEvents | None,
    *,
    event_type: str,
    home_ref: TeamRef | None,
    away_ref: TeamRef | None,
) -> tuple[int | None, int | None]:
    if events is None:
        return None, None
    home_count = 0
    away_count = 0
    for event in events.events:
        if (event.type or "").strip().lower() != event_type:
            continue
        if event.team is None:
            continue
        if home_ref is not None and _refs_equal(event.team, home_ref):
            home_count += 1
        elif away_ref is not None and _refs_equal(event.team, away_ref):
            away_count += 1
    return home_count, away_count


def _refs_equal(a: TeamRef | None, b: TeamRef | None) -> bool:
    if a is None or b is None:
        return False
    if a.id is not None and b.id is not None:
        return str(a.id) == str(b.id)
    if a.name and b.name:
        return a.name.strip().lower() == b.name.strip().lower()
    return False


def _count_injuries_by_team(
    injuries: Injuries | None,
    *,
    home_ref: TeamRef | None,
    away_ref: TeamRef | None,
) -> tuple[int | None, int | None]:
    if injuries is None:
        return None, None
    home_count = 0
    away_count = 0
    for injury in injuries.injuries:
        if injury.team is None:
            continue
        if home_ref is not None and _refs_equal(injury.team, home_ref):
            home_count += 1
        elif away_ref is not None and _refs_equal(injury.team, away_ref):
            away_count += 1
    return home_count, away_count


def _lineup_for_team(
    lineups: MatchLineups | None, team_ref: TeamRef | None
) -> tuple[str | None, list[str]]:
    if lineups is None or team_ref is None:
        return None, []
    for lineup in lineups.lineups:
        if _refs_equal(lineup.team, team_ref):
            names = [p.name for p in lineup.start_xi if p.name]
            return lineup.formation, names
    return None, []


def _team_for_player(
    lineups: MatchLineups | None, player_name: str | None
) -> TeamRef | None:
    if lineups is None or not player_name:
        return None
    needle = player_name.split(":", 1)[0].strip().lower()
    if not needle:
        return None
    for lineup in lineups.lineups:
        players = [*lineup.start_xi, *lineup.substitutes]
        if any(
            player.name
            and (
                needle in player.name.strip().lower()
                or player.name.strip().lower() in needle
            )
            for player in players
        ):
            return lineup.team
    return None


def build_sports_context(
    match_id: str,
    backed_team: str | None,
    *,
    live: LiveMatch | None = None,
    stats: MatchStatistics | None = None,
    events: MatchEvents | None = None,
    injuries: Injuries | None = None,
    lineups: MatchLineups | None = None,
) -> SportsContext:
    """Pure assembler: normalize provider models into a backed/opponent view.

    Kept side-effect free and provider-agnostic so it is trivial to unit test and
    reuse for any future provider that maps onto the neutral models.
    """
    provider = (
        (live and live.provider)
        or (stats and stats.provider)
        or (events and events.provider)
        or (lineups and lineups.provider)
        or (injuries and injuries.provider)
        or "unknown"
    )

    home_ref = live.home if live else None
    away_ref = live.away if live else None

    backed_is_home = _team_matches(home_ref, backed_team)
    backed_is_away = _team_matches(away_ref, backed_team)
    if not backed_is_home and not backed_is_away:
        player_team = _team_for_player(lineups, backed_team)
        backed_is_home = _refs_equal(player_team, home_ref)
        backed_is_away = _refs_equal(player_team, away_ref)

    status = live.status if live else None
    if not backed_is_home and not backed_is_away:
        return SportsContext(
            provider=provider,
            match_id=str(match_id),
            match_status=(status.short if status else None),
            elapsed_minutes=(status.elapsed if status else None),
        )

    backed_home = backed_is_home
    backed_ref = home_ref if backed_home else away_ref
    opponent_ref = away_ref if backed_home else home_ref

    home_stats = stats.home if stats else TeamStatistics()
    away_stats = stats.away if stats else TeamStatistics()
    stats_for = home_stats if backed_home else away_stats
    stats_against = away_stats if backed_home else home_stats

    subs_home, subs_away = _count_events_by_team(
        events, event_type="subst", home_ref=home_ref, away_ref=away_ref
    )
    inj_home, inj_away = _count_injuries_by_team(
        injuries, home_ref=home_ref, away_ref=away_ref
    )
    formation_home, lineup_home = _lineup_for_team(lineups, home_ref)
    formation_away, lineup_away = _lineup_for_team(lineups, away_ref)

    subs_for, subs_against = (subs_home, subs_away) if backed_home else (subs_away, subs_home)
    inj_for, inj_against = (inj_home, inj_away) if backed_home else (inj_away, inj_home)
    formation_for, formation_against = (
        (formation_home, formation_away) if backed_home else (formation_away, formation_home)
    )
    lineup_for, lineup_against = (
        (lineup_home, lineup_away) if backed_home else (lineup_away, lineup_home)
    )

    return SportsContext(
        provider=provider,
        match_id=str(match_id),
        backed_team=(backed_ref.name if backed_ref else None),
        opponent_team=(opponent_ref.name if opponent_ref else None),
        match_status=(status.short if status else None),
        elapsed_minutes=(status.elapsed if status else None),
        possession_for=stats_for.possession_pct,
        possession_against=stats_against.possession_pct,
        shots_for=stats_for.shots,
        shots_against=stats_against.shots,
        shots_on_target_for=stats_for.shots_on_target,
        shots_on_target_against=stats_against.shots_on_target,
        dangerous_attacks_for=stats_for.dangerous_attacks,
        dangerous_attacks_against=stats_against.dangerous_attacks,
        corners_for=stats_for.corners,
        corners_against=stats_against.corners,
        yellow_cards_for=stats_for.yellow_cards,
        yellow_cards_against=stats_against.yellow_cards,
        red_cards_for=stats_for.red_cards,
        red_cards_against=stats_against.red_cards,
        substitutions_for=subs_for,
        substitutions_against=subs_against,
        injuries_for=inj_for,
        injuries_against=inj_against,
        expected_goals_for=stats_for.expected_goals,
        expected_goals_against=stats_against.expected_goals,
        formation_for=formation_for,
        formation_against=formation_against,
        lineup_for=lineup_for,
        lineup_against=lineup_against,
    )
