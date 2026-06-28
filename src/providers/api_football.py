"""API-Football provider implementation.

API-Football uses fixture IDs and the ``x-apisports-key`` header. This client is
kept provider-specific; the rest of the app should consume ``SportsDataProvider``
or provider-neutral models.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from providers.base import SportsDataProvider, SportsProviderError
from providers.cache import ProviderTTLConfig, TTLCache
from providers.models import (
    Injuries,
    Injury,
    LineupPlayer,
    LiveMatch,
    MatchEvent,
    MatchEvents,
    MatchLineups,
    MatchStatistics,
    MatchStatus,
    TeamForm,
    TeamLineup,
    TeamRef,
    TeamStatistics,
)

API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
API_FOOTBALL_PROVIDER_NAME = "api-football"


class APIFootballProvider(SportsDataProvider):
    name = API_FOOTBALL_PROVIDER_NAME

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = API_FOOTBALL_BASE_URL,
        timeout: float = 10.0,
        cache: TTLCache[Any] | None = None,
        ttl_config: ProviderTTLConfig | None = None,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache = cache or TTLCache()
        self.ttl_config = ttl_config or ProviderTTLConfig()
        self.max_retries = max(0, max_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)
        self.session = session or requests.Session()
        self._fixture_statuses: dict[str, str | None] = {}

    def get_live_match(self, match_id: str) -> LiveMatch | None:
        data = self._get("fixtures", {"id": match_id}, cache_status=None)
        rows = data.get("response") or []
        if not rows:
            return None
        row = rows[0]
        fixture = row.get("fixture") or {}
        teams = row.get("teams") or {}
        status = fixture.get("status") or {}
        self._fixture_statuses[str(match_id)] = status.get("short")
        return LiveMatch(
            provider=self.name,
            match_id=str(match_id),
            home=_team_ref(teams.get("home")),
            away=_team_ref(teams.get("away")),
            status=MatchStatus(
                short=status.get("short"),
                long=status.get("long"),
                elapsed=_int_or_none(status.get("elapsed")),
            ),
            kickoff=_parse_provider_ts(fixture.get("date")),
            raw=row,
        )

    def get_lineups(self, match_id: str) -> MatchLineups | None:
        data = self._get(
            "fixtures/lineups",
            {"fixture": match_id},
            cache_status=self._fixture_statuses.get(str(match_id)),
        )
        rows = data.get("response") or []
        lineups = []
        for row in rows:
            team = _team_ref(row.get("team"))
            if team is None:
                continue
            lineups.append(
                TeamLineup(
                    team=team,
                    formation=row.get("formation"),
                    start_xi=[
                        _lineup_player(item.get("player") or {})
                        for item in row.get("startXI") or []
                    ],
                    substitutes=[
                        _lineup_player(item.get("player") or {})
                        for item in row.get("substitutes") or []
                    ],
                    coach=(row.get("coach") or {}).get("name"),
                )
            )
        return MatchLineups(provider=self.name, match_id=str(match_id), lineups=lineups, raw=rows)

    def get_match_statistics(self, match_id: str) -> MatchStatistics | None:
        data = self._get(
            "fixtures/statistics",
            {"fixture": match_id},
            cache_status=self._fixture_statuses.get(str(match_id)),
        )
        rows = data.get("response") or []
        if not rows:
            return None
        home = _team_statistics(rows[0].get("statistics") or [])
        away = _team_statistics(rows[1].get("statistics") or []) if len(rows) > 1 else TeamStatistics()
        return MatchStatistics(provider=self.name, match_id=str(match_id), home=home, away=away, raw=rows)

    def get_events(self, match_id: str) -> MatchEvents | None:
        data = self._get(
            "fixtures/events",
            {"fixture": match_id},
            cache_status=self._fixture_statuses.get(str(match_id)),
        )
        rows = data.get("response") or []
        events = []
        for row in rows:
            events.append(
                MatchEvent(
                    elapsed=_int_or_none((row.get("time") or {}).get("elapsed")),
                    team=_team_ref(row.get("team")),
                    player=(row.get("player") or {}).get("name"),
                    assist=(row.get("assist") or {}).get("name"),
                    type=row.get("type"),
                    detail=row.get("detail"),
                    comments=row.get("comments"),
                )
            )
        return MatchEvents(provider=self.name, match_id=str(match_id), events=events, raw=rows)

    def get_injuries(self, match_id: str) -> Injuries | None:
        data = self._get(
            "injuries",
            {"fixture": match_id},
            cache_status=self._fixture_statuses.get(str(match_id)),
        )
        rows = data.get("response") or []
        injuries = []
        for row in rows:
            injuries.append(
                Injury(
                    team=_team_ref(row.get("team")),
                    player=(row.get("player") or {}).get("name"),
                    reason=(row.get("player") or {}).get("reason") or row.get("reason"),
                    fixture_id=str(((row.get("fixture") or {}).get("id")) or match_id),
                )
            )
        return Injuries(provider=self.name, match_id=str(match_id), injuries=injuries, raw=rows)

    def get_team_form(
        self, team_id: str, *, league_id: str | None = None, season: int | None = None
    ) -> TeamForm | None:
        if not league_id or season is None:
            return None
        data = self._get(
            "teams/statistics",
            {"team": team_id, "league": league_id, "season": season},
            cache_status="PRE",
        )
        row = data.get("response") or {}
        fixtures = row.get("fixtures") or {}
        wins = (fixtures.get("wins") or {}).get("total")
        draws = (fixtures.get("draws") or {}).get("total")
        losses = (fixtures.get("loses") or {}).get("total")
        played = (fixtures.get("played") or {}).get("total")
        return TeamForm(
            provider=self.name,
            team_id=str(team_id),
            form=row.get("form"),
            played=_int_or_none(played),
            wins=_int_or_none(wins),
            draws=_int_or_none(draws),
            losses=_int_or_none(losses),
            raw=row,
        )

    def find_fixture(
        self,
        *,
        home_team: str | None = None,
        away_team: str | None = None,
        date: str | None = None,
    ) -> str | None:
        """Resolve a fixture id from team names on a given ISO date (YYYY-MM-DD).

        Fetches the day's fixtures (cached) and matches the two teams in either
        home/away orientation, since the external matchup may not agree with the
        provider on which side is home.
        """
        if not date:
            return None
        home_n = _norm_team(home_team)
        away_n = _norm_team(away_team)
        if not home_n and not away_n:
            return None
        data = self._get("fixtures", {"date": date}, cache_status="PRE")
        for row in data.get("response") or []:
            teams = row.get("teams") or {}
            row_home = _norm_team((teams.get("home") or {}).get("name"))
            row_away = _norm_team((teams.get("away") or {}).get("name"))
            if _teams_match(home_n, away_n, row_home, row_away):
                fixture_id = (row.get("fixture") or {}).get("id")
                if fixture_id is not None:
                    return str(fixture_id)
        return None

    def _get(
        self,
        path: str,
        params: dict[str, Any],
        *,
        cache_status: str | None = None,
    ) -> dict[str, Any]:
        cache_key = _cache_key(path, params)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"x-apisports-key": self.api_key}
        last_response: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url, params=params, headers=headers, timeout=self.timeout
                )
            except requests.RequestException as exc:
                raise SportsProviderError(self.name, f"network error: {exc}") from exc
            last_response = response
            if response.status_code != 429:
                break
            if attempt >= self.max_retries:
                break
            retry_after = _retry_after_seconds(response)
            delay = retry_after if retry_after is not None else self.backoff_base_seconds * (2 ** attempt)
            time.sleep(delay)

        if last_response is None:
            raise SportsProviderError(self.name, "request was not sent")
        if last_response.status_code >= 400:
            raise SportsProviderError(
                self.name,
                _error_message(last_response),
                status_code=last_response.status_code,
            )
        try:
            payload = last_response.json()
        except ValueError as exc:
            raise SportsProviderError(self.name, "invalid JSON response") from exc

        ttl = self.ttl_config.ttl_for_status(cache_status or _fixture_status(payload))
        self.cache.set(cache_key, payload, ttl)
        return payload


def build_api_football_provider(
    cache: TTLCache[Any] | None = None,
) -> tuple[APIFootballProvider | None, str | None]:
    """Build API-Football from environment config without raising.

    Returns ``(provider, warning)``. ``provider`` is ``None`` when the provider
    is disabled or misconfigured; ``warning`` carries a human-readable reason
    when an enabled provider could not be constructed. An optional shared
    ``cache`` is injected so all callers reuse the same cached responses.
    """

    enabled = os.getenv("API_FOOTBALL_ENABLED", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return None, None
    api_key = os.getenv("API_FOOTBALL_API_KEY", "").strip()
    if not api_key:
        return None, "API-Football is enabled but API_FOOTBALL_API_KEY is not set."
    base_url = os.getenv("API_FOOTBALL_BASE_URL", API_FOOTBALL_BASE_URL).strip()
    return APIFootballProvider(api_key, base_url=base_url, cache=cache), None


def _norm_team(name: Any) -> str:
    return str(name or "").strip().lower()


def _name_contains(needle: str, haystack: str) -> bool:
    if not needle or not haystack:
        return False
    return needle in haystack or haystack in needle


def _teams_match(home_n: str, away_n: str, row_home: str, row_away: str) -> bool:
    """Match a (home, away) query against a fixture's teams in either order."""
    if home_n and away_n:
        same = _name_contains(home_n, row_home) and _name_contains(away_n, row_away)
        swapped = _name_contains(home_n, row_away) and _name_contains(away_n, row_home)
        return same or swapped
    single = home_n or away_n
    return _name_contains(single, row_home) or _name_contains(single, row_away)


def _team_ref(data: dict[str, Any] | None) -> TeamRef | None:
    if not isinstance(data, dict):
        return None
    return TeamRef(id=data.get("id"), name=data.get("name"))


def _lineup_player(data: dict[str, Any]) -> LineupPlayer:
    return LineupPlayer(
        id=data.get("id"),
        name=data.get("name"),
        position=data.get("pos"),
        grid=data.get("grid"),
    )


def _team_statistics(rows: list[dict[str, Any]]) -> TeamStatistics:
    stats = {_stat_key(row.get("type")): row.get("value") for row in rows}
    return TeamStatistics(
        possession_pct=_percent(stats.get("ball_possession")),
        shots=_int_or_none(stats.get("total_shots")),
        shots_on_target=_int_or_none(stats.get("shots_on_goal")),
        dangerous_attacks=_int_or_none(stats.get("dangerous_attacks")),
        corners=_int_or_none(stats.get("corner_kicks")),
        yellow_cards=_int_or_none(stats.get("yellow_cards")),
        red_cards=_int_or_none(stats.get("red_cards")),
        expected_goals=_float_or_none(stats.get("expected_goals")),
    )


def _stat_key(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _percent(value: Any) -> float | None:
    if isinstance(value, str) and value.endswith("%"):
        value = value[:-1]
    return _float_or_none(value)


def _int_or_none(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_provider_ts(value: Any):
    if not value:
        return None
    try:
        return __import__("datetime").datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _cache_key(path: str, params: dict[str, Any]) -> str:
    query = "&".join(f"{key}={params[key]}" for key in sorted(params))
    return f"api-football:{path}?{query}"


def _fixture_status(payload: dict[str, Any]) -> str | None:
    rows = payload.get("response") or []
    if not rows or not isinstance(rows, list):
        return None
    fixture = (rows[0] or {}).get("fixture") or {}
    status = fixture.get("status") or {}
    return status.get("short")


def _retry_after_seconds(response: requests.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text or response.reason
    errors = payload.get("errors")
    if errors:
        return str(errors)
    message = payload.get("message")
    return str(message or response.reason)
