"""Unit tests for the API-Football provider client (HTTP mocked)."""

from __future__ import annotations

import pytest
import requests
import requests_mock

from providers.api_football import (
    API_FOOTBALL_BASE_URL,
    APIFootballProvider,
    build_api_football_provider,
)
from providers.base import SportsProviderError
from providers.cache import TTLCache

FIXTURE_ID = "12345"


def _provider(**kwargs) -> APIFootballProvider:
    kwargs.setdefault("backoff_base_seconds", 0.0)
    return APIFootballProvider("test-key", **kwargs)


def _fixtures_payload(short="1H", elapsed=30):
    return {
        "response": [
            {
                "fixture": {
                    "id": int(FIXTURE_ID),
                    "date": "2026-06-26T18:00:00+00:00",
                    "status": {"short": short, "long": "First Half", "elapsed": elapsed},
                },
                "teams": {
                    "home": {"id": 1, "name": "Home FC"},
                    "away": {"id": 2, "name": "Away United"},
                },
            }
        ]
    }


def test_requires_api_key():
    with pytest.raises(ValueError):
        APIFootballProvider("")


def test_get_live_match_parses_status_and_teams():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", json=_fixtures_payload())
        match = _provider().get_live_match(FIXTURE_ID)

    assert match is not None
    assert match.provider == "api-football"
    assert match.home.name == "Home FC"
    assert match.away.name == "Away United"
    assert match.status.short == "1H"
    assert match.status.elapsed == 30
    assert match.status.is_live is True
    assert match.kickoff is not None
    # The provider key must be sent as a header, never in the URL.
    assert m.last_request.headers["x-apisports-key"] == "test-key"


def test_get_live_match_empty_response_returns_none():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", json={"response": []})
        assert _provider().get_live_match(FIXTURE_ID) is None


def test_get_match_statistics_normalizes_types():
    payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Home FC"},
                "statistics": [
                    {"type": "Ball Possession", "value": "63%"},
                    {"type": "Total Shots", "value": 14},
                    {"type": "Shots on Goal", "value": 6},
                    {"type": "Corner Kicks", "value": 7},
                    {"type": "Yellow Cards", "value": 2},
                    {"type": "Red Cards", "value": 1},
                    {"type": "expected_goals", "value": "1.8"},
                ],
            },
            {
                "team": {"id": 2, "name": "Away United"},
                "statistics": [
                    {"type": "Ball Possession", "value": "37%"},
                    {"type": "Total Shots", "value": 4},
                ],
            },
        ]
    }
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures/statistics", json=payload)
        stats = _provider().get_match_statistics(FIXTURE_ID)

    assert stats.home.possession_pct == 63.0
    assert stats.home.shots == 14
    assert stats.home.shots_on_target == 6
    assert stats.home.corners == 7
    assert stats.home.red_cards == 1
    assert stats.home.expected_goals == 1.8
    assert stats.away.possession_pct == 37.0
    assert stats.away.shots == 4
    assert stats.away.shots_on_target is None


def test_get_match_statistics_empty_returns_none():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures/statistics", json={"response": []})
        assert _provider().get_match_statistics(FIXTURE_ID) is None


def test_get_lineups_parses_formation_and_players():
    payload = {
        "response": [
            {
                "team": {"id": 1, "name": "Home FC"},
                "formation": "4-3-3",
                "coach": {"name": "Coach A"},
                "startXI": [{"player": {"id": 10, "name": "Striker", "pos": "F", "grid": "4:1"}}],
                "substitutes": [{"player": {"id": 20, "name": "Sub", "pos": "M"}}],
            }
        ]
    }
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures/lineups", json=payload)
        lineups = _provider().get_lineups(FIXTURE_ID)

    assert len(lineups.lineups) == 1
    team = lineups.lineups[0]
    assert team.formation == "4-3-3"
    assert team.coach == "Coach A"
    assert team.start_xi[0].name == "Striker"
    assert team.substitutes[0].name == "Sub"


def test_get_events_and_injuries():
    events_payload = {
        "response": [
            {
                "time": {"elapsed": 80},
                "team": {"id": 1, "name": "Home FC"},
                "player": {"name": "Striker"},
                "assist": {"name": "Winger"},
                "type": "subst",
                "detail": "Substitution 1",
            }
        ]
    }
    injuries_payload = {
        "response": [
            {
                "team": {"id": 2, "name": "Away United"},
                "player": {"name": "Defender", "reason": "Knee"},
                "fixture": {"id": int(FIXTURE_ID)},
            }
        ]
    }
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures/events", json=events_payload)
        m.get(f"{API_FOOTBALL_BASE_URL}/injuries", json=injuries_payload)
        provider = _provider()
        events = provider.get_events(FIXTURE_ID)
        injuries = provider.get_injuries(FIXTURE_ID)

    assert events.events[0].type == "subst"
    assert events.events[0].elapsed == 80
    assert injuries.injuries[0].player == "Defender"
    assert injuries.injuries[0].reason == "Knee"


def test_get_team_form_needs_league_and_season():
    provider = _provider()
    assert provider.get_team_form("1") is None  # missing league/season -> no call


def test_get_team_form_parses_record():
    payload = {
        "response": {
            "form": "WWDLW",
            "fixtures": {
                "played": {"total": 10},
                "wins": {"total": 6},
                "draws": {"total": 2},
                "loses": {"total": 2},
            },
        }
    }
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/teams/statistics", json=payload)
        form = _provider().get_team_form("1", league_id="39", season=2026)

    assert form.form == "WWDLW"
    assert form.played == 10
    assert form.wins == 6
    assert form.losses == 2


def test_caching_avoids_duplicate_requests():
    cache: TTLCache = TTLCache()
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures/statistics", json={
            "response": [{"team": {"id": 1, "name": "H"}, "statistics": []}]
        })
        provider = _provider(cache=cache)
        provider.get_match_statistics(FIXTURE_ID)
        provider.get_match_statistics(FIXTURE_ID)
        assert m.call_count == 1  # second call served from cache


def test_429_retries_with_backoff_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("providers.api_football.time.sleep", lambda s: sleeps.append(s))
    responses = [
        {"status_code": 429, "headers": {"Retry-After": "0"}},
        {"json": _fixtures_payload(), "status_code": 200},
    ]
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", responses)
        match = _provider(max_retries=3).get_live_match(FIXTURE_ID)

    assert match is not None
    assert len(sleeps) == 1  # backed off exactly once before the success


def test_429_exhausts_retries_raises(monkeypatch):
    monkeypatch.setattr("providers.api_football.time.sleep", lambda s: None)
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", status_code=429)
        with pytest.raises(SportsProviderError) as exc:
            _provider(max_retries=2).get_live_match(FIXTURE_ID)
    assert exc.value.status_code == 429


def test_http_error_raises_provider_error():
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_FOOTBALL_BASE_URL}/fixtures",
            status_code=403,
            json={"errors": {"token": "invalid"}},
        )
        with pytest.raises(SportsProviderError) as exc:
            _provider().get_live_match(FIXTURE_ID)
    assert exc.value.status_code == 403
    assert "invalid" in str(exc.value)


def test_network_error_raises_provider_error():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", exc=requests.exceptions.ConnectTimeout)
        with pytest.raises(SportsProviderError):
            _provider().get_live_match(FIXTURE_ID)


def test_invalid_json_raises_provider_error():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", text="not json")
        with pytest.raises(SportsProviderError):
            _provider().get_live_match(FIXTURE_ID)


def _fixtures_by_date_payload():
    return {
        "response": [
            {
                "fixture": {"id": 555, "date": "2026-06-26T18:00:00+00:00"},
                "teams": {
                    "home": {"id": 1, "name": "Netherlands"},
                    "away": {"id": 2, "name": "Sweden"},
                },
            },
            {
                "fixture": {"id": 777, "date": "2026-06-26T21:00:00+00:00"},
                "teams": {
                    "home": {"id": 3, "name": "France"},
                    "away": {"id": 4, "name": "Germany"},
                },
            },
        ]
    }


def test_find_fixture_matches_by_name():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", json=_fixtures_by_date_payload())
        fid = _provider().find_fixture(
            home_team="Netherlands", away_team="Sweden", date="2026-06-26"
        )
    assert fid == "555"


def test_find_fixture_matches_swapped_orientation():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", json=_fixtures_by_date_payload())
        # Query gives Sweden as "home" but the fixture has them away -> still matches.
        fid = _provider().find_fixture(
            home_team="Sweden", away_team="Netherlands", date="2026-06-26"
        )
    assert fid == "555"


def test_find_fixture_no_match_returns_none():
    with requests_mock.Mocker() as m:
        m.get(f"{API_FOOTBALL_BASE_URL}/fixtures", json=_fixtures_by_date_payload())
        fid = _provider().find_fixture(
            home_team="Brazil", away_team="Argentina", date="2026-06-26"
        )
    assert fid is None


def test_find_fixture_requires_date_and_team():
    provider = _provider()
    assert provider.find_fixture(home_team="Netherlands", away_team="Sweden") is None
    assert provider.find_fixture(date="2026-06-26") is None


def test_build_from_env_disabled_by_default(monkeypatch):
    monkeypatch.delenv("API_FOOTBALL_ENABLED", raising=False)
    provider, warning = build_api_football_provider()
    assert provider is None
    assert warning is None


def test_build_from_env_enabled_without_key_warns(monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_ENABLED", "true")
    monkeypatch.delenv("API_FOOTBALL_API_KEY", raising=False)
    provider, warning = build_api_football_provider()
    assert provider is None
    assert warning is not None and "API_FOOTBALL_API_KEY" in warning


def test_build_from_env_enabled_with_key(monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_ENABLED", "1")
    monkeypatch.setenv("API_FOOTBALL_API_KEY", "secret")
    shared = TTLCache()
    provider, warning = build_api_football_provider(shared)
    assert isinstance(provider, APIFootballProvider)
    assert warning is None
    assert provider.cache is shared  # shared cache is injected
