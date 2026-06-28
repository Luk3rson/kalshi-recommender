"""Unit tests for provider selection, graceful degradation, and context build."""

from __future__ import annotations

from providers.base import SportsDataProvider, SportsProviderError
from providers.manager import SportsDataManager, build_sports_context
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
    TeamLineup,
    TeamRef,
    TeamStatistics,
)

HOME = TeamRef(id=1, name="Home FC")
AWAY = TeamRef(id=2, name="Away United")


class _StubProvider(SportsDataProvider):
    def __init__(self, name="stub", **payloads):
        self.name = name
        self._payloads = payloads
        self.calls: list[str] = []

    def _ret(self, key, match_id):
        self.calls.append(key)
        value = self._payloads.get(key, "missing")
        if isinstance(value, Exception):
            raise value
        if value == "missing":
            return None
        return value

    def get_live_match(self, match_id):
        return self._ret("live", match_id)

    def get_lineups(self, match_id):
        return self._ret("lineups", match_id)

    def get_match_statistics(self, match_id):
        return self._ret("stats", match_id)

    def get_events(self, match_id):
        return self._ret("events", match_id)

    def get_injuries(self, match_id):
        return self._ret("injuries", match_id)

    def get_team_form(self, team_id, *, league_id=None, season=None):
        return self._ret("form", team_id)

    def find_fixture(self, *, home_team=None, away_team=None, date=None):
        self.calls.append("find")
        value = self._payloads.get("fixture", None)
        if isinstance(value, Exception):
            raise value
        return value


def _live(status="2H", elapsed=80):
    return LiveMatch(
        provider="stub",
        match_id="1",
        home=HOME,
        away=AWAY,
        status=MatchStatus(short=status, elapsed=elapsed),
    )


# -- selection / degradation -------------------------------------------------


def test_empty_manager_is_unavailable():
    mgr = SportsDataManager([])
    assert mgr.available is False
    assert mgr.get_live_match("1") is None
    assert mgr.build_sports_context("1", "Home FC") is None


def test_priority_first_non_none_wins():
    p1 = _StubProvider(name="p1")  # returns None for live
    p2 = _StubProvider(name="p2", live=_live())
    mgr = SportsDataManager([p1, p2])
    match = mgr.get_live_match("1")
    assert match is not None
    assert p1.calls == ["live"] and p2.calls == ["live"]


def test_provider_error_is_swallowed_and_recorded():
    boom = _StubProvider(name="boom", live=SportsProviderError("boom", "429 limit", 429))
    fallback = _StubProvider(name="fallback", live=_live())
    mgr = SportsDataManager([boom, fallback])
    match = mgr.get_live_match("1")
    assert match is not None  # degraded gracefully to the next provider
    assert any("boom" in w for w in mgr.runtime_warnings)


def test_unexpected_error_is_swallowed():
    broken = _StubProvider(name="broken", live=ValueError("kaboom"))
    mgr = SportsDataManager([broken])
    assert mgr.get_live_match("1") is None
    assert any("unexpected error" in w for w in mgr.runtime_warnings)


def test_team_form_degrades_gracefully():
    boom = _StubProvider(name="boom", form=SportsProviderError("boom", "down"))
    ok = _StubProvider(name="ok")
    mgr = SportsDataManager([boom, ok])
    assert mgr.get_team_form("1", league_id="39", season=2026) is None
    mgr.reset_runtime_warnings()
    assert mgr.runtime_warnings == []


def test_from_env_builds_only_enabled(monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_ENABLED", "1")
    monkeypatch.setenv("API_FOOTBALL_API_KEY", "k")
    mgr = SportsDataManager.from_env()
    assert mgr.available is True
    assert "api-football" in mgr.provider_names


def test_from_env_collects_warning_when_misconfigured(monkeypatch):
    monkeypatch.setenv("API_FOOTBALL_ENABLED", "1")
    monkeypatch.delenv("API_FOOTBALL_API_KEY", raising=False)
    mgr = SportsDataManager.from_env()
    assert mgr.available is False
    assert any("API_FOOTBALL_API_KEY" in w for w in mgr.warnings)


def test_from_env_builder_crash_is_contained(monkeypatch):
    def _boom(_cache):
        raise RuntimeError("wiring blew up")

    mgr = SportsDataManager.from_env(registry=[("bad", _boom)])
    assert mgr.available is False
    assert any("wiring blew up" in w for w in mgr.warnings)


def test_resolve_fixture_returns_first_match():
    p1 = _StubProvider(name="p1")  # fixture None
    p2 = _StubProvider(name="p2", fixture="999")
    mgr = SportsDataManager([p1, p2])
    assert mgr.resolve_fixture(home_team="A", away_team="B", date="2026-06-26") == "999"


def test_resolve_fixture_degrades_on_error():
    boom = _StubProvider(name="boom", fixture=SportsProviderError("boom", "rate limit"))
    ok = _StubProvider(name="ok", fixture="123")
    mgr = SportsDataManager([boom, ok])
    assert mgr.resolve_fixture(home_team="A", away_team="B", date="2026-06-26") == "123"
    assert any("boom" in w for w in mgr.runtime_warnings)


def test_resolve_fixture_none_when_unresolved():
    mgr = SportsDataManager([_StubProvider(name="p")])
    assert mgr.resolve_fixture(home_team="A", away_team="B", date="2026-06-26") is None


# -- context assembly --------------------------------------------------------


def _full_payloads(backed_home=True):
    stats = MatchStatistics(
        provider="stub",
        match_id="1",
        home=TeamStatistics(
            possession_pct=62.0, shots=15, shots_on_target=7, corners=8,
            yellow_cards=1, red_cards=0, expected_goals=2.1, dangerous_attacks=40,
        ),
        away=TeamStatistics(
            possession_pct=38.0, shots=5, shots_on_target=2, corners=2,
            yellow_cards=3, red_cards=1, expected_goals=0.6, dangerous_attacks=12,
        ),
    )
    events = MatchEvents(
        provider="stub",
        match_id="1",
        events=[
            MatchEvent(elapsed=70, team=HOME, player="A", assist=None, type="subst", detail="sub"),
            MatchEvent(elapsed=75, team=HOME, player="B", assist=None, type="subst", detail="sub"),
            MatchEvent(elapsed=80, team=AWAY, player="C", assist=None, type="subst", detail="sub"),
            MatchEvent(elapsed=60, team=AWAY, player="D", assist=None, type="Card", detail="Red Card"),
        ],
    )
    injuries = Injuries(
        provider="stub",
        match_id="1",
        injuries=[Injury(team=AWAY, player="X", reason="Knock")],
    )
    lineups = MatchLineups(
        provider="stub",
        match_id="1",
        lineups=[
            TeamLineup(team=HOME, formation="4-3-3", start_xi=[LineupPlayer(id=10, name="Striker")]),
            TeamLineup(team=AWAY, formation="5-4-1", start_xi=[LineupPlayer(id=20, name="Keeper")]),
        ],
    )
    return dict(live=_live(), stats=stats, events=events, injuries=injuries, lineups=lineups)


def test_build_context_backed_home_orients_for_against():
    ctx = build_sports_context("1", "Home FC", **_full_payloads())
    assert ctx.backed_team == "Home FC"
    assert ctx.opponent_team == "Away United"
    assert ctx.match_status == "2H"
    assert ctx.elapsed_minutes == 80
    assert ctx.possession_for == 62.0 and ctx.possession_against == 38.0
    assert ctx.shots_for == 15 and ctx.shots_against == 5
    assert ctx.red_cards_for == 0 and ctx.red_cards_against == 1
    assert ctx.substitutions_for == 2 and ctx.substitutions_against == 1
    assert ctx.injuries_for == 0 and ctx.injuries_against == 1
    assert ctx.formation_for == "4-3-3" and ctx.formation_against == "5-4-1"
    assert ctx.lineup_for == ["Striker"] and ctx.lineup_against == ["Keeper"]
    assert ctx.expected_goals_for == 2.1


def test_build_context_backed_away_flips_orientation():
    ctx = build_sports_context("1", "Away United", **_full_payloads())
    assert ctx.backed_team == "Away United"
    assert ctx.possession_for == 38.0 and ctx.possession_against == 62.0
    assert ctx.shots_for == 5 and ctx.shots_against == 15
    assert ctx.red_cards_for == 1 and ctx.red_cards_against == 0
    assert ctx.substitutions_for == 1 and ctx.substitutions_against == 2
    assert ctx.formation_for == "5-4-1"


def test_build_context_unresolved_team_omits_directional_signals():
    ctx = build_sports_context("1", "Nonexistent", **_full_payloads())
    assert ctx.backed_team is None
    assert ctx.possession_for is None
    assert ctx.match_status == "2H"


def test_build_context_resolves_player_to_lineup_team():
    ctx = build_sports_context("1", "Striker: 1+", **_full_payloads())
    assert ctx.backed_team == "Home FC"
    assert ctx.possession_for == 62.0


def test_build_context_match_id_by_team_id():
    ctx = build_sports_context("1", "2", **_full_payloads())  # away id
    assert ctx.backed_team == "Away United"


def test_manager_build_context_end_to_end():
    provider = _StubProvider(name="stub", **_full_payloads())
    mgr = SportsDataManager([provider])
    ctx = mgr.build_sports_context("1", "Home FC")
    assert ctx is not None
    assert ctx.shots_for == 15


def test_build_context_handles_missing_subsets():
    # Only live data present; everything else absent must not crash.
    ctx = build_sports_context("1", "Home FC", live=_live())
    assert ctx.shots_for is None
    assert ctx.substitutions_for is None
    assert ctx.injuries_for is None
    assert ctx.formation_for is None
    assert ctx.lineup_for == []
