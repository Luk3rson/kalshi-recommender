"""Provider-neutral sports data models.

These dataclasses are intentionally small and optional-heavy because external
providers differ by sport and endpoint. The recommendation engine consumes this
normalized layer rather than provider-specific JSON payloads.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TeamRef:
    id: int | str | None
    name: str | None


@dataclass(frozen=True)
class MatchStatus:
    short: str | None = None
    long: str | None = None
    elapsed: int | None = None

    @property
    def is_live(self) -> bool:
        return (self.short or "").upper() in {"1H", "2H", "ET", "BT", "P", "LIVE"}

    @property
    def is_halftime(self) -> bool:
        return (self.short or "").upper() == "HT"

    @property
    def is_finished(self) -> bool:
        return (self.short or "").upper() in {"FT", "AET", "PEN"}


@dataclass(frozen=True)
class LiveMatch:
    provider: str
    match_id: str
    home: TeamRef | None = None
    away: TeamRef | None = None
    status: MatchStatus = field(default_factory=MatchStatus)
    kickoff: dt.datetime | None = None
    raw: dict | None = None


@dataclass(frozen=True)
class TeamStatistics:
    possession_pct: float | None = None
    shots: int | None = None
    shots_on_target: int | None = None
    dangerous_attacks: int | None = None
    corners: int | None = None
    yellow_cards: int | None = None
    red_cards: int | None = None
    expected_goals: float | None = None


@dataclass(frozen=True)
class MatchStatistics:
    provider: str
    match_id: str
    home: TeamStatistics = field(default_factory=TeamStatistics)
    away: TeamStatistics = field(default_factory=TeamStatistics)
    raw: list | dict | None = None


@dataclass(frozen=True)
class LineupPlayer:
    id: int | str | None
    name: str | None
    position: str | None = None
    grid: str | None = None


@dataclass(frozen=True)
class TeamLineup:
    team: TeamRef
    formation: str | None = None
    start_xi: list[LineupPlayer] = field(default_factory=list)
    substitutes: list[LineupPlayer] = field(default_factory=list)
    coach: str | None = None


@dataclass(frozen=True)
class MatchLineups:
    provider: str
    match_id: str
    lineups: list[TeamLineup] = field(default_factory=list)
    raw: list | dict | None = None


@dataclass(frozen=True)
class MatchEvent:
    elapsed: int | None
    team: TeamRef | None
    player: str | None
    assist: str | None
    type: str | None
    detail: str | None
    comments: str | None = None


@dataclass(frozen=True)
class MatchEvents:
    provider: str
    match_id: str
    events: list[MatchEvent] = field(default_factory=list)
    raw: list | dict | None = None


@dataclass(frozen=True)
class Injury:
    team: TeamRef | None
    player: str | None
    reason: str | None = None
    fixture_id: str | None = None


@dataclass(frozen=True)
class Injuries:
    provider: str
    match_id: str
    injuries: list[Injury] = field(default_factory=list)
    raw: list | dict | None = None


@dataclass(frozen=True)
class TeamForm:
    provider: str
    team_id: str
    form: str | None = None
    played: int | None = None
    wins: int | None = None
    draws: int | None = None
    losses: int | None = None
    raw: dict | None = None


@dataclass(frozen=True)
class SportsContext:
    """Provider-neutral recommendation context for one candidate side."""

    provider: str
    match_id: str
    backed_team: str | None = None
    opponent_team: str | None = None
    match_status: str | None = None
    elapsed_minutes: int | None = None
    possession_for: float | None = None
    possession_against: float | None = None
    shots_for: int | None = None
    shots_against: int | None = None
    shots_on_target_for: int | None = None
    shots_on_target_against: int | None = None
    dangerous_attacks_for: int | None = None
    dangerous_attacks_against: int | None = None
    corners_for: int | None = None
    corners_against: int | None = None
    yellow_cards_for: int | None = None
    yellow_cards_against: int | None = None
    red_cards_for: int | None = None
    red_cards_against: int | None = None
    substitutions_for: int | None = None
    substitutions_against: int | None = None
    injuries_for: int | None = None
    injuries_against: int | None = None
    expected_goals_for: float | None = None
    expected_goals_against: float | None = None
    formation_for: str | None = None
    formation_against: str | None = None
    lineup_for: list[str] = field(default_factory=list)
    lineup_against: list[str] = field(default_factory=list)
