"""Unit tests for the deterministic recommendation engine."""

from __future__ import annotations

from kalshi.recommendations import (
    ACTION_BUY,
    ACTION_NO_BET,
    ACTION_REDUCE_EXPOSURE,
    ACTION_SMALL_POSITION,
    ACTION_STRONG_BUY,
    ACTION_WATCH,
    RecommendationInput,
    recommend,
)
from providers.models import SportsContext


def _input(**overrides) -> RecommendationInput:
    values = {
        "market_price": 0.50,
        "implied_probability": 0.50,
        "estimated_probability": 0.535,
        "edge": 0.025,
        "raw_edge": 0.035,
        "kelly_fraction": 0.03,
        "fractional_kelly": 0.015,
        "expected_fees": 0.01,
        "sharpe": 0.10,
        "annualized_sharpe": 2.0,
        "bankroll": 1000.0,
    }
    values.update(overrides)
    return RecommendationInput(**values)


def test_positive_edge_recommends_buy():
    rec = recommend(_input())

    assert rec.action == ACTION_BUY
    assert rec.score >= 75
    assert any("Positive expected value" in reason for reason in rec.reasons)


def test_negative_edge_recommends_no_bet():
    rec = recommend(
        _input(
            estimated_probability=0.48,
            edge=-0.03,
            raw_edge=-0.02,
            kelly_fraction=0.0,
            fractional_kelly=0.0,
            sharpe=-0.08,
        )
    )

    assert rec.action == ACTION_NO_BET
    assert any("Negative expected value" in warning for warning in rec.warnings)


def test_edge_removed_by_fees_recommends_no_bet():
    rec = recommend(
        _input(
            estimated_probability=0.515,
            edge=-0.005,
            raw_edge=0.015,
            kelly_fraction=0.0,
            fractional_kelly=0.0,
        )
    )

    assert rec.action == ACTION_NO_BET
    assert any("Fees remove the raw edge" in warning for warning in rec.warnings)


def test_high_correlation_caps_to_small_position():
    rec = recommend(
        _input(
            edge=0.08,
            estimated_probability=0.59,
            raw_edge=0.09,
            kelly_fraction=0.12,
            fractional_kelly=0.06,
            sharpe=0.35,
            max_correlation=0.82,
        )
    )

    assert rec.action == ACTION_SMALL_POSITION
    assert rec.score <= 64
    assert any("correlation is high" in warning for warning in rec.warnings)


def test_excessive_volatility_caps_to_small_position():
    rec = recommend(
        _input(
            edge=0.08,
            estimated_probability=0.59,
            raw_edge=0.09,
            kelly_fraction=0.12,
            fractional_kelly=0.06,
            sharpe=0.35,
            volatility=0.35,
        )
    )

    assert rec.action == ACTION_SMALL_POSITION
    assert any("volatility is excessive" in warning for warning in rec.warnings)


def test_low_liquidity_reduces_but_keeps_watchable_trade():
    rec = recommend(_input(liquidity=40.0))

    assert rec.action in {ACTION_WATCH, ACTION_NO_BET}
    assert any("Liquidity is poor" in warning for warning in rec.warnings)


def test_zero_kelly_recommends_no_bet():
    rec = recommend(_input(kelly_fraction=0.0, fractional_kelly=0.0))

    assert rec.action == ACTION_NO_BET
    assert any("Kelly sizing recommends no position" in warning for warning in rec.warnings)


def test_portfolio_overexposure_recommends_reduce_exposure():
    rec = recommend(_input(portfolio_exposure=0.18))

    assert rec.action == ACTION_REDUCE_EXPOSURE
    assert rec.score <= 35
    assert any("Existing related exposure" in warning for warning in rec.warnings)


def _ctx(**overrides) -> SportsContext:
    values = {"provider": "stub", "match_id": "1", "backed_team": "Home", "opponent_team": "Away"}
    values.update(overrides)
    return SportsContext(**values)


def test_sports_context_favorable_signals_add_reasons():
    favorable = _ctx(
        elapsed_minutes=80,
        possession_for=64.0,
        possession_against=36.0,
        shots_for=16,
        shots_against=4,
        shots_on_target_for=7,
        shots_on_target_against=1,
        expected_goals_for=2.2,
        expected_goals_against=0.5,
        corners_for=8,
        corners_against=2,
        red_cards_for=0,
        red_cards_against=1,
        substitutions_for=3,
        substitutions_against=1,
        formation_for="4-3-3",
    )
    baseline = recommend(_input())
    rec = recommend(_input(sports_context=favorable))

    assert rec.score > baseline.score  # signals are additive and favorable
    assert any("opponent has 1 more red card" in r for r in rec.reasons)
    assert any("controlling possession" in r for r in rec.reasons)
    assert any("leads total shots" in r for r in rec.reasons)
    assert any("leads shots on target" in r for r in rec.reasons)
    assert any("leads xG" in r for r in rec.reasons)
    assert any("late-game pressure" in r for r in rec.reasons)
    assert any("backed formation is 4-3-3" in r for r in rec.reasons)


def test_sports_context_adverse_signals_add_warnings():
    adverse = _ctx(
        possession_for=30.0,
        possession_against=70.0,
        shots_for=3,
        shots_against=12,
        shots_on_target_for=1,
        shots_on_target_against=6,
        expected_goals_for=0.3,
        expected_goals_against=1.9,
        red_cards_for=1,
        red_cards_against=0,
        injuries_for=2,
        injuries_against=0,
    )
    rec = recommend(_input(sports_context=adverse))

    assert any("more red card" in w for w in rec.warnings)
    assert any("trails possession" in w for w in rec.warnings)
    assert any("trails total shots" in w for w in rec.warnings)
    assert any("listed injury concern" in w for w in rec.warnings)


def test_sports_context_does_not_change_kelly_inputs():
    # Sports signals only adjust the score/reasons, never the financial inputs.
    base = _input()
    with_ctx = _input(sports_context=_ctx(red_cards_against=1, red_cards_for=0))
    assert base.kelly_fraction == with_ctx.kelly_fraction
    assert base.fractional_kelly == with_ctx.fractional_kelly
    assert base.edge == with_ctx.edge


def test_best_case_can_be_strong_buy():
    rec = recommend(
        _input(
            edge=0.08,
            estimated_probability=0.59,
            raw_edge=0.09,
            kelly_fraction=0.12,
            fractional_kelly=0.06,
            sharpe=0.35,
            volatility=0.04,
            max_correlation=0.10,
            portfolio_exposure=0.02,
            liquidity=500.0,
            time_remaining_minutes=120.0,
        )
    )

    assert rec.action == ACTION_STRONG_BUY
