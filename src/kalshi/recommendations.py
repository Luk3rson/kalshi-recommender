"""Rule-based betting recommendations built from existing analysis outputs.

The recommendation engine is intentionally deterministic and model-agnostic:
callers pass already-computed market, Kelly, risk, and portfolio values, and
this module only scores those inputs. It does not fetch data or recalculate
probabilities, fees, Kelly sizing, Sharpe, volatility, or correlations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from providers.models import SportsContext


ACTION_STRONG_BUY = "Strong Buy"
ACTION_BUY = "Buy"
ACTION_SMALL_POSITION = "Small Position"
ACTION_WATCH = "Watch"
ACTION_NO_BET = "No Bet"
ACTION_REDUCE_EXPOSURE = "Reduce Exposure"
ACTION_AVOID = "Avoid"


@dataclass(frozen=True)
class Recommendation:
    action: str
    confidence: float
    score: float
    summary: str
    reasons: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class RecommendationInput:
    """Precomputed inputs used by the recommendation engine.

    Fractions are expressed as unit probabilities/fractions, not percentages.
    Optional fields are skipped when unavailable rather than inferred here.
    """

    market_price: float
    implied_probability: float
    estimated_probability: float
    edge: float
    raw_edge: float | None = None
    kelly_fraction: float = 0.0
    fractional_kelly: float = 0.0
    expected_fees: float | None = None
    sharpe: float | None = None
    annualized_sharpe: float | None = None
    volatility: float | None = None
    volatility_adjustment: float | None = None
    time_remaining_minutes: float | None = None
    portfolio_exposure: float | None = None
    max_correlation: float | None = None
    bankroll: float | None = None
    liquidity: float | None = None
    data_age_seconds: float | None = None
    sports_context: SportsContext | None = None


@dataclass(frozen=True)
class RecommendationConfig:
    min_edge: float = 0.01
    strong_edge: float = 0.05
    min_kelly: float = 0.005
    solid_kelly: float = 0.02
    min_sharpe: float = 0.05
    high_sharpe: float = 0.20
    elevated_volatility: float = 0.15
    max_volatility: float = 0.30
    elevated_correlation: float = 0.40
    max_correlation: float = 0.70
    min_liquidity: float = 100.0
    low_liquidity: float = 250.0
    warning_exposure: float = 0.10
    max_exposure: float = 0.15
    stale_data_seconds: float = 300.0
    very_long_time_minutes: float = 7 * 24 * 60
    short_time_minutes: float = 6 * 60
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "edge": 20.0,
            "kelly": 15.0,
            "fees": 12.0,
            "sharpe": 10.0,
            "volatility": 12.0,
            "correlation": 12.0,
            "exposure": 15.0,
            "liquidity": 8.0,
            "time": 6.0,
            "staleness": 10.0,
        }
    )


DEFAULT_RECOMMENDATION_CONFIG = RecommendationConfig()


def recommend(
    inputs: RecommendationInput,
    config: RecommendationConfig = DEFAULT_RECOMMENDATION_CONFIG,
) -> Recommendation:
    """Return a transparent rule-based recommendation for one candidate trade."""

    score = 50.0
    reasons: list[str] = []
    warnings: list[str] = []

    if inputs.edge >= config.strong_edge:
        score += config.weights["edge"]
        reasons.append(
            f"Model probability exceeds fee-adjusted breakeven by {_pct(inputs.edge)}."
        )
    elif inputs.edge >= config.min_edge:
        score += config.weights["edge"] * 0.65
        reasons.append(f"Positive expected value after fees: {_pct(inputs.edge)} edge.")
    elif inputs.edge > 0:
        score += config.weights["edge"] * 0.25
        warnings.append(
            f"Positive edge is thin at {_pct(inputs.edge)}, below the configured minimum."
        )
    else:
        penalty = config.weights["edge"] + config.weights["kelly"]
        score -= penalty
        if inputs.raw_edge is not None and inputs.raw_edge > 0:
            warnings.append(
                "Fees remove the raw edge: model probability beats market price, "
                "but not fee-adjusted breakeven."
            )
        else:
            warnings.append(f"Negative expected value: {_pct(inputs.edge)} edge.")

    if inputs.raw_edge is not None and inputs.raw_edge > 0 and inputs.edge > 0:
        reasons.append("Expected value remains positive after fees.")
    elif inputs.raw_edge is not None and inputs.raw_edge > 0 and inputs.edge <= 0:
        score -= config.weights["fees"]

    if inputs.fractional_kelly >= config.solid_kelly:
        score += config.weights["kelly"]
        reasons.append(
            f"Fractional Kelly recommends {_pct(inputs.fractional_kelly)} of bankroll."
        )
    elif inputs.fractional_kelly >= config.min_kelly:
        score += config.weights["kelly"] * 0.55
        reasons.append(
            f"Kelly sizing supports a small stake ({_pct(inputs.fractional_kelly)} of bankroll)."
        )
    elif inputs.kelly_fraction > 0:
        score -= config.weights["kelly"] * 0.35
        warnings.append(
            f"Fractional Kelly is near zero at {_pct(inputs.fractional_kelly)}."
        )
    else:
        score -= config.weights["kelly"]
        warnings.append("Kelly sizing recommends no position.")

    score += _sharpe_delta(inputs, config, reasons, warnings)
    score += _volatility_delta(inputs, config, reasons, warnings)
    score += _correlation_delta(inputs, config, reasons, warnings)
    score += _exposure_delta(inputs, config, reasons, warnings)
    score += _liquidity_delta(inputs, config, reasons, warnings)
    score += _time_delta(inputs, config, reasons, warnings)
    score += _staleness_delta(inputs, config, warnings)
    score += _sports_delta(inputs, reasons, warnings)

    score = _clamp(score, 0.0, 100.0)
    action = _action_for_score(score)

    if inputs.portfolio_exposure is not None and inputs.portfolio_exposure >= config.max_exposure:
        action = ACTION_REDUCE_EXPOSURE
        score = min(score, 35.0)
    elif inputs.edge <= 0 or inputs.kelly_fraction <= 0:
        action = ACTION_AVOID if inputs.edge < -config.strong_edge else ACTION_NO_BET
        score = min(score, 39.0)
    elif inputs.max_correlation is not None and inputs.max_correlation >= config.max_correlation:
        action = ACTION_SMALL_POSITION if score >= 40 else ACTION_NO_BET
        score = min(score, 64.0)
    elif (
        inputs.volatility is not None
        and inputs.volatility >= config.max_volatility
        and score >= 60
    ):
        action = ACTION_SMALL_POSITION
        score = min(score, 74.0)
    elif inputs.liquidity is not None and inputs.liquidity < config.min_liquidity:
        action = ACTION_WATCH if score >= 40 else ACTION_NO_BET
        score = min(score, 59.0)

    confidence = _confidence(score, inputs)
    summary = _summary(action, score, inputs)

    return Recommendation(
        action=action,
        confidence=confidence,
        score=round(score, 1),
        summary=summary,
        reasons=reasons,
        warnings=warnings,
    )


def _sharpe_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    sharpe = inputs.sharpe
    if sharpe is None or math.isnan(sharpe):
        return 0.0
    if sharpe >= config.high_sharpe:
        reasons.append(f"Per-bet Sharpe is high ({_fmt_ratio(sharpe)}).")
        return config.weights["sharpe"]
    if sharpe >= config.min_sharpe:
        reasons.append(f"Per-bet Sharpe is positive ({_fmt_ratio(sharpe)}).")
        return config.weights["sharpe"] * 0.45
    if sharpe < 0:
        warnings.append(f"Per-bet Sharpe is negative ({_fmt_ratio(sharpe)}).")
        return -config.weights["sharpe"]
    warnings.append(f"Per-bet Sharpe is weak ({_fmt_ratio(sharpe)}).")
    return -config.weights["sharpe"] * 0.35


def _volatility_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    if inputs.volatility is None:
        return 0.0
    if inputs.volatility >= config.max_volatility:
        warnings.append(f"Market volatility is excessive at {_pct(inputs.volatility)} per day.")
        return -config.weights["volatility"]
    if inputs.volatility >= config.elevated_volatility:
        warnings.append(f"Market volatility is elevated at {_pct(inputs.volatility)} per day.")
        return -config.weights["volatility"] * 0.55
    reasons.append(f"Realized volatility is acceptable at {_pct(inputs.volatility)} per day.")
    return config.weights["volatility"] * 0.35


def _correlation_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    if inputs.max_correlation is None:
        return 0.0
    corr = abs(inputs.max_correlation)
    if corr >= config.max_correlation:
        warnings.append(f"Portfolio correlation is high ({corr:.2f}).")
        return -config.weights["correlation"]
    if corr >= config.elevated_correlation:
        warnings.append(f"Portfolio correlation is elevated ({corr:.2f}).")
        return -config.weights["correlation"] * 0.55
    reasons.append(f"Portfolio correlation is low ({corr:.2f}).")
    return config.weights["correlation"] * 0.35


def _exposure_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    if inputs.portfolio_exposure is None:
        return 0.0
    if inputs.portfolio_exposure >= config.max_exposure:
        warnings.append(
            f"Existing related exposure is {_pct(inputs.portfolio_exposure)} of bankroll."
        )
        return -config.weights["exposure"]
    if inputs.portfolio_exposure >= config.warning_exposure:
        warnings.append(
            f"Existing related exposure is already {_pct(inputs.portfolio_exposure)} of bankroll."
        )
        return -config.weights["exposure"] * 0.6
    reasons.append(
        f"Existing related exposure is controlled at {_pct(inputs.portfolio_exposure)} of bankroll."
    )
    return config.weights["exposure"] * 0.25


def _liquidity_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    if inputs.liquidity is None:
        return 0.0
    if inputs.liquidity < config.min_liquidity:
        warnings.append(f"Liquidity is poor ({inputs.liquidity:,.0f} contracts available).")
        return -config.weights["liquidity"]
    if inputs.liquidity < config.low_liquidity:
        warnings.append(f"Liquidity is limited ({inputs.liquidity:,.0f} contracts available).")
        return -config.weights["liquidity"] * 0.45
    reasons.append(f"Liquidity is sufficient ({inputs.liquidity:,.0f} contracts available).")
    return config.weights["liquidity"] * 0.35


def _time_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    reasons: list[str],
    warnings: list[str],
) -> float:
    minutes = inputs.time_remaining_minutes
    if minutes is None or minutes <= 0:
        return 0.0
    if minutes <= config.short_time_minutes and inputs.edge >= config.strong_edge:
        reasons.append(
            f"Short time to settlement ({_fmt_minutes(minutes)}) with a strong edge."
        )
        return config.weights["time"]
    if minutes >= config.very_long_time_minutes:
        warnings.append(f"Very long time remains until settlement ({_fmt_minutes(minutes)}).")
        return -config.weights["time"]
    if minutes <= config.short_time_minutes:
        warnings.append(f"{_fmt_minutes(minutes)} remains until settlement.")
    return 0.0


def _staleness_delta(
    inputs: RecommendationInput,
    config: RecommendationConfig,
    warnings: list[str],
) -> float:
    if inputs.data_age_seconds is None:
        return 0.0
    if inputs.data_age_seconds > config.stale_data_seconds:
        warnings.append(f"Market data may be stale ({inputs.data_age_seconds:.0f}s old).")
        return -config.weights["staleness"]
    return 0.0


def _sports_delta(
    inputs: RecommendationInput,
    reasons: list[str],
    warnings: list[str],
) -> float:
    ctx = inputs.sports_context
    if ctx is None:
        return 0.0

    delta = 0.0
    red_diff = _diff(ctx.red_cards_against, ctx.red_cards_for)
    if red_diff is not None:
        if red_diff > 0:
            reasons.append(
                f"Sports data: opponent has {red_diff} more red card(s)."
            )
            delta += 4.0
        elif red_diff < 0:
            warnings.append(
                f"Sports data: backed side has {abs(red_diff)} more red card(s)."
            )
            delta -= 8.0

    possession_diff = _diff(ctx.possession_for, ctx.possession_against)
    if possession_diff is not None:
        if possession_diff >= 12:
            reasons.append(
                f"Sports data: backed side is controlling possession by {possession_diff:.0f} pts."
            )
            delta += 3.0
        elif possession_diff <= -12:
            warnings.append(
                f"Sports data: backed side trails possession by {abs(possession_diff):.0f} pts."
            )
            delta -= 3.0

    shot_diff = _diff(ctx.shots_for, ctx.shots_against)
    sot_diff = _diff(ctx.shots_on_target_for, ctx.shots_on_target_against)
    if shot_diff is not None and shot_diff >= 5:
        reasons.append(f"Sports data: backed side leads total shots by {shot_diff}.")
        delta += 3.0
    elif shot_diff is not None and shot_diff <= -5:
        warnings.append(
            f"Sports data: backed side trails total shots by {abs(shot_diff)}."
        )
        delta -= 3.0
    if sot_diff is not None and sot_diff >= 3:
        reasons.append(
            f"Sports data: backed side leads shots on target by {sot_diff}."
        )
        delta += 3.0
    elif sot_diff is not None and sot_diff <= -3:
        warnings.append(
            f"Sports data: backed side trails shots on target by {abs(sot_diff)}."
        )
        delta -= 3.0

    xg_diff = _diff(ctx.expected_goals_for, ctx.expected_goals_against)
    if xg_diff is not None:
        if xg_diff >= 0.7:
            reasons.append(f"Sports data: backed side leads xG by {xg_diff:.1f}.")
            delta += 3.0
        elif xg_diff <= -0.7:
            warnings.append(
                f"Sports data: backed side trails xG by {abs(xg_diff):.1f}."
            )
            delta -= 3.0

    corner_diff = _diff(ctx.corners_for, ctx.corners_against)
    if corner_diff is not None and corner_diff >= 4:
        reasons.append(
            f"Sports data: late pressure is positive with {corner_diff} more corners."
        )
        delta += 2.0

    injury_diff = _diff(ctx.injuries_for, ctx.injuries_against)
    if injury_diff is not None and injury_diff > 0:
        warnings.append(
            f"Sports data: backed side has {injury_diff} more listed injury concern(s)."
        )
        delta -= 3.0

    sub_diff = _diff(ctx.substitutions_for, ctx.substitutions_against)
    if sub_diff is not None and sub_diff >= 2:
        reasons.append(
            f"Sports data: backed side has made {sub_diff} more substitution(s)."
        )
        delta += 1.0

    if ctx.elapsed_minutes is not None and ctx.elapsed_minutes >= 75:
        pressure = (sot_diff or 0) + max(0, corner_diff or 0)
        if pressure >= 4:
            reasons.append("Sports data: late-game pressure favors the backed side.")
            delta += 3.0

    if ctx.formation_for:
        reasons.append(f"Sports data: backed formation is {ctx.formation_for}.")

    return delta


def _diff(a: float | int | None, b: float | int | None):
    if a is None or b is None:
        return None
    return a - b


def _action_for_score(score: float) -> str:
    if score >= 90:
        return ACTION_STRONG_BUY
    if score >= 75:
        return ACTION_BUY
    if score >= 60:
        return ACTION_SMALL_POSITION
    if score >= 40:
        return ACTION_WATCH
    if score >= 20:
        return ACTION_NO_BET
    return ACTION_AVOID


def _summary(action: str, score: float, inputs: RecommendationInput) -> str:
    if action == ACTION_REDUCE_EXPOSURE:
        return "Do not add to this risk bucket; existing exposure is already high."
    if action in {ACTION_STRONG_BUY, ACTION_BUY}:
        return "Rules support taking the trade at the modeled size."
    if action == ACTION_SMALL_POSITION:
        return "The trade has merit, but risk controls call for a smaller position."
    if action == ACTION_WATCH:
        return "The setup is mixed; wait for a better price, fresher data, or lower risk."
    if action == ACTION_NO_BET:
        if inputs.edge <= 0:
            return "Do not bet at this price because fee-adjusted expected value is not positive."
        return "Do not bet because sizing or risk checks do not support a position."
    return "Avoid this trade under the current inputs."


def _confidence(score: float, inputs: RecommendationInput) -> float:
    known = 0
    optional = (
        inputs.sharpe,
        inputs.volatility,
        inputs.time_remaining_minutes,
        inputs.portfolio_exposure,
        inputs.max_correlation,
        inputs.liquidity,
        inputs.sports_context,
    )
    known = sum(value is not None for value in optional)
    completeness = 0.70 + 0.30 * (known / len(optional))
    conviction = 50.0 + abs(score - 50.0)
    return round(_clamp(conviction * completeness, 0.0, 100.0), 1)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_ratio(value: float) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.2f}"


def _fmt_minutes(minutes: float) -> str:
    if minutes >= 24 * 60:
        return f"{minutes / (24 * 60):.1f} days"
    if minutes >= 60:
        return f"{minutes / 60:.1f} hours"
    return f"{minutes:.0f} minutes"


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))
