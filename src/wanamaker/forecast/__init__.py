"""Forecasting and scenario comparison (FR-5.1 mode 2, FR-5.2).

Two responsibilities:

- ``posterior_predictive`` — forecast the target metric given a future
  spend plan, returning point estimate and credible interval.
- ``scenarios`` — rank user-supplied budget plans (2–3 typical) with
  uncertainty, plus explicit warnings when plans extrapolate beyond the
  historical observed spend range.

- ``allocation`` — suggest a plan for a budget, or the lowest-budget plans
  for a target, within explicit per-channel limits. Every suggestion is
  reported with its uncertainty and is the fitted model's answer, not a
  promise about the market.
"""

from wanamaker.forecast.allocation import (
    ChannelLimit,
    ChannelResponseEngine,
    EvaluatedPlan,
    PlanSuggestion,
    UnreachedTarget,
    suggest_plan,
)
from wanamaker.forecast.constraints import (
    ScenarioGenerationConstraints,
    format_constraints_markdown,
    resolve_scenario_generation_constraints,
    validate_candidate_spend,
)
from wanamaker.forecast.generator import (
    CandidatePlan,
    CandidateRejection,
    CandidateScenarioSet,
    suggest_scenarios,
)
from wanamaker.forecast.inspection import ControlAssumption, PlanInspection, inspect_plan
from wanamaker.forecast.posterior_predictive import (
    ExtrapolationFlag,
    ForecastResult,
    PosteriorPredictiveEngine,
    forecast,
)
from wanamaker.forecast.scenarios import (
    ScenarioComparisonResult,
    compare_scenarios,
    probability_of_reaching,
    total_interval,
)

__all__ = [
    "CandidatePlan",
    "CandidateRejection",
    "CandidateScenarioSet",
    "ChannelLimit",
    "ChannelResponseEngine",
    "ControlAssumption",
    "EvaluatedPlan",
    "ExtrapolationFlag",
    "ForecastResult",
    "PlanInspection",
    "PlanSuggestion",
    "PosteriorPredictiveEngine",
    "ScenarioComparisonResult",
    "ScenarioGenerationConstraints",
    "UnreachedTarget",
    "compare_scenarios",
    "format_constraints_markdown",
    "forecast",
    "inspect_plan",
    "probability_of_reaching",
    "resolve_scenario_generation_constraints",
    "suggest_plan",
    "suggest_scenarios",
    "total_interval",
    "validate_candidate_spend",
]
