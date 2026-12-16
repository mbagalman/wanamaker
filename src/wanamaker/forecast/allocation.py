"""Suggested plans for a budget or for a target (#112, #124).

Given a fitted model and a baseline plan, ``suggest_plan`` searches for:

- **a budget**: the split of that budget across channels with the highest
  expected outcome, and
- **a target**: the lowest budget whose best split reaches the target with a
  stated probability.

What "best" means here. It is the plan the fitted model scores highest among
the plans the limits allow. The model is an estimate, so the result is a
suggestion to weigh, and every plan is reported with its credible interval and
its probability of beating the baseline. It is not a promise about the market.

How the search works:

1. Every plan considered keeps each channel's timing from the baseline and
   scales its level. A plan is then one number per channel: its spend as a
   multiple of the baseline.
2. The engine reports each channel's contribution over the plan's periods at a
   grid of multiples (``RESPONSE_GRID``), per posterior draw. Channels add up
   in the model, so the outcome of any plan is the baseline's outcome plus
   each channel's change in contribution. Between grid points the response is
   interpolated linearly.
3. The budget is cut into equal units and a dynamic programme (the
   multiple-choice knapsack recursion; Kellerer, Pferschy & Pisinger,
   *Knapsack Problems*, 2004, ch. 11) finds the split of those units with the
   highest posterior-mean outcome. Hill curves with slope above 1 are
   S-shaped, so a greedy "next unit to the best marginal return" rule can
   stall; the recursion checks every split on the grid.
4. Each suggested plan is then forecast by the engine in the ordinary way, and
   those forecasts, not the interpolated ones, are what is reported. A
   suggested plan saved to CSV and passed to ``wanamaker forecast`` gives the
   same numbers.
5. For a target, interpolation only says where to start looking. A plan is
   accepted when its own forecast reaches the target with the requested
   probability, and the search moves up or down in spend until it has the
   lowest such plan next to one that falls short (see ``_lowest_reaching``).

The limits are the per-channel ones in ``ScenarioGenerationConstraints``:
``max_channel_change``, locked and excluded channels, ``min_spend`` and
``max_spend``, and ``require_historical_support``. Spend-invariant channels and
channels with no baseline spend are held at the baseline. ``budget_mode``,
``top_n`` and ``max_total_moved_budget`` belong to ``suggest_scenarios`` and
are not used: here the budget is what the caller asks for.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from wanamaker.engine.summary import PosteriorSummary, PredictiveSummary
from wanamaker.forecast.constraints import ScenarioGenerationConstraints
from wanamaker.forecast.posterior_predictive import (
    ExtrapolationFlag,
    ForecastResult,
    _control_columns_from_summary,
    forecast,
    load_plan,
)
from wanamaker.forecast.scenarios import _hdi, _per_draw_totals, probability_of_reaching

RESPONSE_GRID: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(21))
"""Multiples of baseline spend at which channel response is measured (0 to 2)."""

BUDGET_UNITS: int = 400
"""Number of equal units the adjustable budget range is cut into."""

TARGET_PROBABILITIES: tuple[float, ...] = (0.5, 0.8, 0.9)
"""Probabilities of reaching a target for which a lowest budget is reported."""


class ChannelResponseEngine(Protocol):
    """Engine surface ``suggest_plan`` needs."""

    def posterior_predictive(
        self,
        posterior_summary: PosteriorSummary,
        new_data: pd.DataFrame,
        seed: int,
    ) -> PredictiveSummary:
        """As ``PosteriorPredictiveEngine.posterior_predictive``."""
        ...

    def channel_response(
        self,
        posterior_summary: PosteriorSummary,
        new_data: pd.DataFrame,
        multipliers: Sequence[float],
        seed: int,
    ) -> dict[str, NDArray[np.float64]]:
        """Each channel's contribution over the plan at scaled spend.

        Returns channel name to an array of shape ``(n_multipliers, n_draws)``.
        """
        ...


@dataclass(frozen=True)
class ChannelLimit:
    """The range a channel's total spend may take in a suggested plan."""

    channel: str
    baseline_spend: float
    low: float
    high: float
    held_reason: str | None = None
    """Why the channel is held at the baseline, or ``None`` if it can move:
    ``"locked"``, ``"excluded"``, ``"spend_invariant"`` or ``"zero_baseline"``."""


@dataclass(frozen=True)
class EvaluatedPlan:
    """A plan and the engine's forecast for it."""

    label: str
    plan: pd.DataFrame
    total_spend: float
    spend_by_channel: dict[str, float]
    expected_outcome_mean: float
    expected_outcome_hdi_low: float
    expected_outcome_hdi_high: float
    delta_vs_baseline_mean: float = 0.0
    delta_vs_baseline_hdi_low: float = 0.0
    delta_vs_baseline_hdi_high: float = 0.0
    probability_beats_baseline: float | None = None
    """Share of posterior draws in which this plan's outcome is above the
    baseline's. ``None`` for the baseline itself."""
    probability_reaches_target: float | None = None
    """Share of posterior predictive draws in which the plan's total outcome
    is at or above the target. ``None`` when no target was given."""
    requested_probability: float | None = None
    """In target mode, the probability this plan was searched for."""
    extrapolation_flags: list[ExtrapolationFlag] = field(default_factory=list)


@dataclass(frozen=True)
class UnreachedTarget:
    """A probability of reaching the target that no allowed plan achieves."""

    requested_probability: float
    best_probability: float
    """The highest probability among the plans forecast in the search."""
    at_total_spend: float


@dataclass(frozen=True)
class PlanSuggestion:
    """Result of ``suggest_plan``."""

    baseline: EvaluatedPlan
    plans: list[EvaluatedPlan]
    limits: list[ChannelLimit]
    budget: float | None = None
    target: float | None = None
    unreached: list[UnreachedTarget] = field(default_factory=list)
    spend_range: tuple[float, float] = (0.0, 0.0)
    """Lowest and highest total spend the limits allow."""


def best_splits(
    values: Sequence[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], list[NDArray[np.int64]]]:
    """Best total value for every number of budget units, and how to split them.

    Channel ``c`` may take ``0 .. len(values[c]) - 1`` units and is worth
    ``values[c][j]`` at ``j`` units. For each total ``k`` this finds the split
    with the highest summed value (multiple-choice knapsack recursion):

    ``best_c[k] = max over j of best_{c-1}[k - j] + values[c][j]``

    Args:
        values: One 1-D array per channel.

    Returns:
        ``(best, choices)``. ``best[k]`` is the highest value with exactly
        ``k`` units in total, for ``k`` from 0 to the sum of the channels'
        maximum units. ``choices[c][k]`` is the units channel ``c`` takes in
        the best split of ``k`` units among channels ``0 .. c``. Ties go to
        the smaller number of units for the later channel.

    Examples:
        Two channels, up to two units each. The first is worth 0, 5, 6; the
        second 0, 1, 8. With two units, both to the second channel (8) beats
        one each (6) and both to the first (6):

        >>> import numpy as np
        >>> best, choices = best_splits([np.array([0.0, 5.0, 6.0]), np.array([0.0, 1.0, 8.0])])
        >>> best.tolist()
        [0.0, 5.0, 8.0, 13.0, 14.0]
        >>> split_for(choices, 2)
        [0, 2]
    """
    best = np.array([0.0])
    choices: list[NDArray[np.int64]] = []
    for channel_values in values:
        worth = np.asarray(channel_values, dtype=np.float64)
        size = best.size + worth.size - 1
        new_best = np.full(size, -np.inf)
        choice = np.zeros(size, dtype=np.int64)
        for units, value in enumerate(worth):
            candidate = best + value
            segment = slice(units, units + best.size)
            better = candidate > new_best[segment]
            new_best[segment] = np.where(better, candidate, new_best[segment])
            choice[segment] = np.where(better, units, choice[segment])
        best = new_best
        choices.append(choice)
    return best, choices


def split_for(choices: Sequence[NDArray[np.int64]], total_units: int) -> list[int]:
    """Units per channel in the best split of ``total_units`` (see ``best_splits``)."""
    remaining = total_units
    split = [0] * len(choices)
    for index in range(len(choices) - 1, -1, -1):
        units = int(choices[index][remaining])
        split[index] = units
        remaining -= units
    return split


def channel_limits(
    posterior_summary: PosteriorSummary,
    baseline_plan: pd.DataFrame,
    constraints: ScenarioGenerationConstraints,
) -> list[ChannelLimit]:
    """The spend range each channel may take, from the constraints.

    Args:
        posterior_summary: Summary of the fit; supplies the observed spend
            range per period and the spend-invariant flags.
        baseline_plan: Wide plan frame with one column per channel.
        constraints: Resolved scenario-generation constraints.

    Returns:
        One ``ChannelLimit`` per channel, in the summary's order. A channel
        that can't move has ``low == high == baseline_spend`` and a
        ``held_reason``.

    Raises:
        ValueError: If the limits leave a channel no allowed spend, including a
            channel held at a baseline outside its own ``min_spend`` or
            ``max_spend``.
    """
    locked = set(constraints.locked_channels)
    excluded = set(constraints.excluded_channels)
    min_spend = dict(constraints.min_spend)
    max_spend = dict(constraints.max_spend)
    limits = []
    for contribution in posterior_summary.channel_contributions:
        channel = contribution.channel
        per_period = baseline_plan[channel].to_numpy(dtype=np.float64)
        baseline = float(per_period.sum())
        reason = None
        if channel in locked:
            reason = "locked"
        elif channel in excluded:
            reason = "excluded"
        elif contribution.spend_invariant:
            reason = "spend_invariant"
        elif baseline <= 0:
            reason = "zero_baseline"
        if reason is not None:
            _require_held_within_bounds(
                channel, baseline, reason, min_spend.get(channel), max_spend.get(channel)
            )
            limits.append(ChannelLimit(channel, baseline, baseline, baseline, reason))
            continue

        low = baseline * (1.0 - constraints.max_channel_change)
        high = baseline * (1.0 + constraints.max_channel_change)
        if high > baseline * RESPONSE_GRID[-1] * (1.0 + 1e-12):
            # The config caps max_channel_change at 1, so this can't happen
            # through the CLI; refuse rather than silently cutting the limit
            # to the end of the response grid (#158).
            raise ValueError(
                f"max_channel_change {constraints.max_channel_change:g} would let channel "
                f"{channel!r} reach {1.0 + constraints.max_channel_change:g}x its baseline "
                f"spend, but suggested plans are evaluated only up to "
                f"{RESPONSE_GRID[-1]:g}x. Use a max_channel_change of at most "
                f"{RESPONSE_GRID[-1] - 1.0:g}."
            )
        if constraints.require_historical_support:
            # Scaling must keep every period inside the spend the model saw. A
            # baseline already outside that range isn't moved further out.
            peak = float(per_period.max())
            trough = float(per_period.min())
            if peak > 0:
                high = min(high, baseline * max(contribution.observed_spend_max / peak, 1.0))
            if trough > 0:
                low = max(low, baseline * min(contribution.observed_spend_min / trough, 1.0))
        if channel in min_spend:
            low = max(low, min_spend[channel])
        if channel in max_spend:
            high = min(high, max_spend[channel])
        if low > high:
            raise ValueError(
                f"the limits leave no allowed spend for channel {channel!r}: the lowest allowed "
                f"is {low:,.2f} and the highest is {high:,.2f}. Check "
                "scenario_generation.min_spend and max_spend against max_channel_change."
            )
        limits.append(ChannelLimit(channel, baseline, low, high))
    return limits


_HELD_BECAUSE = {
    "locked": "it is listed in scenario_generation.locked_channels",
    "excluded": "it is listed in scenario_generation.excluded_channels",
    "spend_invariant": "its spend didn't vary in the fitted data",
    "zero_baseline": "it has no baseline spend to scale",
}


def _require_held_within_bounds(
    channel: str, baseline: float, reason: str, minimum: float | None, maximum: float | None
) -> None:
    """Raise if a channel that can't move sits outside its own spend bounds."""
    tolerance = 1e-9 * max(abs(baseline), 1.0)
    if minimum is not None and baseline < minimum - tolerance:
        problem = f"below scenario_generation.min_spend ({minimum:,.2f})"
    elif maximum is not None and baseline > maximum + tolerance:
        problem = f"above scenario_generation.max_spend ({maximum:,.2f})"
    else:
        return
    raise ValueError(
        f"channel {channel!r} is held at its baseline spend of {baseline:,.2f} because "
        f"{_HELD_BECAUSE[reason]}, but that is {problem}. Change the bound, or change the "
        "channel's spend in the baseline plan."
    )


def suggest_plan(
    posterior_summary: PosteriorSummary,
    baseline: str | Path | pd.DataFrame,
    constraints: ScenarioGenerationConstraints,
    seed: int,
    engine: ChannelResponseEngine,
    *,
    budget: float | None = None,
    target: float | None = None,
    baseline_label: str = "baseline",
) -> PlanSuggestion:
    """Suggest a plan for a budget, or the lowest-budget plans for a target.

    With ``target`` and no ``budget``, returns one plan per entry of
    ``TARGET_PROBABILITIES``: the lowest total spend found whose best split
    reaches the target with at least that probability in the engine's own
    forecast. Otherwise returns one plan: the
    best split of ``budget`` (the baseline's total when ``budget`` is ``None``),
    with its probability of reaching ``target`` if one is given.

    Args:
        posterior_summary: Engine-neutral summary from a completed fit.
        baseline: Baseline plan as a CSV path or a DataFrame in any shape
            ``load_plan`` accepts. Suggested plans keep its periods and each
            channel's timing.
        constraints: Resolved scenario-generation constraints (see the module
            docstring for which fields apply).
        seed: Posterior-predictive seed, shared by every forecast so plans are
            compared draw by draw.
        engine: Implementation of ``ChannelResponseEngine``.
        budget: Total spend over the plan's periods.
        target: Total outcome over the plan's periods to reach.
        baseline_label: Display name for the baseline plan.

    Returns:
        A ``PlanSuggestion``. ``plans`` is empty in target mode when no allowed
        plan reaches the target at any of the probabilities; ``unreached``
        then says how close the limits allow.

    Raises:
        ValueError: If ``budget`` is outside the total spend the limits allow,
            or the engine's response draws don't match the forecast's.
    """
    channels = [c.channel for c in posterior_summary.channel_contributions]
    control_columns = _control_columns_from_summary(posterior_summary)
    plan = load_plan(baseline, channels, control_columns=control_columns)
    limits = channel_limits(posterior_summary, plan.data, constraints)
    lowest = sum(limit.low for limit in limits)
    highest = sum(limit.high for limit in limits)

    baseline_forecast = forecast(posterior_summary, plan.data, seed, engine)
    baseline_totals = _require_totals(baseline_forecast, baseline_label)
    response = engine.channel_response(posterior_summary, plan.data, RESPONSE_GRID, seed)
    search = _Search(limits, response, baseline_totals)

    def evaluate(label: str, spends: dict[str, float], requested: float | None) -> EvaluatedPlan:
        frame = _scaled_plan(plan.data, limits, spends)
        result = forecast(posterior_summary, frame, seed, engine)
        totals = _require_totals(result, label)
        return _evaluated(label, frame, spends, result, totals, baseline_totals, target, requested)

    baseline_spends = {limit.channel: limit.baseline_spend for limit in limits}
    evaluated_baseline = _evaluated(
        baseline_label,
        plan.data,
        baseline_spends,
        baseline_forecast,
        baseline_totals,
        None,
        target,
        None,
    )

    plans: list[EvaluatedPlan] = []
    unreached: list[UnreachedTarget] = []
    if target is not None and budget is None:
        candidates = search.candidates()
        estimated = search.estimated_probabilities(candidates, target)
        checked: dict[int, EvaluatedPlan] = {}

        def probability_at(index: int) -> float:
            if index not in checked:
                checked[index] = evaluate("candidate", candidates[index], None)
            probability = checked[index].probability_reaches_target
            assert probability is not None  # a target was given
            return probability

        seen: set[int] = set()
        for requested in TARGET_PROBABILITIES:
            found = _lowest_reaching(probability_at, estimated, requested)
            if found is None:
                at = max(sorted(checked), key=probability_at)
                unreached.append(
                    UnreachedTarget(requested, probability_at(at), checked[at].total_spend)
                )
                continue
            if found in seen:
                continue
            seen.add(found)
            label = f"target_{round(requested * 100)}pct"
            plans.append(replace(checked[found], label=label, requested_probability=requested))
    else:
        wanted = sum(baseline_spends.values()) if budget is None else float(budget)
        tolerance = 1e-9 * max(abs(highest), 1.0)
        if wanted < lowest - tolerance or wanted > highest + tolerance:
            raise ValueError(
                f"a budget of {wanted:,.2f} can't be met within the limits: allowed plans spend "
                f"between {lowest:,.2f} and {highest:,.2f} in total. Raise "
                "scenario_generation.max_channel_change (or --max-channel-change), relax the "
                "per-channel bounds, or change the budget."
            )
        plans.append(evaluate("suggested_plan", search.spends_for_budget(wanted), None))

    return PlanSuggestion(
        baseline=evaluated_baseline,
        plans=plans,
        limits=limits,
        budget=budget,
        target=target,
        unreached=unreached,
        spend_range=(lowest, highest),
    )


def _lowest_reaching(
    probability_at: Callable[[int], float],
    estimated: NDArray[np.float64],
    requested: float,
) -> int | None:
    """Index of the lowest-spend candidate that reaches ``requested``.

    ``estimated`` (interpolated) picks the starting point and
    ``probability_at`` (an engine forecast, so worth using sparingly) decides.
    From the start the search steps away in doubling strides until it has one
    candidate that falls short and one, at higher spend, that reaches; then it
    halves the gap until they are neighbours. The returned candidate always
    reaches. It is the lowest overall when the probability rises with spend;
    if it dips somewhere, a lower candidate could have been passed over.

    When the estimate says nothing reaches, only the candidate with the
    highest estimate and the highest-spend candidate are tried.

    Returns:
        The index, or ``None`` if no candidate tried reaches.
    """
    last = estimated.size - 1
    reaching = np.flatnonzero(estimated >= requested)
    start = int(reaching[0]) if reaching.size else int(np.argmax(estimated))

    short = -1  # highest index known to fall short; -1 is below every candidate
    if probability_at(start) >= requested:
        reaches = start
        stride = 1
        while reaches > 0:
            lower = max(reaches - stride, 0)
            if probability_at(lower) < requested:
                short = lower
                break
            reaches = lower
            stride *= 2
    else:
        short = start
        stride = 1 if reaching.size else last + 1
        while True:
            if short == last:
                return None
            higher = min(short + stride, last)
            if probability_at(higher) >= requested:
                reaches = higher
                break
            short = higher
            stride *= 2

    while reaches - short > 1:
        middle = (reaches + short) // 2
        if probability_at(middle) >= requested:
            reaches = middle
        else:
            short = middle
    return reaches


class _Search:
    """The knapsack over budget units, for one set of limits and responses."""

    def __init__(
        self,
        limits: list[ChannelLimit],
        response: dict[str, NDArray[np.float64]],
        baseline_totals: NDArray[np.float64],
    ) -> None:
        self._limits = limits
        self._free = [limit for limit in limits if limit.high > limit.low]
        self._baseline_totals = baseline_totals
        self._grid = np.asarray(RESPONSE_GRID, dtype=np.float64)
        self._response = {}
        for limit in self._free:
            draws = np.asarray(response[limit.channel], dtype=np.float64)
            if draws.shape != (self._grid.size, baseline_totals.size):
                raise ValueError(
                    f"channel response for {limit.channel!r} has shape {draws.shape}; expected "
                    f"({self._grid.size}, {baseline_totals.size}) to pair with the forecast's "
                    "draws."
                )
            self._response[limit.channel] = draws
        self._floor = sum(limit.low for limit in limits)
        self._span = sum(limit.high - limit.low for limit in self._free)

    def _mean_response(
        self, limit: ChannelLimit, spend: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        mean_curve = self._response[limit.channel].mean(axis=1)
        interpolated = np.interp(spend / limit.baseline_spend, self._grid, mean_curve)
        return np.asarray(interpolated, dtype=np.float64)

    def _solve(self, unit: float) -> tuple[NDArray[np.float64], list[NDArray[np.int64]]]:
        values = []
        for limit in self._free:
            max_units = int(np.floor((limit.high - limit.low) / unit + 1e-9))
            spend = limit.low + unit * np.arange(max_units + 1, dtype=np.float64)
            values.append(self._mean_response(limit, spend))
        return best_splits(values)

    def _spends_from_split(self, split: list[int], unit: float) -> dict[str, float]:
        spends = {limit.channel: limit.low for limit in self._limits}
        for limit, units in zip(self._free, split, strict=True):
            spends[limit.channel] = min(limit.low + units * unit, limit.high)
        return spends

    def _at_lowest(self) -> dict[str, float]:
        return {limit.channel: limit.low for limit in self._limits}

    def candidates(self) -> list[dict[str, float]]:
        """The best split at each total spend searched, lowest spend first.

        Totals rise one budget unit at a time. Each channel's range is cut to
        whole units, so the last of those can stop short of the highest
        allowed spend; every channel at its limit is added as a final one.
        """
        if self._span <= 0:
            return [self._at_lowest()]
        unit = self._span / BUDGET_UNITS
        best, choices = self._solve(unit)
        plans = [
            self._spends_from_split(split_for(choices, units), unit) for units in range(best.size)
        ]
        highest = {limit.channel: limit.high for limit in self._limits}
        if sum(highest.values()) - sum(plans[-1].values()) > 1e-9 * self._span:
            plans.append(highest)
        return plans

    def spends_for_budget(self, budget: float) -> dict[str, float]:
        """Best split of exactly ``budget``."""
        extra = min(budget - self._floor, self._span)
        if extra <= 0:
            return self._at_lowest()
        # Pick a unit that divides the money above the floor exactly.
        n_units = max(1, round(BUDGET_UNITS * extra / self._span))
        unit = extra / n_units
        best, choices = self._solve(unit)
        # Near the top of the range, whole units may not hold the full budget:
        # each channel's range is cut to whole units. Place what is left in the
        # room below the channels' limits, best average return first.
        n_units = min(n_units, best.size - 1)
        spends = self._spends_from_split(split_for(choices, n_units), unit)
        return self._place_remainder(spends, budget - sum(spends.values()))

    def _place_remainder(self, spends: dict[str, float], remainder: float) -> dict[str, float]:
        placed = dict(spends)
        while remainder > 1e-9 * self._span:
            best_channel, best_amount, best_return = None, 0.0, -np.inf
            for limit in self._free:
                now = placed[limit.channel]
                amount = min(remainder, limit.high - now)
                if amount <= 1e-12 * self._span:
                    continue
                before, after = self._mean_response(limit, np.array([now, now + amount]))
                if (after - before) / amount > best_return:
                    best_channel, best_amount = limit.channel, amount
                    best_return = (after - before) / amount
            if best_channel is None:
                break
            placed[best_channel] += best_amount
            remainder -= best_amount
        return placed

    def estimated_probabilities(
        self, candidates: Sequence[dict[str, float]], target: float
    ) -> NDArray[np.float64]:
        """Interpolated probability that each candidate reaches ``target``.

        Baseline draws plus each channel's change in contribution, per draw.
        Guides the search only; the engine's forecast decides.
        """
        at_baseline = {
            limit.channel: self._draws_at(limit, limit.baseline_spend) for limit in self._free
        }
        probabilities = np.zeros(len(candidates))
        for index, spends in enumerate(candidates):
            totals = self._baseline_totals.copy()
            for limit in self._free:
                totals += self._draws_at(limit, spends[limit.channel]) - at_baseline[limit.channel]
            probabilities[index] = probability_of_reaching(totals, target)
        return probabilities

    def _draws_at(self, limit: ChannelLimit, spend: float) -> NDArray[np.float64]:
        """A channel's contribution per draw at ``spend``, interpolated on the grid."""
        position = spend / limit.baseline_spend
        upper = int(np.searchsorted(self._grid, position, side="right"))
        upper = min(max(upper, 1), self._grid.size - 1)
        lower = upper - 1
        weight = (position - self._grid[lower]) / (self._grid[upper] - self._grid[lower])
        weight = min(max(weight, 0.0), 1.0)
        draws = self._response[limit.channel]
        blended = (1.0 - weight) * draws[lower] + weight * draws[upper]
        return np.asarray(blended, dtype=np.float64)


def _scaled_plan(
    baseline_plan: pd.DataFrame, limits: list[ChannelLimit], spends: dict[str, float]
) -> pd.DataFrame:
    """The baseline with each channel scaled to its new total, timing unchanged."""
    frame = baseline_plan.copy()
    for limit in limits:
        if limit.baseline_spend > 0:
            scale = spends[limit.channel] / limit.baseline_spend
            frame[limit.channel] = frame[limit.channel].astype(float) * scale
    return frame


def _require_totals(result: ForecastResult, label: str) -> NDArray[np.float64]:
    totals = _per_draw_totals(result)
    if totals is None:
        raise ValueError(
            f"the forecast for plan {label!r} has no posterior draws, so plans can't be "
            "compared draw by draw."
        )
    return totals


def _evaluated(
    label: str,
    frame: pd.DataFrame,
    spends: dict[str, float],
    result: ForecastResult,
    totals: NDArray[np.float64],
    baseline_totals: NDArray[np.float64] | None,
    target: float | None,
    requested: float | None,
) -> EvaluatedPlan:
    low, high = _hdi(totals)
    fields: dict[str, float | None] = {}
    if baseline_totals is not None:
        if totals.shape != baseline_totals.shape:
            raise ValueError(
                f"the forecast for plan {label!r} has {totals.size} posterior draw(s), but the "
                f"baseline has {baseline_totals.size}; plans are compared draw by draw."
            )
        delta = totals - baseline_totals
        delta_low, delta_high = _hdi(delta)
        fields = {
            "delta_vs_baseline_mean": float(np.mean(delta)),
            "delta_vs_baseline_hdi_low": delta_low,
            "delta_vs_baseline_hdi_high": delta_high,
            "probability_beats_baseline": float(np.mean(delta > 0)),
        }
    return EvaluatedPlan(
        label=label,
        plan=frame,
        total_spend=float(sum(spends.values())),
        spend_by_channel=dict(spends),
        expected_outcome_mean=float(np.mean(totals)),
        expected_outcome_hdi_low=low,
        expected_outcome_hdi_high=high,
        probability_reaches_target=(
            probability_of_reaching(totals, target) if target is not None else None
        ),
        requested_probability=requested,
        extrapolation_flags=list(result.extrapolation_flags),
        **fields,  # type: ignore[arg-type]
    )
