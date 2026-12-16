"""Suggested plans for a budget or a target (#112, #124).

The engine is a stub with a known response, so the search can be checked
against answers worked out by hand:

    outcome per draw = k * (3 * sqrt(spend_a) + sqrt(spend_b))

With square-root responses the best split of a budget puts spend in the ratio
of the squared coefficients, 9 : 1, and the best outcome for a total spend B
is ``k * sqrt(10 * B)``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from wanamaker.engine.summary import (
    ChannelContributionSummary,
    PosteriorSummary,
    PredictiveSummary,
)
from wanamaker.forecast import (
    ScenarioGenerationConstraints,
    compare_scenarios,
    probability_of_reaching,
    suggest_plan,
)
from wanamaker.forecast.allocation import (
    RESPONSE_GRID,
    TARGET_PROBABILITIES,
    best_splits,
    channel_limits,
    split_for,
)
from wanamaker.reports import build_plan_suggestion_context, render_plan_suggestion

_COEFFICIENTS = {"a": 3.0, "b": 1.0}
_DRAW_SCALES = np.array([0.8, 0.9, 1.1, 1.2])


class _SqrtEngine:
    """Outcome per draw = k * sum(coefficient * sqrt(channel total spend))."""

    def _totals(self, spend_by_channel: dict[str, float]) -> np.ndarray:
        media = sum(_COEFFICIENTS[c] * np.sqrt(x) for c, x in spend_by_channel.items())
        return _DRAW_SCALES * media

    def posterior_predictive(self, posterior_summary, new_data, seed):
        spend = {c: float(new_data[c].sum()) for c in _COEFFICIENTS}
        n = len(new_data)
        draws = np.repeat(self._totals(spend)[:, None] / n, n, axis=1)
        mean = draws.mean(axis=0).tolist()
        return PredictiveSummary(
            periods=new_data["period"].astype(str).tolist(),
            mean=mean,
            hdi_low=mean,
            hdi_high=mean,
            draws=draws.tolist(),
        )

    def channel_response(self, posterior_summary, new_data, multipliers, seed):
        out = {}
        for channel, coefficient in _COEFFICIENTS.items():
            total = float(new_data[channel].sum())
            out[channel] = np.stack(
                [_DRAW_SCALES * coefficient * np.sqrt(m * total) for m in multipliers]
            )
        return out


def _summary(**overrides: dict) -> PosteriorSummary:
    channels = []
    for name in _COEFFICIENTS:
        fields = {
            "channel": name,
            "mean_contribution": 0.0,
            "hdi_low": 0.0,
            "hdi_high": 0.0,
            "observed_spend_min": 100.0,
            "observed_spend_max": 300.0,
        }
        fields.update(overrides.get(name, {}))
        channels.append(ChannelContributionSummary(**fields))
    return PosteriorSummary(channel_contributions=channels)


def _baseline() -> pd.DataFrame:
    return pd.DataFrame(
        {"period": ["2026-01-05", "2026-01-12"], "a": [200.0, 300.0], "b": [250.0, 250.0]}
    )


def _constraints(**overrides: object) -> ScenarioGenerationConstraints:
    fields: dict[str, object] = {
        "budget_mode": "hold_total",
        "top_n": 5,
        "max_channel_change": 1.0,
        "max_total_moved_budget": 0.2,
        "locked_channels": (),
        "excluded_channels": (),
        "min_spend": (),
        "max_spend": (),
        "require_historical_support": False,
    }
    fields.update(overrides)
    return ScenarioGenerationConstraints(**fields)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The knapsack recursion
# ---------------------------------------------------------------------------


def test_best_splits_matches_brute_force_on_non_concave_values() -> None:
    """S-shaped values, where a greedy rule can stall: check every split."""
    rng = np.random.default_rng(3)
    values = [np.concatenate([[0.0], np.cumsum(rng.uniform(0, 5, size=n))]) for n in (4, 3, 5)]
    values[0][1:3] = [0.1, 0.2]  # slow start, then a jump: non-concave

    best, choices = best_splits(values)

    for total in range(best.size):
        brute = max(
            sum(v[j] for v, j in zip(values, split, strict=True))
            for split in itertools.product(*(range(v.size) for v in values))
            if sum(split) == total
        )
        assert best[total] == pytest.approx(brute)
        split = split_for(choices, total)
        assert sum(split) == total
        assert sum(v[j] for v, j in zip(values, split, strict=True)) == pytest.approx(brute)


def test_probability_of_reaching_worked_example() -> None:
    """Issue #124: draws [90, 100, 110, 120] with target 105 give 50 %."""
    assert probability_of_reaching(np.array([90.0, 100.0, 110.0, 120.0]), 105.0) == 0.5
    with pytest.raises(ValueError, match="no posterior draws"):
        probability_of_reaching(np.array([]), 1.0)


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


def test_limits_follow_max_channel_change_and_bounds() -> None:
    limits = channel_limits(
        _summary(),
        _baseline(),
        _constraints(max_channel_change=0.2, min_spend=(("a", 450.0),), max_spend=(("b", 550.0),)),
    )
    by_channel = {limit.channel: limit for limit in limits}

    assert (by_channel["a"].low, by_channel["a"].high) == pytest.approx((450.0, 600.0))
    assert (by_channel["b"].low, by_channel["b"].high) == pytest.approx((400.0, 550.0))


def test_limits_hold_channels_that_cannot_move() -> None:
    limits = channel_limits(
        _summary(b={"spend_invariant": True}),
        _baseline(),
        _constraints(locked_channels=("a",)),
    )
    assert [(limit.held_reason, limit.low, limit.high) for limit in limits] == [
        ("locked", 500.0, 500.0),
        ("spend_invariant", 500.0, 500.0),
    ]


def test_limits_keep_every_period_inside_observed_spend() -> None:
    """a peaks at 300 per period and the model saw at most 300: it can't rise.

    b spends 250 per period against a seen range of 100 to 300: it can scale
    by 0.4 to 1.2.
    """
    limits = channel_limits(_summary(), _baseline(), _constraints(require_historical_support=True))
    by_channel = {limit.channel: limit for limit in limits}

    assert by_channel["a"].high == pytest.approx(500.0)
    assert by_channel["a"].low == pytest.approx(250.0)  # trough 200 can halve to 100
    assert (by_channel["b"].low, by_channel["b"].high) == pytest.approx((200.0, 600.0))


def test_limits_report_contradictory_bounds() -> None:
    with pytest.raises(ValueError, match="no allowed spend for channel 'a'"):
        channel_limits(
            _summary(), _baseline(), _constraints(max_channel_change=0.1, min_spend=(("a", 900.0),))
        )


# ---------------------------------------------------------------------------
# Budget mode
# ---------------------------------------------------------------------------


def test_budget_plan_is_close_to_the_known_best_split() -> None:
    """Best split of 1,000 is 900 / 100; the baseline's 500 / 500 scores less."""
    result = suggest_plan(_summary(), _baseline(), _constraints(), seed=0, engine=_SqrtEngine())

    [plan] = result.plans
    assert plan.total_spend == pytest.approx(1000.0)
    assert plan.spend_by_channel["a"] == pytest.approx(900.0, abs=50.0)
    # Timing is kept: a's periods stay in the baseline's 2 : 3 ratio.
    assert plan.plan["a"].tolist() == pytest.approx(
        [0.4 * plan.spend_by_channel["a"], 0.6 * plan.spend_by_channel["a"]]
    )
    # Reported numbers are the engine's forecast of the plan itself.
    exact = np.mean(_DRAW_SCALES) * (
        3 * np.sqrt(plan.spend_by_channel["a"]) + np.sqrt(plan.spend_by_channel["b"])
    )
    assert plan.expected_outcome_mean == pytest.approx(exact)
    assert plan.expected_outcome_mean == pytest.approx(np.sqrt(10 * 1000.0), rel=0.01)
    assert plan.expected_outcome_mean > result.baseline.expected_outcome_mean
    assert plan.probability_beats_baseline == 1.0
    assert plan.delta_vs_baseline_hdi_low > 0
    assert result.baseline.probability_beats_baseline is None


def test_budget_plan_respects_limits_and_reports_target_probability() -> None:
    """a may rise 20 % at most, so 600 / 400; outcome is k * 93.48."""
    result = suggest_plan(
        _summary(),
        _baseline(),
        _constraints(max_channel_change=0.2),
        seed=0,
        engine=_SqrtEngine(),
        budget=1000.0,
        target=100.0,
    )

    [plan] = result.plans
    assert plan.spend_by_channel == pytest.approx({"a": 600.0, "b": 400.0})
    # k * 93.48 reaches 100 for k = 1.1 and 1.2 only.
    assert plan.probability_reaches_target == 0.5
    assert result.spend_range == pytest.approx((800.0, 1200.0))


def test_budget_outside_the_limits_is_refused_with_the_allowed_range() -> None:
    with pytest.raises(ValueError, match=r"between 800\.00 and 1,200\.00"):
        suggest_plan(
            _summary(),
            _baseline(),
            _constraints(max_channel_change=0.2),
            seed=0,
            engine=_SqrtEngine(),
            budget=1500.0,
        )


def test_held_channels_keep_their_baseline_spend() -> None:
    result = suggest_plan(
        _summary(),
        _baseline(),
        _constraints(locked_channels=("a",)),
        seed=0,
        engine=_SqrtEngine(),
        budget=800.0,
    )
    [plan] = result.plans
    assert plan.spend_by_channel == pytest.approx({"a": 500.0, "b": 300.0})


# ---------------------------------------------------------------------------
# Target mode
# ---------------------------------------------------------------------------


def test_target_plans_use_the_lowest_spend_that_reaches_it() -> None:
    """Target 110. Best outcome at spend B is k * sqrt(10 B).

    50 %: the two draws with k >= 1.1 need sqrt(10 B) >= 100, so B = 1,000.
    80 % and 90 %: with four draws that means every draw, and k = 0.8 would
    need 137.5, above the 126.5 the limits allow at their maximum spend of
    2,000. There the best is three draws in four.
    """
    result = suggest_plan(
        _summary(), _baseline(), _constraints(), seed=0, engine=_SqrtEngine(), target=110.0
    )

    [plan] = result.plans
    assert plan.requested_probability == 0.5
    assert plan.label == "target_50pct"
    assert 1000.0 <= plan.total_spend <= 1060.0
    assert plan.probability_reaches_target == 0.5
    assert result.baseline.probability_reaches_target == 0.0

    assert [row.requested_probability for row in result.unreached] == [0.8, 0.9]
    assert all(row.best_probability == 0.75 for row in result.unreached)
    assert TARGET_PROBABILITIES == (0.5, 0.8, 0.9)


def test_target_out_of_reach_returns_no_plan() -> None:
    result = suggest_plan(
        _summary(), _baseline(), _constraints(), seed=0, engine=_SqrtEngine(), target=1e6
    )
    assert result.plans == []
    assert len(result.unreached) == 3


def test_response_grid_covers_zero_to_twice_baseline() -> None:
    assert RESPONSE_GRID[0] == 0.0
    assert RESPONSE_GRID[-1] == 2.0
    assert 1.0 in RESPONSE_GRID


def test_limits_beyond_the_response_grid_are_refused_not_cut() -> None:
    # #158: the grid stops at 2x baseline. A max_channel_change above 1 used
    # to be cut to 2x without a word; now it is refused with the fix.
    with pytest.raises(ValueError, match="evaluated only up to 2x.*at most 1"):
        channel_limits(_summary(), _baseline(), _constraints(max_channel_change=1.5))


def test_max_spend_above_the_change_limit_has_no_effect() -> None:
    # Documented in api_reference.md: bounds only tighten max_channel_change.
    limits = channel_limits(
        _summary(), _baseline(), _constraints(max_channel_change=0.2, max_spend=(("a", 5000.0),))
    )
    by_channel = {limit.channel: limit for limit in limits}
    assert by_channel["a"].high == pytest.approx(600.0)


# ---------------------------------------------------------------------------
# Report text and scenario comparison
# ---------------------------------------------------------------------------

_BANNED = ("optimized budget", "optimal allocation", "best budget", "guaranteed", "maximize roi")


@pytest.mark.parametrize("target", [None, 110.0, 1e6])
def test_report_reads_as_a_suggestion(target: float | None) -> None:
    result = suggest_plan(
        _summary(b={"spend_invariant": True}),
        _baseline(),
        _constraints(),
        seed=0,
        engine=_SqrtEngine(),
        target=target,
    )
    text = render_plan_suggestion(
        build_plan_suggestion_context(
            result, run_id="run1", max_channel_change=1.0, require_historical_support=False
        )
    )

    assert "# Suggested plan" in text
    assert "the model is an estimate" in text
    assert "its spend didn't vary" in text
    assert not any(phrase in text.lower() for phrase in _BANNED)
    if target is None:
        assert "P(reaches target)" not in text
    if target == 1e6:
        assert "## No plan to suggest" in text
        assert "not reached" in text


def test_report_explains_the_target_probability() -> None:
    result = suggest_plan(
        _summary(), _baseline(), _constraints(), seed=0, engine=_SqrtEngine(), target=110.0
    )
    text = render_plan_suggestion(
        build_plan_suggestion_context(
            result, run_id="run1", max_channel_change=1.0, require_historical_support=False
        )
    )

    assert "| `target_50pct` |" in text
    assert "it does not mean the plan reaches 80% of the target" in text
    assert "- 80%: not reached." in text


def _report(**kwargs: float) -> str:
    result = suggest_plan(
        _summary(), _baseline(), _constraints(), seed=0, engine=_SqrtEngine(), **kwargs
    )
    return render_plan_suggestion(
        build_plan_suggestion_context(
            result, run_id="run1", max_channel_change=1.0, require_historical_support=False
        )
    )


def test_report_says_when_a_plan_spends_a_different_total() -> None:
    """#166: a plan with a bigger budget has not been shown to pay for it."""
    baseline_total = float(_baseline()[["a", "b"]].to_numpy().sum())

    assert "spend a different total from the baseline" not in _report()
    text = _report(budget=baseline_total * 1.2)
    assert "spend a different total from the baseline" in text
    assert "do not count" in text


def test_compare_scenarios_reports_target_probability() -> None:
    plans = [_baseline(), _baseline().assign(a=[400.0, 600.0])]

    without = compare_scenarios(_summary(), plans, seed=0, engine=_SqrtEngine())
    with_target = compare_scenarios(_summary(), plans, seed=0, engine=_SqrtEngine(), target=100.0)

    assert all(result.probability_reaches_target is None for result in without)
    by_name = {result.plan_name: result for result in with_target}
    # Baseline: k * 89.4 reaches 100 for k = 1.2 only. Doubling a: k * 117.2
    # reaches it for k >= 0.9.
    assert by_name["Plan 1"].probability_reaches_target == 0.25
    assert by_name["Plan 2"].probability_reaches_target == 0.75


# ---------------------------------------------------------------------------
# Exact forecasts decide; interpolation only guides the search
# ---------------------------------------------------------------------------


class _StepEngine(_SqrtEngine):
    """Channel a pays nothing until a step, placed between two grid points.

    Interpolating across the step credits spend below it with outcome the
    engine's own forecast doesn't give.
    """

    step = 560.0  # grid points around it: 550 and 600 (baseline 500)

    def _totals(self, spend_by_channel: dict[str, float]) -> np.ndarray:
        media = 100.0 * (spend_by_channel["a"] >= self.step) + 0.001 * spend_by_channel["b"]
        return _DRAW_SCALES * media

    def channel_response(self, posterior_summary, new_data, multipliers, seed):
        a, b = float(new_data["a"].sum()), float(new_data["b"].sum())
        return {
            "a": np.stack([_DRAW_SCALES * 100.0 * (m * a >= self.step) for m in multipliers]),
            "b": np.stack([_DRAW_SCALES * 0.001 * m * b for m in multipliers]),
        }


@pytest.mark.parametrize("step", [510.0, 560.0, 590.0])
def test_target_plans_meet_their_probability_in_the_exact_forecast(step: float) -> None:
    engine = _StepEngine()
    engine.step = step

    result = suggest_plan(
        _summary(), _baseline(), _constraints(), seed=0, engine=engine, target=50.0
    )

    assert result.plans
    for plan in result.plans:
        assert plan.requested_probability is not None
        assert plan.probability_reaches_target is not None
        assert plan.probability_reaches_target >= plan.requested_probability
        assert plan.spend_by_channel["a"] >= step
    # The lowest such spend is just above the step, with b at zero.
    assert result.plans[0].total_spend <= step + 2 * 2000.0 / 400


def test_unreached_target_reports_an_exact_probability() -> None:
    """The step sits above a's highest allowed spend, so nothing reaches 50."""
    engine = _StepEngine()
    engine.step = 590.0

    result = suggest_plan(
        _summary(),
        _baseline(),
        _constraints(max_channel_change=0.16),
        seed=0,
        engine=engine,
        target=50.0,
    )

    assert result.plans == []
    assert [row.best_probability for row in result.unreached] == [0.0, 0.0, 0.0]


def _three_to_one_baseline() -> pd.DataFrame:
    return pd.DataFrame({"period": ["2026-01-05"], "a": [1003.0], "b": [997.0]})


@pytest.mark.parametrize("budget", [1000.0, 1777.7, 2000.0, 2995.0, 2999.9, 3000.0])
def test_budget_is_spent_in_full_when_channel_ranges_do_not_divide_evenly(budget: float) -> None:
    result = suggest_plan(
        _summary(),
        _three_to_one_baseline(),
        _constraints(max_channel_change=0.5),
        seed=0,
        engine=_SqrtEngine(),
        budget=budget,
    )

    [plan] = result.plans
    assert plan.total_spend == pytest.approx(budget, rel=1e-9)
    for limit in result.limits:
        spend = plan.spend_by_channel[limit.channel]
        assert limit.low - 1e-9 <= spend <= limit.high + 1e-9


def test_target_reached_only_at_the_highest_allowed_spend() -> None:
    """Every channel at its limit must be considered, not just whole units."""
    top = 3 * np.sqrt(1003.0 * 1.5) + np.sqrt(997.0 * 1.5)
    result = suggest_plan(
        _summary(),
        _three_to_one_baseline(),
        _constraints(max_channel_change=0.5),
        seed=0,
        engine=_SqrtEngine(),
        target=float(1.1 * top * (1 - 1e-9)),
    )

    [plan] = result.plans
    assert plan.requested_probability == 0.5
    assert plan.total_spend == pytest.approx(3000.0)


@pytest.mark.parametrize(
    ("overrides", "summary_overrides", "reason"),
    [
        ({"locked_channels": ("a",), "min_spend": (("a", 600.0),)}, {}, "locked"),
        ({"excluded_channels": ("a",), "max_spend": (("a", 400.0),)}, {}, "excluded"),
        ({"max_spend": (("a", 400.0),)}, {"a": {"spend_invariant": True}}, "vary"),
    ],
)
def test_held_channel_outside_its_bounds_is_refused(
    overrides: dict, summary_overrides: dict, reason: str
) -> None:
    with pytest.raises(ValueError, match=f"channel 'a'.*{reason}"):
        channel_limits(_summary(**summary_overrides), _baseline(), _constraints(**overrides))


def test_zero_baseline_channel_with_a_minimum_is_refused() -> None:
    with pytest.raises(ValueError, match="channel 'a'.*no baseline spend"):
        channel_limits(
            _summary(),
            _baseline().assign(a=[0.0, 0.0]),
            _constraints(min_spend=(("a", 10.0),)),
        )


def test_held_channel_within_its_bounds_is_accepted() -> None:
    [a, _] = channel_limits(
        _summary(),
        _baseline(),
        _constraints(locked_channels=("a",), min_spend=(("a", 500.0),), max_spend=(("a", 500.0),)),
    )
    assert (a.low, a.high, a.held_reason) == (500.0, 500.0, "locked")
