"""Unit tests for refresh diff computation and movement classification (issue #17).

Tests cover:
- classify_movement: each class produced under the right conditions
- unexplained_fraction: edge cases and non-trivial inputs
- compute_diff: parameter matching, channel contribution naming, skipping
  parameters absent from one summary, movement_class assignment
- Serialization round-trip preserves movement_class
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ConvergenceSummary,
    ParameterSummary,
    PosteriorSummary,
)
from wanamaker.refresh.classify import (
    MovementClass,
    classify_movement,
    is_signed_parameter,
    is_weakly_identified,
    unexplained_fraction,
    weakly_identified_count,
)
from wanamaker.refresh.diff import (
    ParameterMovement,
    RefreshDiff,
    compute_diff,
    contribution_windows,
    hdi_interval,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _param(name: str, mean: float, low: float, high: float) -> ParameterSummary:
    return ParameterSummary(name=name, mean=mean, sd=0.1, hdi_low=low, hdi_high=high)


def _contrib(channel: str, mean: float, low: float, high: float) -> ChannelContributionSummary:
    return ChannelContributionSummary(
        channel=channel, mean_contribution=mean, hdi_low=low, hdi_high=high
    )


def _summary(
    params: list[ParameterSummary] | None = None,
    contribs: list[ChannelContributionSummary] | None = None,
) -> PosteriorSummary:
    return PosteriorSummary(
        parameters=params or [],
        channel_contributions=contribs or [],
        convergence=ConvergenceSummary(
            max_r_hat=1.005, min_ess_bulk=500.0, n_divergences=0, n_chains=4, n_draws=1000
        ),
    )


# ---------------------------------------------------------------------------
# classify_movement
# ---------------------------------------------------------------------------


class TestClassifyMovement:
    def test_within_prior_ci_when_mean_inside_previous_hdi(self) -> None:
        assert classify_movement((1.5, 2.5), 2.0) == MovementClass.WITHIN_PRIOR_CI

    def test_within_prior_ci_at_lower_bound(self) -> None:
        assert classify_movement((1.5, 2.5), 1.5) == MovementClass.WITHIN_PRIOR_CI

    def test_within_prior_ci_at_upper_bound(self) -> None:
        assert classify_movement((1.5, 2.5), 2.5) == MovementClass.WITHIN_PRIOR_CI

    def test_unexplained_when_mean_outside_previous_hdi(self) -> None:
        assert classify_movement((1.5, 2.5), 5.0) == MovementClass.UNEXPLAINED

    def test_unexplained_below_previous_hdi(self) -> None:
        assert classify_movement((3.0, 5.0), 1.0) == MovementClass.UNEXPLAINED


class TestIsWeaklyIdentified:
    """The flag: 95% interval wider than the estimate, positive parameters only."""

    def test_ratio_exactly_one_is_not_weak(self) -> None:
        # mean 2.0, interval (1.0, 3.0): width 2.0, ratio 1.0; the test is strict.
        assert is_weakly_identified("channel.tv.ec50", 2.0, (1.0, 3.0)) is False

    def test_ratio_just_above_one_is_weak(self) -> None:
        # mean 2.0, interval (0.9, 3.1): width 2.2, ratio 1.1.
        assert is_weakly_identified("channel.tv.ec50", 2.0, (0.9, 3.1)) is True

    def test_contribution_is_assessed(self) -> None:
        assert is_weakly_identified("channel.tv.contribution", 100.0, (10.0, 400.0)) is True

    def test_zero_mean_is_not_assessed(self) -> None:
        assert is_weakly_identified("channel.tv.coefficient", 0.0, (0.0, 100.0)) is None

    @pytest.mark.parametrize(
        "name",
        [
            "control.price.coefficient",
            "baseline.trend",
            "baseline.fourier.sin_1",
            "baseline.level",
            "intercept",
        ],
    )
    def test_signed_parameters_are_not_assessed(self, name: str) -> None:
        # A small effect near zero has a huge width-to-mean ratio however
        # tightly it is estimated, so the ratio says nothing about it.
        assert is_signed_parameter(name)
        assert is_weakly_identified(name, 0.01, (-0.5, 0.5)) is None

    @pytest.mark.parametrize(
        "name", ["channel.tv.half_life", "channel.tv.coefficient", "sigma", "roi.search"]
    )
    def test_positive_parameters_are_not_signed(self, name: str) -> None:
        assert not is_signed_parameter(name)


# ---------------------------------------------------------------------------
# unexplained_fraction
# ---------------------------------------------------------------------------


class TestUnexplainedFraction:
    def _movement(self, cls: MovementClass) -> ParameterMovement:
        return ParameterMovement(
            name="x",
            previous_mean=1.0,
            current_mean=1.0,
            previous_ci=(0.5, 1.5),
            current_ci=(0.5, 1.5),
            movement_class=cls,
        )

    def test_empty_list_returns_zero(self) -> None:
        assert unexplained_fraction([]) == 0.0

    def test_all_unexplained(self) -> None:
        ms = [self._movement(MovementClass.UNEXPLAINED)] * 3
        assert unexplained_fraction(ms) == pytest.approx(1.0)

    def test_none_unexplained(self) -> None:
        ms = [self._movement(MovementClass.WITHIN_PRIOR_CI)] * 4
        assert unexplained_fraction(ms) == pytest.approx(0.0)

    def test_mixed(self) -> None:
        ms = [
            self._movement(MovementClass.UNEXPLAINED),
            self._movement(MovementClass.WITHIN_PRIOR_CI),
            self._movement(MovementClass.UNEXPLAINED),
            self._movement(MovementClass.WEAKLY_IDENTIFIED),
        ]
        assert unexplained_fraction(ms) == pytest.approx(0.5)

    def test_none_movement_class_not_counted(self) -> None:
        m = ParameterMovement(
            name="x",
            previous_mean=1.0,
            current_mean=1.0,
            previous_ci=(0.5, 1.5),
            current_ci=(0.5, 1.5),
            movement_class=None,
        )
        assert unexplained_fraction([m]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_diff — parameter movements
# ---------------------------------------------------------------------------


class TestComputeDiffParameters:
    def test_within_ci_parameter(self) -> None:
        prev = _summary([_param("roi.search", mean=2.0, low=1.5, high=2.5)])
        curr = _summary([_param("roi.search", mean=2.1, low=1.8, high=2.4)])
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert len(diff.movements) == 1
        m = diff.movements[0]
        assert m.name == "roi.search"
        assert m.previous_mean == pytest.approx(2.0)
        assert m.current_mean == pytest.approx(2.1)
        assert m.movement_class == MovementClass.WITHIN_PRIOR_CI

    def test_unexplained_parameter(self) -> None:
        prev = _summary([_param("roi.search", mean=2.0, low=1.5, high=2.5)])
        # Current mean well outside previous HDI, tight CI
        curr = _summary([_param("roi.search", mean=5.0, low=4.8, high=5.2)])
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert diff.movements[0].movement_class == MovementClass.UNEXPLAINED

    def test_weak_identification_is_a_flag_not_a_class(self) -> None:
        prev = _summary([_param("roi.search", mean=2.0, low=1.5, high=2.5)])
        # Very wide CI relative to mean, mean still inside the previous interval.
        curr = _summary([_param("roi.search", mean=2.0, low=0.1, high=10.0)])
        (movement,) = compute_diff(prev, curr, "run_a", "run_b").movements
        assert movement.movement_class == MovementClass.WITHIN_PRIOR_CI
        assert movement.weakly_identified is True

    def test_weak_identification_does_not_excuse_a_movement(self) -> None:
        """Issue #155: a wide interval used to turn this into an explained move."""
        prev = _summary([_param("roi.search", mean=1.5, low=1.0, high=2.0)])
        curr = _summary([_param("roi.search", mean=5.0, low=1.0, high=9.0)])
        diff = compute_diff(prev, curr, "run_a", "run_b")
        (movement,) = diff.movements
        assert movement.movement_class == MovementClass.UNEXPLAINED
        assert movement.weakly_identified is True
        assert unexplained_fraction(diff.movements) == pytest.approx(1.0)
        assert weakly_identified_count(diff.movements) == 1

    def test_well_identified_parameter_is_flagged_false(self) -> None:
        prev = _summary([_param("roi.search", mean=2.0, low=1.5, high=2.5)])
        curr = _summary([_param("roi.search", mean=2.1, low=1.8, high=2.4)])
        (movement,) = compute_diff(prev, curr, "run_a", "run_b").movements
        assert movement.weakly_identified is False

    def test_small_control_coefficient_is_classified_by_its_movement(self) -> None:
        """Issue #155: a near-zero control was always 'weakly identified'."""
        prev = _summary([_param("control.price.coefficient", mean=0.01, low=-0.02, high=0.04)])
        moved = _summary([_param("control.price.coefficient", mean=0.5, low=0.47, high=0.53)])
        stayed = _summary([_param("control.price.coefficient", mean=0.0, low=-0.03, high=0.03)])
        (movement,) = compute_diff(prev, moved, "run_a", "run_b").movements
        assert movement.movement_class == MovementClass.UNEXPLAINED
        assert movement.weakly_identified is None
        (movement,) = compute_diff(prev, stayed, "run_a", "run_b").movements
        assert movement.movement_class == MovementClass.WITHIN_PRIOR_CI

    def test_decay_is_not_counted_beside_half_life(self) -> None:
        """Issue #155: decay = 0.5 ** (1 / half_life) is the same quantity."""
        prev = _summary(
            [
                _param("channel.tv.half_life", mean=2.0, low=1.8, high=2.2),
                _param("channel.tv.decay", mean=0.707, low=0.680, high=0.730),
            ]
        )
        curr = _summary(
            [
                _param("channel.tv.half_life", mean=4.0, low=3.8, high=4.2),
                _param("channel.tv.decay", mean=0.841, low=0.833, high=0.848),
            ]
        )
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert [m.name for m in diff.movements] == ["channel.tv.half_life"]

    def test_decay_is_compared_when_half_life_is_missing(self) -> None:
        prev = _summary([_param("channel.tv.decay", mean=0.707, low=0.680, high=0.730)])
        curr = _summary([_param("channel.tv.decay", mean=0.71, low=0.69, high=0.73)])
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert [m.name for m in diff.movements] == ["channel.tv.decay"]

    def test_weibull_half_life_is_not_counted_beside_shape_and_scale(self) -> None:
        """Two sampled parameters, so two movements, not three."""
        params = [
            _param("channel.tv.weibull_shape", mean=1.5, low=1.2, high=1.8),
            _param("channel.tv.weibull_scale", mean=3.0, low=2.5, high=3.5),
            _param("channel.tv.half_life", mean=2.35, low=2.0, high=2.7),
        ]
        diff = compute_diff(_summary(params), _summary(params), "run_a", "run_b")
        assert [m.name for m in diff.movements] == [
            "channel.tv.weibull_shape",
            "channel.tv.weibull_scale",
        ]

    def test_weibull_half_life_is_compared_when_a_weibull_parameter_is_missing(self) -> None:
        # A geometric previous run has no shape or scale; half-life is what both share.
        prev = _summary([_param("channel.tv.half_life", mean=2.0, low=1.8, high=2.2)])
        curr = _summary(
            [
                _param("channel.tv.weibull_shape", mean=1.5, low=1.2, high=1.8),
                _param("channel.tv.weibull_scale", mean=3.0, low=2.5, high=3.5),
                _param("channel.tv.half_life", mean=2.1, low=1.9, high=2.3),
            ]
        )
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert [m.name for m in diff.movements] == ["channel.tv.half_life"]

    def test_baseline_level_is_not_counted_beside_intercept(self) -> None:
        params = [
            _param("intercept", mean=100.0, low=90.0, high=110.0),
            _param("baseline.level", mean=150.0, low=140.0, high=160.0),
        ]
        diff = compute_diff(_summary(params), _summary(params), "run_a", "run_b")
        assert [m.name for m in diff.movements] == ["intercept"]

    def test_baseline_level_is_compared_against_a_run_without_intercept(self) -> None:
        prev = _summary([_param("baseline.level", mean=150.0, low=140.0, high=160.0)])
        curr = _summary(
            [
                _param("intercept", mean=100.0, low=90.0, high=110.0),
                _param("baseline.level", mean=150.0, low=140.0, high=160.0),
            ]
        )
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert [m.name for m in diff.movements] == ["baseline.level"]

    def test_fourier_coefficients_are_compared(self) -> None:
        prev = _summary([_param("baseline.fourier.sin_1", mean=5.0, low=4.0, high=6.0)])
        curr = _summary([_param("baseline.fourier.sin_1", mean=9.0, low=8.0, high=10.0)])
        (movement,) = compute_diff(prev, curr, "run_a", "run_b").movements
        assert movement.movement_class == MovementClass.UNEXPLAINED

    def test_parameter_absent_from_previous_skipped(self) -> None:
        prev = _summary([_param("roi.search", mean=2.0, low=1.5, high=2.5)])
        curr = _summary(
            [
                _param("roi.search", mean=2.1, low=1.8, high=2.4),
                _param("roi.tv", mean=1.5, low=1.0, high=2.0),  # new channel
            ]
        )
        diff = compute_diff(prev, curr, "run_a", "run_b")
        names = [m.name for m in diff.movements]
        assert "roi.search" in names
        assert "roi.tv" not in names

    def test_parameter_absent_from_current_skipped(self) -> None:
        prev = _summary(
            [
                _param("roi.search", mean=2.0, low=1.5, high=2.5),
                _param("roi.tv", mean=1.5, low=1.0, high=2.0),
            ]
        )
        curr = _summary([_param("roi.search", mean=2.1, low=1.8, high=2.4)])
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert len(diff.movements) == 1
        assert diff.movements[0].name == "roi.search"

    def test_multiple_parameters(self) -> None:
        params = [
            _param(f"p{i}", mean=float(i), low=float(i) - 0.5, high=float(i) + 0.5)
            for i in range(5)
        ]
        prev = _summary(params)
        curr = _summary(params)
        diff = compute_diff(prev, curr, "run_a", "run_b")
        assert len(diff.movements) == 5

    def test_run_ids_preserved(self) -> None:
        prev = _summary([_param("x", 1.0, 0.5, 1.5)])
        curr = _summary([_param("x", 1.0, 0.5, 1.5)])
        diff = compute_diff(prev, curr, "prev_run", "curr_run")
        assert diff.previous_run_id == "prev_run"
        assert diff.current_run_id == "curr_run"

    def test_empty_summaries(self) -> None:
        diff = compute_diff(_summary(), _summary(), "a", "b")
        assert diff.movements == []

    def test_ci_values_stored(self) -> None:
        prev = _summary([_param("x", 2.0, 1.5, 2.5)])
        curr = _summary([_param("x", 2.1, 1.9, 2.3)])
        diff = compute_diff(prev, curr, "a", "b")
        m = diff.movements[0]
        assert m.previous_ci == pytest.approx((1.5, 2.5))
        assert m.current_ci == pytest.approx((1.9, 2.3))


# ---------------------------------------------------------------------------
# compute_diff — channel contribution movements
# ---------------------------------------------------------------------------


class TestComputeDiffContributions:
    def test_contribution_named_with_prefix(self) -> None:
        prev = _summary(contribs=[_contrib("search", 5000.0, 3000.0, 7000.0)])
        curr = _summary(contribs=[_contrib("search", 5100.0, 3200.0, 7100.0)])
        diff = compute_diff(prev, curr, "a", "b")
        assert len(diff.movements) == 1
        assert diff.movements[0].name == "channel.search.contribution"

    def test_contribution_within_ci(self) -> None:
        prev = _summary(contribs=[_contrib("tv", 10000.0, 8000.0, 12000.0)])
        curr = _summary(contribs=[_contrib("tv", 10200.0, 9000.0, 11000.0)])
        diff = compute_diff(prev, curr, "a", "b")
        assert diff.movements[0].movement_class == MovementClass.WITHIN_PRIOR_CI

    def test_contribution_unexplained(self) -> None:
        prev = _summary(contribs=[_contrib("tv", 5000.0, 4500.0, 5500.0)])
        curr = _summary(contribs=[_contrib("tv", 9000.0, 8800.0, 9200.0)])
        diff = compute_diff(prev, curr, "a", "b")
        assert diff.movements[0].movement_class == MovementClass.UNEXPLAINED

    def test_new_channel_skipped(self) -> None:
        prev = _summary(contribs=[_contrib("search", 5000.0, 3000.0, 7000.0)])
        curr = _summary(
            contribs=[
                _contrib("search", 5100.0, 3200.0, 7100.0),
                _contrib("new_channel", 1000.0, 500.0, 1500.0),
            ]
        )
        diff = compute_diff(prev, curr, "a", "b")
        names = [m.name for m in diff.movements]
        assert "channel.new_channel.contribution" not in names


# ---------------------------------------------------------------------------
# compute_diff — parameters and contributions together
# ---------------------------------------------------------------------------


class TestComputeDiffMixed:
    def test_params_and_contribs_both_included(self) -> None:
        prev = _summary(
            params=[_param("roi.search", 2.0, 1.5, 2.5)],
            contribs=[_contrib("search", 5000.0, 3000.0, 7000.0)],
        )
        curr = _summary(
            params=[_param("roi.search", 2.1, 1.9, 2.3)],
            contribs=[_contrib("search", 5100.0, 3200.0, 7100.0)],
        )
        diff = compute_diff(prev, curr, "a", "b")
        names = [m.name for m in diff.movements]
        assert "roi.search" in names
        assert "channel.search.contribution" in names

    def test_result_is_frozen(self) -> None:
        prev = _summary([_param("x", 1.0, 0.5, 1.5)])
        curr = _summary([_param("x", 1.0, 0.5, 1.5)])
        diff = compute_diff(prev, curr, "a", "b")
        with pytest.raises((AttributeError, TypeError)):
            diff.previous_run_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Serialization round-trip preserves movement_class
# ---------------------------------------------------------------------------


class TestMovementClassRoundTrip:
    def test_round_trip_preserves_movement_class(self) -> None:
        from wanamaker.artifacts import deserialize_refresh_diff, serialize_refresh_diff

        diff = RefreshDiff(
            previous_run_id="a",
            current_run_id="b",
            movements=[
                ParameterMovement(
                    name="roi.search",
                    previous_mean=2.0,
                    current_mean=2.1,
                    previous_ci=(1.5, 2.5),
                    current_ci=(1.9, 2.3),
                    movement_class=MovementClass.WITHIN_PRIOR_CI,
                    weakly_identified=False,
                ),
                ParameterMovement(
                    name="roi.tv",
                    previous_mean=1.5,
                    current_mean=5.0,
                    previous_ci=(1.0, 2.0),
                    current_ci=(4.8, 5.2),
                    movement_class=MovementClass.UNEXPLAINED,
                ),
                ParameterMovement(
                    name="roi.ooh",
                    previous_mean=1.0,
                    current_mean=1.0,
                    previous_ci=(0.5, 1.5),
                    current_ci=(0.0, 8.0),
                    movement_class=MovementClass.WEAKLY_IDENTIFIED,
                ),
            ],
        )
        restored = deserialize_refresh_diff(serialize_refresh_diff(diff))
        for orig, rest in zip(diff.movements, restored.movements, strict=True):
            assert rest.movement_class == orig.movement_class
            assert rest.weakly_identified == orig.weakly_identified

    def test_none_movement_class_round_trips(self) -> None:
        from wanamaker.artifacts import deserialize_refresh_diff, serialize_refresh_diff

        diff = RefreshDiff(
            previous_run_id="a",
            current_run_id="b",
            movements=[
                ParameterMovement(
                    name="x",
                    previous_mean=1.0,
                    current_mean=1.0,
                    previous_ci=(0.5, 1.5),
                    current_ci=(0.5, 1.5),
                    movement_class=None,
                )
            ],
        )
        restored = deserialize_refresh_diff(serialize_refresh_diff(diff))
        assert restored.movements[0].movement_class is None

    def test_movement_class_in_json(self) -> None:
        from wanamaker.artifacts import serialize_refresh_diff

        diff = RefreshDiff(
            previous_run_id="a",
            current_run_id="b",
            movements=[
                ParameterMovement(
                    name="x",
                    previous_mean=1.0,
                    current_mean=3.0,
                    previous_ci=(0.9, 1.1),
                    current_ci=(2.9, 3.1),
                    movement_class=MovementClass.UNEXPLAINED,
                )
            ],
        )
        payload = json.loads(serialize_refresh_diff(diff))["payload"]
        assert payload["movements"][0]["movement_class"] == "unexplained"


# ---------------------------------------------------------------------------
# Contributions over the periods both runs cover (appended weeks)
# ---------------------------------------------------------------------------


class TestContributionWindows:
    """Previous run: weeks 1-3. Current run: weeks 1-4 (one appended week).

    Every draw puts the same contribution on weeks 1-3 in both runs
    (total 100), and the new week adds 20. Full-window totals would compare
    100 with 120 and flag a movement that is really just a longer window.
    """

    PREV_PERIODS = ["2024-01-01", "2024-01-08", "2024-01-15"]
    CURR_PERIODS = [*PREV_PERIODS, "2024-01-22"]

    @staticmethod
    def _draws(per_period: list[float], offsets: list[float]) -> np.ndarray:
        return np.array([[v + o for v in per_period] for o in offsets])

    def _windows(self):
        offsets = [-1.0, 0.0, 1.0]
        prev = {"tv": self._draws([30.0, 30.0, 40.0], offsets)}
        curr = {"tv": self._draws([30.0, 30.0, 40.0, 20.0], offsets)}
        return contribution_windows(prev, self.PREV_PERIODS, curr, self.CURR_PERIODS)

    def test_shared_window_excludes_new_weeks(self) -> None:
        windows = self._windows()
        assert windows.shared_periods == self.PREV_PERIODS
        assert windows.previous["tv"].mean == pytest.approx(100.0)
        assert windows.current["tv"].mean == pytest.approx(100.0)
        assert windows.new_periods == ["2024-01-22"]
        (new,) = windows.new_period_contributions
        assert new.channel == "tv"
        assert new.mean == pytest.approx(20.0)

    def test_interval_is_taken_over_per_draw_window_totals(self) -> None:
        # Draw totals over weeks 1-3 are 97, 100, 103.
        windows = self._windows()
        assert windows.previous["tv"].hdi_low == pytest.approx(97.0)
        assert windows.previous["tv"].hdi_high == pytest.approx(103.0)

    def test_compute_diff_compares_the_shared_window(self) -> None:
        prev = _summary(contribs=[_contrib("tv", 100.0, 97.0, 103.0)])
        # The current summary's full-window total includes the new week.
        curr = _summary(contribs=[_contrib("tv", 120.0, 117.0, 123.0)])
        diff = compute_diff(prev, curr, "r1", "r2", windows=self._windows())
        (movement,) = diff.movements
        assert movement.name == "channel.tv.contribution"
        assert movement.previous_mean == pytest.approx(100.0)
        assert movement.current_mean == pytest.approx(100.0)
        assert movement.movement_class == MovementClass.WITHIN_PRIOR_CI
        assert diff.n_comparison_periods == 3
        assert (diff.comparison_start, diff.comparison_end) == ("2024-01-01", "2024-01-15")
        assert diff.new_periods == ["2024-01-22"]
        assert diff.new_period_contributions[0].mean == pytest.approx(20.0)

    def test_full_window_totals_would_have_flagged_the_new_week(self) -> None:
        """Documents the failure the windows prevent (same periods assumed)."""
        prev = _summary(contribs=[_contrib("tv", 100.0, 97.0, 103.0)])
        curr = _summary(contribs=[_contrib("tv", 120.0, 117.0, 123.0)])
        (movement,) = compute_diff(prev, curr, "r1", "r2").movements
        assert movement.movement_class != MovementClass.WITHIN_PRIOR_CI

    def test_different_recorded_windows_without_draws_skip_contributions(self) -> None:
        prev = dataclasses.replace(
            _summary(contribs=[_contrib("tv", 100.0, 97.0, 103.0)]), periods=None
        )
        curr = dataclasses.replace(
            _summary(contribs=[_contrib("tv", 120.0, 117.0, 123.0)]),
            periods=self.CURR_PERIODS,
        )
        diff = compute_diff(prev, curr, "r1", "r2")
        assert diff.movements == []
        assert diff.contributions_compared is False

    def test_mismatched_draw_columns_raise(self) -> None:
        with pytest.raises(ValueError, match="expected \\(n_draws, 3\\)"):
            contribution_windows(
                {"tv": np.ones((2, 4))},
                self.PREV_PERIODS,
                {"tv": np.ones((2, 4))},
                self.CURR_PERIODS,
            )

    def test_round_trip_preserves_window_fields(self) -> None:
        from wanamaker.artifacts import deserialize_refresh_diff, serialize_refresh_diff

        prev = _summary(contribs=[_contrib("tv", 100.0, 97.0, 103.0)])
        curr = _summary(contribs=[_contrib("tv", 120.0, 117.0, 123.0)])
        diff = compute_diff(prev, curr, "r1", "r2", windows=self._windows())
        assert deserialize_refresh_diff(serialize_refresh_diff(diff)) == diff


def test_hdi_interval_matches_arviz() -> None:
    az = pytest.importorskip("arviz")
    rng = np.random.default_rng(7)
    samples = rng.gamma(2.0, 3.0, size=1001)
    low, high = hdi_interval(samples, 0.95)
    expected = az.hdi(samples, hdi_prob=0.95)
    assert (low, high) == pytest.approx((float(expected[0]), float(expected[1])))


def test_scenario_and_refresh_intervals_use_the_same_helper() -> None:
    # #158: one HDI helper for every report, matching ArviZ's draw count.
    from wanamaker.forecast.scenarios import _hdi
    from wanamaker.intervals import hdi_interval as shared

    assert hdi_interval is shared
    rng = np.random.default_rng(11)
    samples = rng.lognormal(0.0, 1.0, size=257)
    assert _hdi(samples, 0.9) == shared(samples, 0.9)


@pytest.mark.parametrize("mass", [0.0, 1.5])
def test_hdi_interval_rejects_bad_mass(mass: float) -> None:
    with pytest.raises(ValueError, match="mass must be in"):
        hdi_interval(np.arange(10.0), mass)
