"""Calibration-behavior benchmarks (issue #81).

Integration-level tests proving lift-test calibration moves the
posterior in the expected direction with the expected precision
sensitivity, without changing any prior, and that the Trust Card's
``lift_test_consistency`` dimension fires correctly when the lift test
agrees / disagrees with the rest of the model.

The unit tests in ``tests/unit/test_lift_test_calibration.py`` already
cover loading, schema validation, and the ``LiftPrior`` conversion.
This file complements those with **engine-level** behavior — real
PyMC fits — to make calibration a tested product contract, not just a
loader feature.

All tests are gated behind ``benchmark`` and ``engine`` markers, so the
fast unit-test CI tier does not run them. CI runs this file on pushes to
``master`` and on manual dispatch.

Runtime budget: each fit uses ``runtime_mode="quick"`` on the small
``lift_test_calibration`` benchmark dataset (80 weeks, 3 channels). On
a modern laptop a fit completes in ~30–90 seconds, and a fit with a lift
test samples twice (with and without it). The tests share
five module-scoped fits across all assertions to keep total runtime
bounded.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from wanamaker.benchmarks.loaders import load_lift_test_calibration

pytestmark = [pytest.mark.benchmark, pytest.mark.engine]

# True ROI from the calibration benchmark dataset metadata. The dataset
# was generated with this value, so a tight lift-test prior centred here
# should pull the posterior toward 1.8.
_TRUE_ROI = 1.8

# A lift test below the uncalibrated posterior mean, for the directionality
# check. It does not contradict the model: media is a small part of revenue
# here and the noise is large, so without a lift test the paid-search ROI is
# about 0.85 with a 95% interval of roughly 0.0 to 2.0 (standard mode), and
# 0.5 is inside it.
_LOW_ROI = 0.5

# A lift test that does contradict the model: about four times the top of the
# uncalibrated interval.
_CONTRADICTING_ROI = 8.0

# Quick-mode runtime keeps total test time tractable. Standard or full
# would tighten the posteriors but would also push the suite well past
# the runtime budget. Tolerances below are sized for quick mode.
_RUNTIME_MODE = "quick"
_SEED = 7


def _build_spec(lift_priors: Mapping[str, Any] | None = None):
    """Construct a ``ModelSpec`` for the calibration benchmark dataset.

    Lazily imports engine modules so the file imports cleanly under the
    no-engine unit tier.
    """
    from wanamaker.model.spec import ChannelSpec, ModelSpec

    _, _, metadata = load_lift_test_calibration()
    channels = [ChannelSpec(name=name, category=name) for name in metadata["spend_columns"]]
    return ModelSpec(
        channels=channels,
        target_column=metadata["target_column"],
        date_column=metadata["date_column"],
        control_columns=list(metadata["control_columns"]),
        lift_test_priors=dict(lift_priors or {}),
    )


def _fit(lift_priors: Mapping[str, Any] | None = None):
    """Run a quick-mode PyMC fit with the given lift-test priors."""
    pytest.importorskip("pymc")
    from wanamaker.engine.pymc import PyMCEngine

    df, _, _ = load_lift_test_calibration()
    spec = _build_spec(lift_priors)
    engine = PyMCEngine()
    return engine.fit(spec, df, seed=_SEED, runtime_mode=_RUNTIME_MODE)


def _lift_prior(mean_roi: float, sd_roi: float):
    """Build a single-channel ``LiftPrior`` for ``paid_search``."""
    from wanamaker.model.spec import LiftPrior

    return {"paid_search": LiftPrior(mean_roi=mean_roi, sd_roi=sd_roi, confidence=0.95)}


def _dated_lift_prior(mean_roi: float, sd_roi: float):
    """The same, over the dates of the benchmark's lift-test CSV."""
    from wanamaker.model.spec import LiftPrior, LiftTestWindow

    window = LiftTestWindow("2024-09-02", "2024-12-15", mean_roi=mean_roi, sd_roi=sd_roi)
    return {
        "paid_search": LiftPrior(
            mean_roi=mean_roi, sd_roi=sd_roi, confidence=0.95, windows=(window,)
        )
    }


def _paid_search_roi(fit_result: Any) -> tuple[float, float, float]:
    """Pull the ``paid_search`` posterior ROI mean and 95% HDI."""
    for c in fit_result.summary.channel_contributions:
        if c.channel == "paid_search":
            return c.roi_mean, c.roi_hdi_low, c.roi_hdi_high
    raise AssertionError("paid_search not in fit result")


# ---------------------------------------------------------------------------
# Fixtures: five shared fits
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline_fit():
    """Uncalibrated fit. Reference for all comparison tests."""
    return _fit(lift_priors=None)


@pytest.fixture(scope="module")
def calibrated_at_true_tight():
    """Lift-test centred at true ROI (1.8) with a tight ±0.05 sd."""
    return _fit(lift_priors=_lift_prior(mean_roi=_TRUE_ROI, sd_roi=0.05))


@pytest.fixture(scope="module")
def calibrated_at_true_wide():
    """Lift-test centred at true ROI (1.8) with a wide ±0.5 sd.

    Same point estimate as ``calibrated_at_true_tight`` so the only
    difference between the two posteriors is precision.
    """
    return _fit(lift_priors=_lift_prior(mean_roi=_TRUE_ROI, sd_roi=0.5))


@pytest.fixture(scope="module")
def calibrated_low():
    """Lift-test below the uncalibrated posterior mean, with a tight ±0.05 sd."""
    return _fit(lift_priors=_lift_prior(mean_roi=_LOW_ROI, sd_roi=0.05))


@pytest.fixture(scope="module")
def calibrated_at_contradiction():
    """Precise, dated lift-test far outside the uncalibrated posterior interval.

    Dated like a test loaded from a CSV, so the comparison runs over the
    test's own weeks.
    """
    return _fit(lift_priors=_dated_lift_prior(mean_roi=_CONTRADICTING_ROI, sd_roi=0.05))


# ---------------------------------------------------------------------------
# Behavior contracts
# ---------------------------------------------------------------------------


def test_calibration_pulls_posterior_toward_lower_lift_test(
    baseline_fit,
    calibrated_low,
) -> None:
    """Directionality: a lift-test placed below the uncalibrated posterior
    mean (about 0.85) pulls the calibrated mean down toward it."""
    baseline_mean, _, _ = _paid_search_roi(baseline_fit)
    calibrated_mean, _, _ = _paid_search_roi(calibrated_low)

    assert calibrated_mean < baseline_mean, (
        f"calibrated posterior mean {calibrated_mean:.3f} should be below "
        f"baseline mean {baseline_mean:.3f} when the lift-test is anchored "
        f"at {_LOW_ROI}"
    )
    # And materially below — sampling noise alone should not produce a
    # gap this large in quick mode.
    assert (baseline_mean - calibrated_mean) > 0.20, (
        "expected the low lift-test to move the posterior at "
        f"least 0.20 ROI units below baseline; saw {baseline_mean - calibrated_mean:.3f}"
    )


def test_narrow_ci_pulls_posterior_more_than_wide_ci(
    calibrated_at_true_tight,
    calibrated_at_true_wide,
) -> None:
    """Precision sensitivity: same lift-test point (1.8), different CI
    widths. The narrow-CI fit's posterior should be closer to 1.8 than
    the wide-CI fit's posterior. Equivalently, the narrow fit's HDI
    should be narrower than the wide fit's HDI.
    """
    tight_mean, tight_low, tight_high = _paid_search_roi(calibrated_at_true_tight)
    wide_mean, wide_low, wide_high = _paid_search_roi(calibrated_at_true_wide)

    tight_distance = abs(tight_mean - _TRUE_ROI)
    wide_distance = abs(wide_mean - _TRUE_ROI)
    tight_width = tight_high - tight_low
    wide_width = wide_high - wide_low

    # Either the mean is pulled closer or the HDI is tighter — both are
    # legitimate signs of stronger pull. Requiring both would be too
    # brittle in quick mode where chains are short.
    assert tight_distance <= wide_distance + 0.01 or tight_width < wide_width, (
        "narrow-CI calibration should produce a posterior at least as "
        "close to the lift-test point or tighter than wide-CI calibration. "
        f"narrow: mean={tight_mean:.3f} HDI=[{tight_low:.3f}, {tight_high:.3f}] "
        f"wide: mean={wide_mean:.3f} HDI=[{wide_low:.3f}, {wide_high:.3f}]"
    )
    # Stronger separately-checkable invariant: tight HDI is narrower than
    # wide HDI by a non-trivial margin.
    assert tight_width < wide_width, (
        f"narrow-CI HDI width {tight_width:.3f} should be strictly less "
        f"than wide-CI HDI width {wide_width:.3f}"
    )


def test_calibration_leaves_every_prior_unchanged() -> None:
    """Calibration adds one observation and changes no prior (FR-3.3).

    The check is on priors, not posteriors. The lift test is an observation
    of the channel's ROI, which depends on the coefficient, adstock and
    saturation together, so it legitimately informs all of them: on this
    dataset the EC50 posterior mean falls about 40% with a 1.8 ± 0.05 test.
    """
    pm = pytest.importorskip("pymc")
    import numpy as np

    from wanamaker.engine.pymc import PyMCEngine

    df, _, metadata = load_lift_test_calibration()

    def build(lift_priors: Mapping[str, Any] | None):
        model, *_ = PyMCEngine()._build_model(
            pm,
            _build_spec(lift_priors),
            df,
            metadata["target_column"],
            metadata["date_column"],
        )
        return model

    plain = build(None)
    calibrated = build(_lift_prior(mean_roi=_TRUE_ROI, sd_roi=0.05))

    names = [rv.name for rv in plain.free_RVs]
    assert [rv.name for rv in calibrated.free_RVs] == names
    for parameter in ("half_life", "ec50", "slope", "coefficient"):
        assert f"channel__paid_search__{parameter}" in names
    assert {rv.name for rv in calibrated.observed_RVs} - {rv.name for rv in plain.observed_RVs} == {
        "lift_test__paid_search"
    }

    # Each prior's log density must match at several points, not just one.
    plain_logp = plain.compile_logp(vars=plain.free_RVs, sum=False)
    calibrated_logp = calibrated.compile_logp(vars=calibrated.free_RVs, sum=False)
    start = plain.initial_point()
    for offset in (-1.0, 0.0, 0.7):
        point = {name: value + offset for name, value in start.items()}
        for name, expected, actual in zip(
            names, plain_logp(point), calibrated_logp(point), strict=True
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, err_msg=name)


def test_trust_card_passes_when_lift_test_agrees_with_data(
    calibrated_at_true_tight,
) -> None:
    """Lift-test centred at the true ROI with a tight CI: the posterior
    should land near 1.8, overlapping the lift-test interval, and the
    Trust Card's ``lift_test_consistency`` dimension should be ``pass``.
    """
    from wanamaker.trust_card.card import TrustStatus
    from wanamaker.trust_card.compute import build_trust_card

    summary = calibrated_at_true_tight.summary
    lift_priors = _lift_prior(mean_roi=_TRUE_ROI, sd_roi=0.05)
    card = build_trust_card(summary, lift_test_priors=lift_priors)

    dim = next(d for d in card.dimensions if d.name == "lift_test_consistency")
    assert dim.status == TrustStatus.PASS, (
        f"lift_test_consistency expected PASS when prior agrees with data; "
        f"got {dim.status.value} ({dim.explanation!r})"
    )


def test_trust_card_weak_when_lift_test_contradicts_the_model(
    baseline_fit,
    calibrated_at_contradiction,
) -> None:
    """A precise lift-test far outside what the model finds without it
    should make ``lift_test_consistency`` weak, even though the calibrated
    fit follows the test closely."""
    from wanamaker.trust_card.card import TrustStatus
    from wanamaker.trust_card.compute import build_trust_card

    _, _, uncalibrated_high = _paid_search_roi(baseline_fit)
    if uncalibrated_high >= _CONTRADICTING_ROI / 2:
        pytest.fail("the 8.0 lift test no longer contradicts the uncalibrated model")
    [window] = calibrated_at_contradiction.summary.lift_test_windows
    assert window.roi_mean == pytest.approx(_CONTRADICTING_ROI, abs=0.2)

    lift_priors = _dated_lift_prior(mean_roi=_CONTRADICTING_ROI, sd_roi=0.05)
    card = build_trust_card(calibrated_at_contradiction.summary, lift_test_priors=lift_priors)

    dim = next(d for d in card.dimensions if d.name == "lift_test_consistency")
    assert dim.status == TrustStatus.WEAK, (
        f"lift_test_consistency expected WEAK when the lift test contradicts the model; "
        f"got {dim.status.value} ({dim.explanation!r})"
    )
