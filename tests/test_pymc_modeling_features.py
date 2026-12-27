"""End-to-end PyMC verification for modeling features and tensor equivalence.

Exercises real PyTensor math and PyMC model builds / fits for:
- Weibull CDF adstock tensor equivalence with ``wanamaker.transforms.adstock``
- Log-space Hill saturation tensor equivalence and overflow safety
- Control variable scaling on dollar-magnitude targets
- Spend-invariant channel prior-only handling (FR-3.2)
- Seasonality + linear trend with future-plan ``posterior_predictive``
- Holdout evaluation via ``HoldoutConfig`` (FR-5.4)
- Lift-test calibration in exact ROI units (FR-1.3, FR-3.3)
- Anchored ``pm.Mixture`` coefficient and LogNormal channel-parameter priors (FR-4.4)

Gated behind ``WANAMAKER_RUN_ENGINE_TESTS=1`` so the fast unit lane stays fast.
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pandas as pd
import pytest

from wanamaker.model.spec import (
    AnchoredPrior,
    ChannelSpec,
    HoldoutConfig,
    LiftPrior,
    LiftTestWindow,
    ModelSpec,
    SeasonalitySpec,
)
from wanamaker.transforms.adstock import geometric_adstock, weibull_adstock
from wanamaker.transforms.saturation import hill_saturation

pytestmark = pytest.mark.engine


def _require_engine_tests() -> None:
    if os.getenv("WANAMAKER_RUN_ENGINE_TESTS") != "1":
        pytest.skip("Set WANAMAKER_RUN_ENGINE_TESTS=1 to run engine tests.")
    pytest.importorskip("pymc")


def test_weibull_cdf_tensor_matches_canonical_transform() -> None:
    """PyTensor Weibull CDF adstock must match ``transforms.adstock.weibull_adstock``."""
    _require_engine_tests()
    import pytensor.tensor as pt

    from wanamaker.engine.pymc import _weibull_cdf_adstock_tensor

    spend = np.array([100.0, 0.0, 250.0, 50.0, 0.0, 400.0, 120.0], dtype=np.float64)
    shape, scale = 1.8, 2.7
    expected = weibull_adstock(spend, shape=shape, scale=scale, variant="cdf")
    actual = _weibull_cdf_adstock_tensor(
        pt,
        pt.as_tensor_variable(spend),
        pt.as_tensor_variable(shape, dtype="float64"),
        pt.as_tensor_variable(scale, dtype="float64"),
    ).eval()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("decay", [0.0, 1e-12, 0.3, 0.89, 0.999])
def test_geometric_tensor_matches_canonical_transform(decay: float) -> None:
    """PyTensor geometric adstock must match ``transforms.adstock.geometric_adstock``."""
    _require_engine_tests()
    import pytensor.tensor as pt

    from wanamaker.engine.pymc import _geometric_adstock_tensor

    spend = np.random.default_rng(7).gamma(2.0, 1000.0, size=156)
    spend[[3, 40, 41, 100]] = 0.0
    expected = geometric_adstock(spend, decay=decay)
    actual = _geometric_adstock_tensor(
        pt,
        pt.as_tensor_variable(spend),
        pt.as_tensor_variable(decay, dtype="float64"),
    ).eval()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)


def test_geometric_tensor_gradient_matches_finite_differences() -> None:
    """The decay gradient is finite at ``decay == 0`` and matches finite differences."""
    _require_engine_tests()
    import pytensor
    import pytensor.tensor as pt

    from wanamaker.engine.pymc import _geometric_adstock_tensor

    rng = np.random.default_rng(11)
    spend = rng.gamma(2.0, 1000.0, size=60)
    weights = rng.standard_normal(60)
    decay = pt.dscalar("decay")
    loss = (_geometric_adstock_tensor(pt, pt.as_tensor_variable(spend), decay) * weights).sum()
    loss_fn = pytensor.function([decay], loss)
    grad_fn = pytensor.function([decay], pytensor.grad(loss, decay))

    assert np.isfinite(grad_fn(0.0))
    for value in (0.2, 0.7, 0.95):
        h = 1e-6
        numeric = (loss_fn(value + h) - loss_fn(value - h)) / (2 * h)
        np.testing.assert_allclose(grad_fn(value), numeric, rtol=1e-5)


def test_adstock_fallback_without_signal_module_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Older PyTensor without ``pytensor.tensor.signal`` gets identical adstock values."""
    _require_engine_tests()
    import sys

    import pytensor.tensor as pt

    from wanamaker.engine.pymc import _geometric_adstock_tensor, _weibull_cdf_adstock_tensor

    spend = np.random.default_rng(3).gamma(2.0, 1000.0, size=40)

    def both() -> tuple[np.ndarray, np.ndarray]:
        x = pt.as_tensor_variable(spend)
        geometric = _geometric_adstock_tensor(pt, x, pt.as_tensor_variable(0.8)).eval()
        weibull = _weibull_cdf_adstock_tensor(
            pt, x, pt.as_tensor_variable(1.8), pt.as_tensor_variable(2.7)
        ).eval()
        return geometric, weibull

    with_signal = both()
    monkeypatch.setitem(sys.modules, "pytensor.tensor.signal", None)
    without_signal = both()

    np.testing.assert_allclose(without_signal[0], with_signal[0], rtol=1e-12)
    np.testing.assert_allclose(without_signal[1], with_signal[1], rtol=1e-12)
    np.testing.assert_allclose(with_signal[0], geometric_adstock(spend, decay=0.8), rtol=1e-12)


def test_hill_saturation_tensor_matches_canonical_and_handles_large_values() -> None:
    """Log-space Hill tensor must match canonical transform and avoid float64 overflow."""
    _require_engine_tests()
    import pytensor.tensor as pt

    from wanamaker.engine.pymc import _hill_saturation_tensor

    spend = np.array([0.0, 100.0, 1000.0, 1e6, 1e9], dtype=np.float64)
    ec50, slope = 1e6, 6.0
    expected = hill_saturation(spend, ec50=ec50, slope=slope)
    actual = _hill_saturation_tensor(
        pt,
        pt.as_tensor_variable(spend),
        pt.as_tensor_variable(ec50, dtype="float64"),
        pt.as_tensor_variable(slope, dtype="float64"),
    ).eval()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    assert np.all(np.isfinite(actual))


def test_pymc_fit_with_weibull_seasonality_holdout_invariant_and_calibration() -> None:
    """End-to-end fit exercising all fixed PyMC modeling paths together."""
    _require_engine_tests()
    from wanamaker.engine.pymc import PyMCEngine

    rng = np.random.default_rng(20260530)
    n_weeks = 40
    weeks = pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=np.float64)
    search = rng.uniform(800.0, 1600.0, size=n_weeks)
    tv = rng.uniform(2000.0, 5000.0, size=n_weeks)
    flat_display = np.full(n_weeks, 500.0)
    promo = (rng.random(size=n_weeks) > 0.75).astype(float)
    revenue = (
        50000.0
        + 100.0 * t
        + 4000.0 * np.sin(2.0 * np.pi * t / 52.0)
        + 2.0 * search
        + 0.8 * tv
        + 0.5 * flat_display
        + 8000.0 * promo
        + rng.normal(0.0, 1000.0, size=n_weeks)
    )
    df = pd.DataFrame(
        {
            "week": weeks,
            "revenue": revenue,
            "paid_search": search,
            "linear_tv": tv,
            "flat_display": flat_display,
            "promo": promo,
        }
    )

    spec = ModelSpec(
        channels=[
            ChannelSpec(name="paid_search", category="paid_search", adstock_family="geometric"),
            ChannelSpec(name="linear_tv", category="linear_tv", adstock_family="weibull"),
            ChannelSpec(name="flat_display", category="display_programmatic"),
        ],
        target_column="revenue",
        date_column="week",
        control_columns=["promo"],
        lift_test_priors={"paid_search": LiftPrior(mean_roi=2.0, sd_roi=0.15)},
        seasonality=SeasonalitySpec(fourier_order=1, period_weeks=52.0, include_trend=True),
        holdout_config=HoldoutConfig(
            start_date=str(weeks[-4].date()),
            end_date=str(weeks[-1].date()),
        ),
        anchor_priors={
            "channel.paid_search.coefficient": AnchoredPrior(mean=3500.0, sd=800.0, weight=0.3),
        },
        runtime_mode="quick",
    )

    engine = PyMCEngine()
    fit_result = engine.fit(spec, df, seed=42, runtime_mode="quick")
    summary = fit_result.summary

    param_map = {p.name: p for p in summary.parameters}
    contrib_map = {c.channel: c for c in summary.channel_contributions}

    # 1. Weibull channel sampled shape & scale (and derived half_life).
    assert "channel.linear_tv.weibull_shape" in param_map
    assert "channel.linear_tv.weibull_scale" in param_map
    assert "channel.linear_tv.half_life" in param_map

    # 2. Spend-invariant channel skipped saturation/adstock MCMC and flagged summary.
    assert contrib_map["flat_display"].spend_invariant is True
    assert "channel.flat_display.ec50" not in param_map
    assert "channel.flat_display.slope" not in param_map
    assert "channel.flat_display.coefficient" in param_map

    # 3. Control variable on $50k+ revenue is NOT crushed to ~0 by sigma=1.0.
    assert param_map["control.promo.coefficient"].mean > 1000.0

    # 4. Lift-test calibration operates in exact ROI units (near 2.0, not 0.001).
    assert 1.3 <= contrib_map["paid_search"].roi_mean <= 2.7

    #    The comparison fit without the lift test is recorded next to it, over
    #    the same channels, and isn't the calibrated fit under another name.
    comparison = summary.without_lift_tests
    assert comparison is not None
    assert comparison.convergence is not None
    assert comparison.lift_test_windows is None  # this prior has no dates
    uncalibrated = {c.channel: c for c in comparison.channel_contributions}
    assert uncalibrated.keys() == contrib_map.keys()
    assert uncalibrated["paid_search"].roi_mean != contrib_map["paid_search"].roi_mean

    # 5. Baseline trend term was sampled.
    assert "baseline.trend" in param_map
    #    Fourier coefficients are summarized one per term, with convergence
    #    figures, so they reach the export and the refresh diff (issue #155).
    assert "baseline.fourier.sin_1" in param_map
    assert "baseline.fourier.cos_1" in param_map
    assert param_map["baseline.fourier.sin_1"].r_hat is not None
    assert "baseline.fourier" not in param_map

    # 6. Holdout predictions cover the 4 held-out weeks; the in-sample
    #    predictive covers the full reporting window, the same dates the
    #    contributions are summed over.
    assert summary.holdout_predictive is not None
    assert summary.holdout_predictive.periods == df["week"].iloc[-4:].astype(str).tolist()
    assert len(summary.holdout_predictive.mean) == 4
    assert summary.in_sample_predictive is not None
    assert summary.in_sample_predictive.periods == df["week"].astype(str).tolist()
    np.testing.assert_allclose(
        summary.holdout_predictive.mean, summary.in_sample_predictive.mean[-4:], rtol=1e-12
    )
    assert summary.in_sample_predictive.draws is None

    # 7. Posterior predictive on a new future plan works with Weibull + seasonality + lift test.
    future = pd.DataFrame(
        {
            "week": pd.date_range("2024-10-14", periods=3, freq="W-MON"),
            "paid_search": [1100.0, 1200.0, 1300.0],
            "linear_tv": [3000.0, 3200.0, 3100.0],
            "flat_display": [500.0, 500.0, 500.0],
            "promo": [0.0, 1.0, 0.0],
        }
    )
    forecast = engine.posterior_predictive(fit_result.posterior, future, seed=99)
    assert len(forecast.mean) == 3
    assert all(np.isfinite(forecast.mean))


def _holdout_frame(n_weeks: int = 12) -> pd.DataFrame:
    """Weekly frame with one large campaign in week 5 and no spend afterwards."""
    weeks = pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")
    spend = np.zeros(n_weeks)
    spend[:6] = [200.0, 300.0, 250.0, 350.0, 280.0, 5000.0]
    return pd.DataFrame(
        {
            "week": weeks,
            "revenue": 1000.0 + np.arange(n_weeks, dtype=float),
            "tv": spend,
        }
    )


def _holdout_spec(**overrides: object) -> ModelSpec:
    fields: dict[str, object] = {
        "channels": [ChannelSpec(name="tv", category="linear_tv")],
        "target_column": "revenue",
        "date_column": "week",
    }
    fields.update(overrides)
    return ModelSpec(**fields)  # type: ignore[arg-type]


def _evaluate_at_fixed_values(
    model: object, outputs: list[object], values: dict[str, float]
) -> list[np.ndarray]:
    """Evaluate model graphs at fixed parameter values.

    ``replace_rvs_by_values`` swaps every random variable for its value
    variable, so the compiled function is deterministic in the parameters we
    pass (on the natural scale here; log-transformed values are converted).
    Parameters not named in ``values`` stay at the model's initial point.
    """
    import pytensor

    replaced = model.replace_rvs_by_values(outputs)  # type: ignore[attr-defined]
    fn = pytensor.function(
        model.value_vars,  # type: ignore[attr-defined]
        replaced,
        on_unused_input="ignore",
    )
    point = model.initial_point()  # type: ignore[attr-defined]
    for rv in model.free_RVs:  # type: ignore[attr-defined]
        if rv.name not in values:
            continue
        value_var = model.rvs_to_values[rv]  # type: ignore[attr-defined]
        transform = model.rvs_to_transforms.get(rv)  # type: ignore[attr-defined]
        if transform is None:
            point[value_var.name] = np.asarray(values[rv.name])
        else:
            assert type(transform).__name__ == "LogTransform", transform
            point[value_var.name] = np.log(values[rv.name])
    result = fn(*[point[v.name] for v in model.value_vars])  # type: ignore[attr-defined]
    return [np.asarray(r) for r in result]


# Worked example (FR-5.4, FR-1.3): eight weeks, interior holdout at weeks 3-4,
# uneven spend with an 800 campaign in the first holdout week.
#   spend    = [100, 0, 400, 800, 0, 200, 0, 0]          total 1500
#   geometric adstock, half-life 1 week -> decay 0.5:
#   adstock  = [100, 50, 425, 1012.5, 506.25, 453.125, 226.5625, 113.28125]
#   Hill with slope 1, EC50 400: S(x) = x / (x + 400); coefficient 10:
#   contrib  = 10 * adstock / (adstock + 400)
#            = [2, 10/9, 170/33, 810/113, 162/29, 1450/273, 7250/2005, ...]
#   sum      = 32.15129168527429
#   full-window ROI = 32.15129168527429 / 1500 = 0.021434194456849527
#   (a training-rows-only ROI would be 0.02770991885114602)
_WORKED_SPEND = [100.0, 0.0, 400.0, 800.0, 0.0, 200.0, 0.0, 0.0]
_WORKED_CONTRIBUTION = [
    2.0,
    10.0 / 9.0,
    170.0 / 33.0,
    810.0 / 113.0,
    162.0 / 29.0,
    1450.0 / 273.0,
    3.6159600997506236,
    2.207001522070015,
]
_WORKED_ROI = 0.021434194456849527
_WORKED_VALUES = {
    "channel__tv__half_life": 1.0,
    "channel__tv__ec50": 400.0,
    "channel__tv__slope": 1.0,
    "channel__tv__coefficient": 10.0,
}


def _worked_frame() -> pd.DataFrame:
    weeks = pd.date_range("2024-01-01", periods=8, freq="W-MON")
    return pd.DataFrame(
        {
            "week": weeks,
            "revenue": [1000.0, 1010.0, 1040.0, 1080.0, 1050.0, 1045.0, 1030.0, 1020.0],
            "tv": _WORKED_SPEND,
        }
    )


def _worked_spec() -> ModelSpec:
    weeks = _worked_frame()["week"]
    return _holdout_spec(
        lift_test_priors={"tv": LiftPrior(mean_roi=0.02, sd_roi=0.01)},
        holdout_config=HoldoutConfig(
            start_date=str(weeks.iloc[3].date()),
            end_date=str(weeks.iloc[4].date()),
        ),
    )


def test_holdout_keeps_carryover_and_withholds_only_targets() -> None:
    """FR-5.4: a holdout withholds target observations, not the spend timeline.

    Uses the worked example above at fixed parameter values. Holdout week 4
    has zero spend but carries 0.5 * 1012.5 = 506.25 of adstock from the
    week-3 campaign, so its contribution is exactly 10 * 506.25 / 906.25 =
    162/29. Training week 5 (first after the holdout) includes carryover from
    holdout-week spend: 10 * 453.125 / 853.125 = 1450/273.
    """
    _require_engine_tests()
    import pymc as pm

    from wanamaker.engine.pymc import PyMCEngine, _observed_mask

    df = _worked_frame()
    spec = _worked_spec()
    mask = _observed_mask(df, "week", spec.holdout_config)
    assert mask.tolist() == [True, True, True, False, False, True, True, True]

    engine = PyMCEngine()
    model, *_ = engine._build_model(pm, spec, df, "revenue", "week", observed_mask=mask)

    # Spend covers the whole timeline; the likelihood covers training rows only.
    assert model["data__channel__tv"].get_value().tolist() == _WORKED_SPEND
    assert model["data__obs_index"].get_value().tolist() == [0, 1, 2, 5, 6, 7]
    assert len(model["data__target"].get_value()) == 6

    [contribution] = _evaluate_at_fixed_values(model, [model["contribution__tv"]], _WORKED_VALUES)
    np.testing.assert_allclose(contribution, _WORKED_CONTRIBUTION, rtol=1e-12)
    assert contribution[4] == pytest.approx(162.0 / 29.0, rel=1e-12)
    assert contribution[5] == pytest.approx(1450.0 / 273.0, rel=1e-12)

    # Holdout targets do not enter the likelihood.
    altered = df.copy()
    altered.loc[3:4, "revenue"] = 1.0e6
    altered_model, *_ = engine._build_model(
        pm, spec, altered, "revenue", "week", observed_mask=mask
    )
    point = model.initial_point()
    assert altered_model.compile_logp()(point) == pytest.approx(
        model.compile_logp()(point), rel=1e-12
    )


def test_interior_holdout_roi_and_calibration_use_the_full_window() -> None:
    """FR-1.3 / FR-5.4: ROI and the lift-test calibration input share one window.

    Both are sum(contribution) / sum(spend) over all eight weeks of the worked
    example, holdout weeks included: 32.15129168527429 / 1500.
    """
    _require_engine_tests()
    import arviz as az
    import pymc as pm
    import xarray as xr

    from wanamaker.engine.pymc import (
        PyMCEngine,
        _channel_contribution_summaries,
        _observed_mask,
    )

    df = _worked_frame()
    spec = _worked_spec()
    mask = _observed_mask(df, "week", spec.holdout_config)
    model, *_ = PyMCEngine()._build_model(pm, spec, df, "revenue", "week", observed_mask=mask)

    # Calibration input: the mean of the lift-test observation is the
    # model-implied ROI.
    lift_rv = model["lift_test__tv"]
    implied_roi_graph = lift_rv.owner.op.dist_params(lift_rv.owner)[0]
    [implied_roi] = _evaluate_at_fixed_values(model, [implied_roi_graph], _WORKED_VALUES)
    assert float(implied_roi) == pytest.approx(_WORKED_ROI, rel=1e-12)

    # Reported aggregate ROI from the same contribution path.
    draws = np.tile(np.asarray(_WORKED_CONTRIBUTION), (1, 2, 1))  # (chain, draw, time)
    posterior = xr.Dataset({"contribution__tv": (("chain", "draw", "time"), draws)})
    [summary] = _channel_contribution_summaries(posterior, spec, df, az, observed_mask=mask)
    assert summary.mean_contribution == pytest.approx(32.15129168527429, rel=1e-12)
    assert summary.roi_mean == pytest.approx(_WORKED_ROI, rel=1e-12)

    # Extrapolation bounds come only from rows whose targets entered the fit.
    # The 800 campaign sits in holdout week 3, so 800 is not "supported" spend:
    # training spend is [100, 0, 400, 200, 0, 0].
    assert summary.observed_spend_min == 0.0
    assert summary.observed_spend_max == 400.0


def test_comparison_model_sees_neither_lift_tests_nor_anchoring() -> None:
    """FR-5.4: the comparison fit must not learn about a test by any route.

    Anchor priors come from an earlier run's posterior, which may have been
    calibrated to the same test, so they are dropped with the tests. The
    comparison model must match a plain model in every term of its density,
    and still record the ROI that each dated test is compared with.
    """
    _require_engine_tests()
    import pymc as pm

    from wanamaker.engine.pymc import PyMCEngine, _observed_mask

    df = _worked_frame()
    plain_spec = dataclasses.replace(_worked_spec(), lift_test_priors={})
    window = LiftTestWindow("2024-01-15", "2024-01-28", mean_roi=0.01, sd_roi=0.005)
    full_spec = dataclasses.replace(
        plain_spec,
        lift_test_priors={"tv": LiftPrior(mean_roi=0.01, sd_roi=0.005, windows=(window,))},
        anchor_priors={
            f"channel.tv.{name}": AnchoredPrior(mean=3.0, sd=0.1, weight=0.5)
            for name in ("coefficient", "half_life", "ec50", "slope")
        },
    )
    mask = _observed_mask(df, "week", plain_spec.holdout_config)

    def build(spec, **kwargs):
        model, *_ = PyMCEngine()._build_model(
            pm, spec, df, "revenue", "week", observed_mask=mask, **kwargs
        )
        return model

    plain = build(plain_spec)
    comparison = build(full_spec, without_lift_tests=True)
    calibrated = build(full_spec)

    assert "lift_test__tv__0" in calibrated.named_vars
    assert "lift_test__tv__0" not in comparison.named_vars
    assert "lift_window_roi__tv__0" in comparison.named_vars

    point = {name: value + 0.3 for name, value in plain.initial_point().items()}
    expected = plain.compile_logp()(point)
    np.testing.assert_allclose(comparison.compile_logp()(point), expected, rtol=1e-12)
    # The anchoring was real: with the lift tests removed but the anchors
    # kept, the density differs from the plain model's at the same point.
    # (Anchored and unanchored coefficients share the log transform, #150, so
    # their value variables have the same names.)
    anchored_only = build(dataclasses.replace(full_spec, lift_test_priors={}))
    assert anchored_only.initial_point().keys() == plain.initial_point().keys()
    assert not np.isclose(anchored_only.compile_logp()(point), expected, rtol=1e-6)
    assert "lift_test__tv__0" in calibrated.named_vars


def test_dated_lift_tests_calibrate_the_roi_over_their_own_weeks() -> None:
    """FR-1.3: each dated lift test observes the return on its own weeks' spend.

    Worked example weeks start Mondays from 2024-01-01. Test A runs
    2024-01-15..2024-01-28, the weeks of 15 and 22 Jan (rows 2 and 3, spend
    400 + 800); test B runs 2024-02-05..2024-02-18, rows 5 and 6 (spend 200).

    Decay is 0.5, so without test A's spend the adstock left from week 0 is
    25 and 12.5, contributing 10*25/425 = 10/17 and 10*12.5/412.5 = 10/33.
    Without test B's spend, 253.125 and 126.5625 are left over from earlier
    weeks, contributing 810/209 and 810/337. Those amounts are not the
    tests' doing and come off the modelled contribution:
    A = (170/33 + 810/113 - 10/17 - 10/33) / 1200
    B = (1450/273 + 3.6159600997506236 - 810/209 - 810/337) / 200
    """
    _require_engine_tests()
    import arviz as az
    import pymc as pm
    import xarray as xr

    from wanamaker.engine.pymc import PyMCEngine, _lift_test_window_summaries, _observed_mask

    roi_a = (170.0 / 33.0 + 810.0 / 113.0 - 10.0 / 17.0 - 10.0 / 33.0) / 1200.0
    roi_b = (1450.0 / 273.0 + 3.6159600997506236 - 810.0 / 209.0 - 810.0 / 337.0) / 200.0
    windows = (
        LiftTestWindow("2024-01-15", "2024-01-28", mean_roi=0.01, sd_roi=0.005),
        LiftTestWindow("2024-02-05", "2024-02-18", mean_roi=0.04, sd_roi=0.01),
    )
    df = _worked_frame()
    spec = dataclasses.replace(
        _worked_spec(),
        lift_test_priors={"tv": LiftPrior(mean_roi=0.02, sd_roi=0.01, windows=windows)},
    )
    mask = _observed_mask(df, "week", spec.holdout_config)
    model, *_ = PyMCEngine()._build_model(pm, spec, df, "revenue", "week", observed_mask=mask)

    assert "lift_test__tv" not in model.named_vars
    for name, expected, window in (
        ("lift_test__tv__0", roi_a, windows[0]),
        ("lift_test__tv__1", roi_b, windows[1]),
    ):
        rv = model[name]
        implied_graph, sigma_graph = rv.owner.op.dist_params(rv.owner)[:2]
        [implied, sigma] = _evaluate_at_fixed_values(
            model, [implied_graph, sigma_graph], _WORKED_VALUES
        )
        assert float(implied) == pytest.approx(expected, rel=1e-12)
        assert float(sigma) == pytest.approx(window.sd_roi, rel=1e-12)

    # The summary reports the calibrated quantity itself, from its draws.
    saved = _evaluate_at_fixed_values(
        model, [model["lift_window_roi__tv__0"], model["lift_window_roi__tv__1"]], _WORKED_VALUES
    )
    posterior = xr.Dataset(
        {
            f"lift_window_roi__tv__{i}": (("chain", "draw"), np.full((1, 2), float(value)))
            for i, value in enumerate(saved)
        }
    )
    rows = _lift_test_window_summaries(posterior, spec, df, "week", az)
    assert [(r.test_start, r.n_periods, r.spend) for r in rows] == [
        ("2024-01-15", 2, 1200.0),
        ("2024-02-05", 2, 200.0),
    ]
    assert rows[0].roi_mean == pytest.approx(roi_a, rel=1e-12)
    assert rows[1].roi_mean == pytest.approx(roi_b, rel=1e-12)
    assert rows[1].lift_roi_mean == 0.04


def test_intercept_only_model_with_holdout_broadcasts_scalar_mean(tmp_path: object) -> None:
    """An empty channel list leaves a scalar mean; it must still index cleanly.

    Runs through prediction as well: an intercept-only posterior has no
    time-dimensioned variables, so the in-sample path must take the window
    length from the fitted run rather than from the posterior's sizes.
    """
    _require_engine_tests()
    from pathlib import Path

    import arviz as az
    import pymc as pm

    from wanamaker.engine.pymc import PyMCEngine, _observed_mask

    df = _worked_frame()
    spec = _holdout_spec(channels=[], holdout_config=_worked_spec().holdout_config)
    mask = _observed_mask(df, "week", spec.holdout_config)
    model, *_ = PyMCEngine()._build_model(pm, spec, df, "revenue", "week", observed_mask=mask)

    target_rv = model["target"]
    mu_graph = target_rv.owner.op.dist_params(target_rv.owner)[0]
    [mu] = _evaluate_at_fixed_values(model, [mu_graph], {"intercept": 1030.0})
    assert mu.tolist() == [1030.0] * 6

    altered = df.copy()
    altered.loc[3:4, "revenue"] = 1.0e6
    altered_model, *_ = PyMCEngine()._build_model(
        pm, spec, altered, "revenue", "week", observed_mask=mask
    )
    point = model.initial_point()
    assert altered_model.compile_logp()(point) == pytest.approx(
        model.compile_logp()(point), rel=1e-12
    )

    # Prediction from a saved intercept-only posterior (intercept 1030,
    # negligible noise): in-sample covers all 8 weeks, holdout included.
    observed = mask.nonzero()[0]
    idata = az.from_dict(
        posterior={"intercept": np.full((1, 4), 1030.0), "sigma": np.full((1, 4), 1e-6)},
        constant_data={
            "data__obs_index": observed,
            "data__target": df["revenue"].to_numpy()[observed],
        },
    )
    run_dir = Path(str(tmp_path))
    idata.to_netcdf(run_dir / "posterior.nc")
    engine = PyMCEngine()
    posterior = engine.load_posterior(run_dir, spec, df)

    in_sample = engine.posterior_predictive(posterior, None, seed=1)
    assert in_sample.periods == df["week"].astype(str).tolist()
    np.testing.assert_allclose(in_sample.mean, [1030.0] * 8, rtol=1e-6)

    plan = pd.DataFrame({"week": pd.date_range("2024-02-26", periods=3, freq="W-MON")})
    forecast = engine.posterior_predictive(posterior, plan, seed=2)
    np.testing.assert_allclose(forecast.mean, [1030.0] * 3, rtol=1e-6)


def test_level_parameterization_leaves_the_joint_density_unchanged() -> None:
    """Sampling the level instead of the intercept must not change the model.

    ``baseline__level = intercept + M``, with ``M`` the training-row mean of
    total media contribution, is a shift by a function of the other
    parameters (unit Jacobian). So the log density of the fitted graph at
    ``(theta, level)`` has to equal that of the intercept graph at
    ``(theta, level - M(theta))``, at any point. Checked on the worked
    example, which has a holdout (the mean is over training rows only) and a
    lift test, at the initial point and at perturbed points.
    """
    _require_engine_tests()
    import pymc as pm
    import pytensor

    from wanamaker.engine.pymc import PyMCEngine, _observed_mask

    df = _worked_frame()
    spec = _worked_spec()
    mask = _observed_mask(df, "week", spec.holdout_config)
    build = PyMCEngine()._build_model
    level_model, *_ = build(pm, spec, df, "revenue", "week", observed_mask=mask)
    direct_model, *_ = build(
        pm, spec, df, "revenue", "week", observed_mask=mask, sample_level=False
    )
    assert "baseline__level" in {rv.name for rv in level_model.free_RVs}
    assert "intercept" in {d.name for d in level_model.deterministics}
    assert "intercept" in {rv.name for rv in direct_model.free_RVs}

    level_logp = level_model.compile_logp()
    direct_logp = direct_model.compile_logp()
    derived = pytensor.function(
        level_model.value_vars,
        level_model.replace_rvs_by_values(
            [level_model["intercept"], level_model["contribution__tv"]]
        ),
        on_unused_input="ignore",
    )
    rng = np.random.default_rng(0)
    base = level_model.initial_point()
    for scale in (0.0, 0.3, 1.0):
        point = {
            name: value + scale * rng.normal(size=np.shape(value)) for name, value in base.items()
        }
        point["baseline__level"] = np.asarray(1030.0 + 40.0 * scale * rng.normal())
        intercept, media = derived(*(point[v.name] for v in level_model.value_vars))
        intercept = float(intercept)
        training_mean = float(np.asarray(media)[mask].mean())
        assert intercept == pytest.approx(float(point["baseline__level"]) - training_mean)
        direct_point = {k: v for k, v in point.items() if k != "baseline__level"}
        direct_point["intercept"] = np.asarray(intercept)
        assert float(level_logp(point)) == pytest.approx(
            float(direct_logp(direct_point)), rel=1e-10
        )


def test_load_posterior_rejects_posterior_from_a_different_graph(tmp_path: object) -> None:
    """A saved geometric posterior must not be paired with a Weibull graph.

    Otherwise PyMC would draw the Weibull shape/scale from their priors during
    prediction and the run's forecasts would silently change.
    """
    _require_engine_tests()
    from pathlib import Path

    import arviz as az

    from wanamaker.engine.pymc import IncompatiblePosteriorError, PyMCEngine

    df = _holdout_frame()
    n = len(df)
    draws = np.ones((1, 4))
    geometric_posterior = {
        "intercept": draws,
        "channel__tv__half_life": draws,
        "channel__tv__decay": draws * 0.5,
        "channel__tv__ec50": draws * 300.0,
        "channel__tv__slope": draws,
        "channel__tv__coefficient": draws,
        "sigma": draws,
        "contribution__tv": np.ones((1, 4, n)),
    }
    idata = az.from_dict(posterior=geometric_posterior, dims={"contribution__tv": ["time"]})
    run_dir = Path(str(tmp_path))
    idata.to_netcdf(run_dir / "posterior.nc")

    weibull_spec = _holdout_spec(
        channels=[ChannelSpec(name="tv", category="linear_tv", adstock_family="weibull")]
    )
    with pytest.raises(IncompatiblePosteriorError, match="weibull_shape.*Re-run 'wanamaker fit'"):
        PyMCEngine().load_posterior(run_dir, weibull_spec, df)

    # The same posterior loads cleanly against the matching geometric graph.
    posterior = PyMCEngine().load_posterior(run_dir, _holdout_spec(), df)
    assert posterior.raw.model is not None


# ---------------------------------------------------------------------------
# Forecast carryover from the fitted history (worked example)
# ---------------------------------------------------------------------------
#
# One channel, half-life 1 week (decay 0.5), EC50 50, slope 1, coefficient 300,
# intercept 1000, and sigma ~0 so predictions equal the mean.
# Fitted spend [20, 0, 40, 0, 10, 100] gives geometric adstock
#   20, 10, 45, 22.5, 21.25, 110.625.
# A zero-spend plan that starts the week after the fitted data sees adstock
#   0.5 * 110.625 = 55.3125, then 27.65625,
# so Hill(x) = x / (x + 50) is 177/337 and 177/497. Without the history the
# plan's adstock (and contribution) would be zero.

_CARRY_SPEND = [20.0, 0.0, 40.0, 0.0, 10.0, 100.0]


def _carryover_posterior(
    tmp_path: object,
    *,
    adstock_family: str = "geometric",
    freq: str = "W-MON",
    level: float | None = None,
    half_life_weeks: float = 1.0,
):
    from pathlib import Path

    import arviz as az

    from wanamaker.engine.pymc import PyMCEngine

    weeks = pd.date_range("2024-01-01", periods=len(_CARRY_SPEND), freq=freq)
    # Target values only set prior scales here; predictions come from the
    # fixed posterior values below.
    revenue = 1000.0 + 10.0 * np.arange(len(_CARRY_SPEND))
    df = pd.DataFrame({"week": weeks, "revenue": revenue, "tv": _CARRY_SPEND})
    spec = ModelSpec(
        channels=[ChannelSpec(name="tv", category="linear_tv", adstock_family=adstock_family)],
        target_column="revenue",
        date_column="week",
        runtime_mode="quick",
    )
    draws = np.ones((1, 4))
    posterior = {
        "intercept": draws * 1000.0,
        "sigma": draws * 1e-6,
        "channel__tv__ec50": draws * 50.0,
        "channel__tv__slope": draws,
        "channel__tv__coefficient": draws * 300.0,
    }
    if adstock_family == "weibull":
        posterior["channel__tv__weibull_shape"] = draws * 1.5
        posterior["channel__tv__weibull_scale"] = draws * 2.0
    else:
        posterior["channel__tv__half_life"] = draws * half_life_weeks
    if level is not None:
        posterior["baseline__level"] = draws * level
    n = len(df)
    idata = az.from_dict(
        posterior=posterior,
        constant_data={
            "data__channel__tv": np.asarray(_CARRY_SPEND),
            "data__obs_index": np.arange(n),
            "data__target": df["revenue"].to_numpy(),
        },
    )
    run_dir = Path(str(tmp_path))
    idata.to_netcdf(run_dir / "posterior.nc")
    engine = PyMCEngine()
    return engine, engine.load_posterior(run_dir, spec, df), weeks


def test_forecast_uses_the_saved_intercept_not_the_level(tmp_path: object) -> None:
    """A run fit with the level parameterization forecasts from its intercept.

    The saved ``baseline__level`` is the sampler's coordinate only. A forecast
    must read each draw's saved ``intercept`` and never rebuild it from the
    plan's spend, so a deliberately wrong level changes nothing: far beyond
    the fitted data with no spend, the forecast is the intercept (1000).
    """
    _require_engine_tests()
    engine, posterior, weeks = _carryover_posterior(tmp_path, level=5000.0)
    plan = pd.DataFrame(
        {
            "week": pd.date_range(weeks[-1] + pd.Timedelta(weeks=60), periods=2, freq="W-MON"),
            "tv": 0.0,
        }
    )
    forecast = engine.posterior_predictive(posterior, plan, seed=2)
    np.testing.assert_allclose(forecast.mean, [1000.0, 1000.0], rtol=1e-6)


def test_forecast_carries_adstock_from_fitted_history(tmp_path: object) -> None:
    _require_engine_tests()
    engine, posterior, weeks = _carryover_posterior(tmp_path)
    last = weeks[-1]

    # Plan starts the week after the fitted data.
    plan = pd.DataFrame(
        {"week": pd.date_range(last + pd.Timedelta(days=7), periods=2, freq="W-MON"), "tv": 0.0}
    )
    forecast = engine.posterior_predictive(posterior, plan, seed=1)
    np.testing.assert_allclose(
        forecast.mean, [1000.0 + 300.0 * 177 / 337, 1000.0 + 300.0 * 177 / 497], rtol=1e-6
    )
    assert forecast.periods == plan["week"].astype(str).tolist()

    # Plan starts three weeks later: the two unseen weeks get zero spend, so
    # adstock is 110.625 * 0.5**3 = 13.828125 and Hill is 177/817.
    gap_plan = pd.DataFrame({"week": [last + pd.Timedelta(days=21)], "tv": [0.0]})
    gap = engine.posterior_predictive(posterior, gap_plan, seed=1)
    np.testing.assert_allclose(gap.mean, [1000.0 + 300.0 * 177 / 817], rtol=1e-6)

    # Plan dated inside the fitted window (a counterfactual for week 6):
    # only weeks 1-5 precede it, so adstock is 0.5 * 21.25 = 10.625 -> 17/97.
    inside = pd.DataFrame({"week": [weeks[5]], "tv": [0.0]})
    counterfactual = engine.posterior_predictive(posterior, inside, seed=1)
    np.testing.assert_allclose(counterfactual.mean, [1000.0 + 300.0 * 17 / 97], rtol=1e-6)

    # Undated plans continue straight after the fitted data.
    undated = engine.posterior_predictive(posterior, pd.DataFrame({"tv": [0.0, 0.0]}), seed=1)
    np.testing.assert_allclose(undated.mean, forecast.mean, rtol=1e-9)


def test_monthly_forecast_carries_adstock_from_fitted_history(tmp_path: object) -> None:
    """The worked example with monthly rows: carryover decays once per month.

    Half-lives are in weeks (issue #153). Setting the half-life to the length
    of one monthly row, in weeks, halves the carryover each row, so the
    numbers are those of the weekly case: a plan for the very next month gets
    177/337 and 177/497, and a plan three months later, with two empty months
    first, gets 177/817.
    """
    _require_engine_tests()
    from wanamaker.data.dates import average_interval

    months = pd.date_range("2024-01-01", periods=len(_CARRY_SPEND), freq="MS")
    weeks_per_month = average_interval(pd.Series(months)) / pd.Timedelta(days=7)
    engine, posterior, months = _carryover_posterior(
        tmp_path, freq="MS", half_life_weeks=weeks_per_month
    )
    following = pd.date_range(months[-1], periods=4, freq="MS")[1:]

    plan = pd.DataFrame({"week": following[:2], "tv": 0.0})
    forecast = engine.posterior_predictive(posterior, plan, seed=1)
    np.testing.assert_allclose(
        forecast.mean, [1000.0 + 300.0 * 177 / 337, 1000.0 + 300.0 * 177 / 497], rtol=1e-6
    )

    gap_plan = pd.DataFrame({"week": [following[2]], "tv": [0.0]})
    gap = engine.posterior_predictive(posterior, gap_plan, seed=1)
    np.testing.assert_allclose(gap.mean, [1000.0 + 300.0 * 177 / 817], rtol=1e-6)


def test_weibull_forecast_carries_adstock_from_fitted_history(tmp_path: object) -> None:
    _require_engine_tests()
    engine, posterior, weeks = _carryover_posterior(tmp_path, adstock_family="weibull")
    plan_spend = [0.0, 30.0, 0.0]
    plan = pd.DataFrame(
        {
            "week": pd.date_range(weeks[-1] + pd.Timedelta(days=7), periods=3, freq="W-MON"),
            "tv": plan_spend,
        }
    )
    forecast = engine.posterior_predictive(posterior, plan, seed=1)

    full = weibull_adstock(
        np.asarray(_CARRY_SPEND + plan_spend), shape=1.5, scale=2.0, variant="cdf"
    )
    expected = 1000.0 + 300.0 * hill_saturation(full[-3:], ec50=50.0, slope=1.0)
    np.testing.assert_allclose(forecast.mean, expected, rtol=1e-6)
    # Carryover is material here: the first plan week has zero spend.
    assert expected[0] > 1000.0 + 1.0


def test_anchored_lognormal_prior_has_exact_mixture_density() -> None:
    """FR-4.4: the anchored prior's density is (1-w)·p_default + w·p_previous.

    Worked example at w=0.3, default LogNormal(log 6, 0.5), previous
    posterior mean 4 / sd 0.4. Averaging the lognormal parameters instead
    would give a different density at every point checked.
    """
    _require_engine_tests()
    import math

    import pymc as pm
    from scipy.stats import lognorm

    from wanamaker.engine.pymc import _lognormal_params_from_moments, _lognormal_prior

    w, mu_d, sig_d = 0.3, math.log(6.0), 0.5
    mu_p, sig_p = _lognormal_params_from_moments(4.0, 0.4)
    with pm.Model() as model:
        _lognormal_prior(pm, "half_life", mu_d, sig_d, AnchoredPrior(mean=4.0, sd=0.4, weight=w))
    xs = np.array([2.0, 4.0, 6.0, 12.0])
    logp = pm.logp(model["half_life"], xs).eval()
    expected = np.log(
        (1 - w) * lognorm.pdf(xs, s=sig_d, scale=math.exp(mu_d))
        + w * lognorm.pdf(xs, s=sig_p, scale=math.exp(mu_p))
    )
    np.testing.assert_allclose(logp, expected, rtol=1e-9)
    # The sampler works on log(half_life): both components share PyMC's log transform.
    assert model.rvs_to_transforms[model["half_life"]] is not None


def test_anchored_coefficient_prior_has_exact_mixture_density() -> None:
    """FR-4.4 / #150: the coefficient anchor is (1-w)·HalfNormal + w·LogNormal.

    Worked example at w=0.3, default HalfNormal(250), previous posterior mean
    100 / sd 100. The LogNormal component has exactly that mean and sd; the
    old TruncatedNormal(100, 100, lower=0) had mean 128.8 and sd 79.4.
    """
    _require_engine_tests()
    import math

    import pymc as pm
    from scipy.stats import halfnorm, lognorm

    from wanamaker.engine.pymc import _coefficient_prior, _lognormal_params_from_moments

    w = 0.3
    mu_p, sig_p = _lognormal_params_from_moments(100.0, 100.0)
    with pm.Model() as model:
        _coefficient_prior(
            pm, "coef", AnchoredPrior(mean=100.0, sd=100.0, weight=w), default_sigma=250.0
        )
    xs = np.array([1.0, 50.0, 100.0, 400.0])
    logp = pm.logp(model["coef"], xs).eval()
    expected = np.log(
        (1 - w) * halfnorm.pdf(xs, scale=250.0) + w * lognorm.pdf(xs, s=sig_p, scale=math.exp(mu_p))
    )
    # PyMC's HalfNormal normalising constant differs from scipy's by a fixed
    # ~9e-8 in log space; everything else agrees to float64 rounding.
    np.testing.assert_allclose(logp, expected, rtol=0, atol=2e-7)
    # Both components use the log transform, so NUTS samples log(coefficient).
    assert type(model.rvs_to_transforms[model["coef"]]).__name__ == "LogTransform"


@pytest.mark.parametrize("family", ["geometric", "weibull"])
def test_lift_test_roi_leaves_out_carryover_from_earlier_spend(family: str) -> None:
    """Spend of 1000 the week before a 100-spend test isn't credited to the test.

    The response is linear in practice (slope 1, EC50 = coefficient = 1e12).
    With geometric decay 0.5 the test week holds 600 of adstocked spend, 500
    of it carried over, so the test's ROI is 100/100 = 1, not 600/100 = 6.
    Both families weight the current week's own spend by 1, so Weibull gives
    the same answer.
    """
    _require_engine_tests()
    import pymc as pm

    from wanamaker.engine.pymc import PyMCEngine

    df = pd.DataFrame(
        {
            "week": pd.date_range("2024-01-01", periods=4, freq="W-MON"),
            "revenue": [1000.0, 1010.0, 1040.0, 1080.0],
            "tv": [1000.0, 100.0, 300.0, 0.0],
        }
    )
    window = LiftTestWindow("2024-01-08", "2024-01-14", mean_roi=1.0, sd_roi=0.1)
    spec = dataclasses.replace(
        _worked_spec(),
        channels=[ChannelSpec("tv", "linear_tv", adstock_family=family)],
        holdout_config=None,
        lift_test_priors={"tv": LiftPrior(mean_roi=1.0, sd_roi=0.1, windows=(window,))},
    )
    model, *_ = PyMCEngine()._build_model(pm, spec, df, "revenue", "week")
    carryover = (
        {"channel__tv__half_life": 1.0}
        if family == "geometric"
        else {"channel__tv__weibull_shape": 2.0, "channel__tv__weibull_scale": 3.0}
    )
    values = {
        **carryover,
        "channel__tv__ec50": 1e12,
        "channel__tv__slope": 1.0,
        "channel__tv__coefficient": 1e12,
    }
    [implied] = _evaluate_at_fixed_values(model, [model["lift_window_roi__tv__0"]], values)
    assert float(implied) == pytest.approx(1.0, rel=1e-6)


def test_channel_response_scales_plan_spend_and_keeps_carryover(tmp_path: object) -> None:
    """Suggested plans (#112): contribution over a plan at scaled spend.

    Fitted history ends with adstock 110.625 (decay 0.5), Hill has slope 1 and
    EC50 50, the coefficient is 300. The plan spends [100, 0]. At multiple m:
      week 1 adstock = 55.3125 + 100 m;  week 2 adstock = half of that.
    Only the plan's spend is scaled; carryover from the history is not.
    """
    _require_engine_tests()
    engine, posterior, weeks = _carryover_posterior(tmp_path)
    plan = pd.DataFrame(
        {
            "week": pd.date_range(weeks[-1] + pd.Timedelta(days=7), periods=2, freq="W-MON"),
            "tv": [100.0, 0.0],
        }
    )
    multipliers = [0.0, 0.5, 1.0, 2.0]

    response = engine.channel_response(posterior, plan, multipliers, seed=1)

    def hill(x: float) -> float:
        return x / (x + 50.0)

    expected = [
        300.0 * (hill(55.3125 + 100.0 * m) + hill((55.3125 + 100.0 * m) / 2)) for m in multipliers
    ]
    assert response["tv"].shape == (4, 4)  # multipliers x draws
    np.testing.assert_allclose(response["tv"].mean(axis=1), expected, rtol=1e-6)

    # At multiple 1 it is the forecast's media part: forecast minus the intercept.
    forecast = engine.posterior_predictive(posterior, plan, seed=1)
    np.testing.assert_allclose(sum(forecast.mean) - 2000.0, expected[2], rtol=1e-6)

    with pytest.raises(ValueError, match="must not be negative"):
        engine.channel_response(posterior, plan, [-0.1], seed=1)


def test_scaled_totals_match_the_canonical_transforms() -> None:
    """Marginal ROI inputs (#108): the model's contribution at scaled spend.

    Worked example above (half-life 1 week, EC50 400, slope 1, coefficient 10).
    Each scaled total must equal the canonical adstock and Hill transforms
    applied to the scaled spend, so marginal ROI is a property of the same
    curve the fit uses.
    """
    _require_engine_tests()
    import pymc as pm

    from wanamaker.engine.pymc import (
        _SCALED_SPEND_MULTIPLIERS,
        _SCALED_TOTAL_PREFIX,
        PyMCEngine,
        _observed_mask,
    )
    from wanamaker.model.marginal import SPEND_STEP, marginal_roi
    from wanamaker.transforms.adstock import geometric_adstock
    from wanamaker.transforms.saturation import hill_saturation

    df = _worked_frame()
    spec = _worked_spec()
    mask = _observed_mask(df, "week", spec.holdout_config)
    model, *_ = PyMCEngine()._build_model(pm, spec, df, "revenue", "week", observed_mask=mask)

    graphs = [
        model[f"{_SCALED_TOTAL_PREFIX}tv__{index}"]
        for index in range(len(_SCALED_SPEND_MULTIPLIERS))
    ]
    totals = _evaluate_at_fixed_values(model, graphs, _WORKED_VALUES)

    spend = np.asarray(_WORKED_SPEND)
    for multiplier, total in zip(_SCALED_SPEND_MULTIPLIERS, totals, strict=True):
        expected = 10.0 * np.sum(
            hill_saturation(geometric_adstock(spend * multiplier, 0.5), ec50=400.0, slope=1.0)
        )
        assert float(total) == pytest.approx(expected, rel=1e-10)

    # The 1 % step gives a marginal ROI below the average ROI (slope 1 is concave).
    base = float(np.sum(_WORKED_CONTRIBUTION))
    [mroi] = marginal_roi(np.array([base]), np.array([float(totals[-1])]), float(spend.sum()))
    assert _SCALED_SPEND_MULTIPLIERS[-1] == 1.0 + SPEND_STEP
    assert 0.0 < mroi < _WORKED_ROI


def test_one_week_half_life_on_monthly_rows_decays_faster_than_half_per_row(
    tmp_path: object,
) -> None:
    """Issue #153: a 1-week half-life is not a 1-month half-life on monthly rows.

    With rows about 4.3 weeks long the per-row decay is ``0.5 ** 4.3``, about
    0.05, so almost nothing of the fitted spend carries into the next month:
    the forecast sits close to the intercept (1000), far below the 1157.6 a
    decay of 0.5 per row would give.
    """
    _require_engine_tests()
    from wanamaker.data.dates import average_interval

    engine, posterior, months = _carryover_posterior(tmp_path, freq="MS")
    weeks_per_month = average_interval(pd.Series(months)) / pd.Timedelta(days=7)
    decay = 0.5**weeks_per_month
    adstock = 0.0
    for spend in _CARRY_SPEND:
        adstock = spend + decay * adstock
    carried = decay * adstock
    following = pd.date_range(months[-1], periods=2, freq="MS")[1:]
    forecast = engine.posterior_predictive(
        posterior, pd.DataFrame({"week": following, "tv": 0.0}), seed=1
    )
    np.testing.assert_allclose(
        forecast.mean, [1000.0 + 300.0 * carried / (carried + 50.0)], rtol=1e-6
    )
    assert forecast.mean[0] < 1050.0
