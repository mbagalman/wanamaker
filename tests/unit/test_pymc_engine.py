"""Unit tests for the PyMC engine shell.

These tests intentionally avoid importing PyMC itself. The backend module uses
lazy imports so the rest of Wanamaker remains importable before the selected
engine dependency is installed in a given environment.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wanamaker.engine.base import Posterior
from wanamaker.engine.pymc import (
    SPEND_INVARIANT_CV_THRESHOLD,
    PyMCEngine,
    PyMCRawPosterior,
    RuntimeSettings,
    _apply_control_centering,
    _build_time_features,
    _coefficient_prior,
    _control_coefficient_prior,
    _forecast_history_layout,
    _forecast_time_weeks,
    _holdout_mask,
    _is_spend_invariant,
    _lift_window_mask,
    _lognormal_params_from_moments,
    _resolve_channel_priors,
    _safe_target_std,
    _training_time_grid,
    _validate_lift_test_spend,
    _weibull_scale_prior_mu,
    runtime_settings,
)
from wanamaker.model.priors import ChannelPriors
from wanamaker.model.spec import (
    AnchoredPrior,
    ChannelSpec,
    HoldoutConfig,
    LiftPrior,
    LiftTestWindow,
    ModelSpec,
    SeasonalitySpec,
)


def test_importing_backend_does_not_import_pymc_stack() -> None:
    assert "pymc" not in sys.modules
    assert "arviz" not in sys.modules
    assert "pytensor.tensor" not in sys.modules


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("quick", RuntimeSettings(draws=250, tune=250, chains=2, target_accept=0.9)),
        ("standard", RuntimeSettings(draws=1000, tune=1000, chains=4, target_accept=0.9)),
        ("full", RuntimeSettings(draws=2000, tune=2000, chains=4, target_accept=0.95)),
    ],
)
def test_runtime_settings(mode: str, expected: RuntimeSettings) -> None:
    assert runtime_settings(mode) == expected


def test_runtime_settings_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown runtime_mode"):
        runtime_settings("demo")


def test_modelspec_requires_target_column() -> None:
    """ModelSpec now requires target_column at construction time."""
    with pytest.raises(TypeError):
        ModelSpec(  # type: ignore[call-arg]
            channels=[ChannelSpec(name="paid_search", category="paid_search")],
            date_column="week",
        )


def test_fit_validates_target_column_before_importing_pymc() -> None:
    """Even a SimpleNamespace with no target_column raises before PyMC import."""
    engine = PyMCEngine()
    model_spec = SimpleNamespace(
        target_column="",
        date_column="week",
        channels=[ChannelSpec(name="paid_search", category="paid_search")],
        control_columns=[],
    )
    data = pd.DataFrame({"paid_search": [1.0, 2.0, 3.0], "revenue": [2.0, 4.0, 6.0]})

    with pytest.raises(ValueError, match="target_column"):
        engine.fit(model_spec, data, seed=1, runtime_mode="quick")

    assert "pymc" not in sys.modules


def test_fit_validates_required_columns_before_importing_pymc() -> None:
    engine = PyMCEngine()
    model_spec = SimpleNamespace(
        target_column="revenue",
        channels=[ChannelSpec(name="paid_search", category="paid_search")],
        control_columns=["promo"],
    )
    data = pd.DataFrame({"paid_search": [1.0, 2.0, 3.0], "revenue": [2.0, 4.0, 6.0]})

    with pytest.raises(ValueError, match="promo"):
        engine.fit(model_spec, data, seed=1, runtime_mode="quick")

    assert "pymc" not in sys.modules


# ---------------------------------------------------------------------------
# Control centering helper (pure-numpy, no engine needed)
# ---------------------------------------------------------------------------


class TestApplyControlCentering:
    def test_zero_centered_unit_scaled_when_std_positive(self) -> None:
        values = np.array([1.0, 2.0, 3.0, 4.0])
        out = _apply_control_centering(values, mean=2.5, std=1.0)
        assert out.tolist() == pytest.approx([-1.5, -0.5, 0.5, 1.5])

    def test_only_centered_when_std_is_zero(self) -> None:
        values = np.array([1.0, 1.0, 1.0])
        out = _apply_control_centering(values, mean=1.0, std=0.0)
        assert out.tolist() == pytest.approx([0.0, 0.0, 0.0])

    def test_does_not_mutate_input(self) -> None:
        values = np.array([1.0, 2.0, 3.0])
        original = values.copy()
        _apply_control_centering(values, mean=2.0, std=1.0)
        assert (values == original).all()


# ---------------------------------------------------------------------------
# posterior_predictive(new_data=...) validation — runs *before* PyMC import
# ---------------------------------------------------------------------------


def _stub_raw(*, channels: list[str], controls: list[str]) -> PyMCRawPosterior:
    """Construct a PyMCRawPosterior with no real PyMC objects.

    The validation path runs before any engine code, so a stub with the
    minimum surface needed by ``_validate_new_data`` is enough to exercise
    every error message.
    """
    model_spec = SimpleNamespace(
        target_column="revenue",
        channels=[ChannelSpec(name=name, category="paid_search") for name in channels],
        control_columns=list(controls),
    )
    return PyMCRawPosterior(
        idata=None,
        model=None,
        model_spec=model_spec,
        date_column=None,
        target_column="revenue",
    )


class TestPosteriorPredictiveNewDataValidation:
    def test_dated_plan_that_skips_a_fitted_week_raises(self) -> None:
        # Two rows can't show their own cadence; the fitted data is weekly,
        # so 2024-03-04 -> 2024-03-18 skips a week.
        raw = dataclasses.replace(
            _stub_raw(channels=["paid_search"], controls=[]),
            period_labels=[
                str(d.date()) for d in pd.date_range("2024-01-01", periods=8, freq="W-MON")
            ],
        )
        new_data = pd.DataFrame({"period": ["2024-03-04", "2024-03-18"], "paid_search": [1.0, 2.0]})

        with pytest.raises(ValueError, match="skips periods at the fitted data's cadence"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_daily_plan_on_a_weekly_model_raises(self) -> None:
        raw = dataclasses.replace(
            _stub_raw(channels=["paid_search"], controls=[]),
            period_labels=[
                str(d.date()) for d in pd.date_range("2024-01-01", periods=8, freq="W-MON")
            ],
        )
        days = [str(d.date()) for d in pd.date_range("2024-03-04", periods=7, freq="D")]
        new_data = pd.DataFrame({"period": days, "paid_search": [1.0] * 7})

        with pytest.raises(ValueError, match="closer together than the fitted data's"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_missing_channel_column_raises(self) -> None:
        raw = _stub_raw(channels=["paid_search", "tv"], controls=[])
        new_data = pd.DataFrame({"paid_search": [1.0, 2.0]})  # tv missing

        with pytest.raises(ValueError, match="missing columns"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_missing_control_column_raises(self) -> None:
        raw = _stub_raw(channels=["paid_search"], controls=["promo"])
        new_data = pd.DataFrame({"paid_search": [1.0, 2.0]})  # promo missing

        with pytest.raises(ValueError, match="missing columns.*promo"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_negative_spend_raises(self) -> None:
        raw = _stub_raw(channels=["paid_search"], controls=[])
        new_data = pd.DataFrame({"paid_search": [1.0, -2.0, 3.0]})

        with pytest.raises(ValueError, match="negative spend.*paid_search"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_nan_in_required_column_raises(self) -> None:
        raw = _stub_raw(channels=["paid_search"], controls=["promo"])
        new_data = pd.DataFrame({"paid_search": [1.0, 2.0, 3.0], "promo": [0.0, float("nan"), 0.0]})

        with pytest.raises(ValueError, match="missing values.*promo"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_empty_dataframe_raises(self) -> None:
        raw = _stub_raw(channels=["paid_search"], controls=[])
        new_data = pd.DataFrame({"paid_search": []})

        with pytest.raises(ValueError, match="empty"):
            PyMCEngine().posterior_predictive(Posterior(raw=raw), new_data, seed=0)

        assert "pymc" not in sys.modules

    def test_non_pymc_raw_posterior_raises_type_error(self) -> None:
        bogus = Posterior(raw=object())
        new_data = pd.DataFrame({"paid_search": [1.0, 2.0]})

        with pytest.raises(TypeError, match="PyMCRawPosterior"):
            PyMCEngine().posterior_predictive(bogus, new_data, seed=0)

        assert "pymc" not in sys.modules


# ---------------------------------------------------------------------------
# Pure modeling helpers (worked examples, no PyMC import)
# ---------------------------------------------------------------------------


class _FakeDistFactory:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.calls: list[tuple[str, dict[str, object]]] = []

    def __call__(self, name: str, **kwargs: object) -> tuple[str, str, dict[str, object]]:
        self.calls.append((name, kwargs))
        return (self.kind, name, kwargs)

    def dist(self, **kwargs: object) -> tuple[str, dict[str, object]]:
        return (f"{self.kind}.dist", kwargs)


class _FakePyMC:
    def __init__(self) -> None:
        self.HalfNormal = _FakeDistFactory("HalfNormal")
        self.TruncatedNormal = _FakeDistFactory("TruncatedNormal")
        self.LogNormal = _FakeDistFactory("LogNormal")
        self.Normal = _FakeDistFactory("Normal")
        self.Mixture = _FakeDistFactory("Mixture")


class TestControlAndCoefficientPriors:
    def test_control_prior_scales_with_target_std(self) -> None:
        fake_pm = _FakePyMC()
        res = _control_coefficient_prior(fake_pm, "control__promo__coefficient", target_std=12500.0)
        assert res == ("Normal", "control__promo__coefficient", {"mu": 0.0, "sigma": 12500.0})

    def test_coefficient_prior_anchor_weight_zero_uses_halfnormal(self) -> None:
        fake_pm = _FakePyMC()
        ap = AnchoredPrior(mean=5000.0, sd=400.0, weight=0.0)
        res = _coefficient_prior(fake_pm, "channel__tv__coefficient", ap, default_sigma=10000.0)
        assert res == ("HalfNormal", "channel__tv__coefficient", {"sigma": 10000.0})

    def test_coefficient_prior_anchor_weight_one_uses_moment_matched_lognormal(self) -> None:
        # Worked example (#150): previous posterior mean 100, sd 100, so cv = 1:
        #   sigma_log = sqrt(log 2)                = 0.8325546111576977
        #   mu_log    = log(100) - 0.5 * log 2     = 4.258596595708119
        fake_pm = _FakePyMC()
        ap = AnchoredPrior(mean=100.0, sd=100.0, weight=1.0)
        kind, name, kwargs = _coefficient_prior(
            fake_pm, "channel__tv__coefficient", ap, default_sigma=10000.0
        )
        assert (kind, name) == ("LogNormal", "channel__tv__coefficient")
        assert kwargs["mu"] == pytest.approx(4.258596595708119, rel=1e-12)
        assert kwargs["sigma"] == pytest.approx(0.8325546111576977, rel=1e-12)

    def test_coefficient_prior_anchor_intermediate_uses_exact_mixture(self) -> None:
        fake_pm = _FakePyMC()
        ap = AnchoredPrior(mean=5000.0, sd=400.0, weight=0.3)
        res = _coefficient_prior(fake_pm, "channel__tv__coefficient", ap, default_sigma=10000.0)
        kind, name, kwargs = res
        assert kind == "Mixture"
        assert name == "channel__tv__coefficient"
        assert kwargs["w"] == pytest.approx([0.7, 0.3])
        mu_prev, sigma_prev = _lognormal_params_from_moments(5000.0, 400.0)
        assert kwargs["comp_dists"] == [
            ("HalfNormal.dist", {"sigma": 10000.0}),
            ("LogNormal.dist", {"mu": mu_prev, "sigma": sigma_prev}),
        ]

    @pytest.mark.parametrize(("mean", "sd"), [(100.0, 100.0), (100.0, 118.0), (5000.0, 400.0)])
    def test_coefficient_anchor_component_has_the_previous_posterior_moments(
        self, mean: float, sd: float
    ) -> None:
        # The anchor stands for the previous posterior, so it must have that
        # posterior's mean and sd, including at cv > 1 (fitted coefficient
        # posteriors reach about 1.2), where no truncated normal can.
        from scipy.stats import lognorm

        fake_pm = _FakePyMC()
        ap = AnchoredPrior(mean=mean, sd=sd, weight=1.0)
        _, _, kwargs = _coefficient_prior(fake_pm, "c", ap, default_sigma=1.0)
        dist = lognorm(s=kwargs["sigma"], scale=math.exp(kwargs["mu"]))  # type: ignore[arg-type]
        assert dist.mean() == pytest.approx(mean, rel=1e-12)
        assert dist.std() == pytest.approx(sd, rel=1e-12)

    def test_truncated_normal_anchor_did_not_have_the_posterior_moments(self) -> None:
        # Pins the #150 rationale: the old TruncatedNormal(mu=100, sigma=100,
        # lower=0) component has mean 128.8 and sd 79.4, not 100 and 100.
        from scipy.stats import truncnorm

        old = truncnorm(-1.0, np.inf, loc=100.0, scale=100.0)
        assert old.mean() == pytest.approx(128.76, abs=0.01)
        assert old.std() == pytest.approx(79.35, abs=0.01)


class TestChannelPriorsAndAdstockHelpers:
    def test_resolve_channel_priors_prefers_override(self) -> None:
        custom = ChannelPriors(
            half_life_mu=math.log(10.0),
            half_life_sigma=0.2,
            hill_alpha_mu=math.log(2.5),
            hill_alpha_sigma=0.3,
        )
        ch = ChannelSpec(name="tv", category="linear_tv")
        spec = ModelSpec(
            channels=[ch],
            target_column="revenue",
            date_column="week",
            channel_priors={"tv": custom},
        )
        assert _resolve_channel_priors(spec, ch) == custom

    def test_resolve_channel_priors_falls_back_to_taxonomy(self) -> None:
        ch = ChannelSpec(name="tv", category="linear_tv")
        spec = ModelSpec(channels=[ch], target_column="revenue", date_column="week")
        priors = _resolve_channel_priors(spec, ch)
        assert math.exp(priors.half_life_mu) == pytest.approx(6.0, rel=1e-6)

    def test_weibull_scale_prior_matches_cdf_half_life_at_shape_two(self) -> None:
        """Worked example: at shape=2, exp(-(h/scale)**2) must equal 0.5."""
        half_life = 6.0
        scale = math.exp(_weibull_scale_prior_mu(math.log(half_life)))
        survival_at_half_life = math.exp(-((half_life / scale) ** 2.0))
        assert survival_at_half_life == pytest.approx(0.5, rel=1e-9)

    def test_unknown_adstock_family_raises_before_pymc_import(self) -> None:
        spec = SimpleNamespace(
            target_column="revenue",
            date_column="week",
            channels=[SimpleNamespace(name="tv", category="linear_tv", adstock_family="gamma")],
            control_columns=[],
        )
        data = pd.DataFrame({"week": ["2024-01-01"], "revenue": [100.0], "tv": [10.0]})
        with pytest.raises(ValueError, match="Unknown adstock_family"):
            PyMCEngine().fit(spec, data, seed=1, runtime_mode="quick")
        assert "pymc" not in sys.modules

    def test_zero_spend_calibrated_channel_raises_before_pymc_import(self) -> None:
        spec = ModelSpec(
            channels=[ChannelSpec(name="search", category="paid_search")],
            target_column="revenue",
            date_column="week",
            lift_test_priors={"search": LiftPrior(mean_roi=2.0, sd_roi=0.2)},
        )
        data = pd.DataFrame(
            {
                "week": ["2024-01-01", "2024-01-08"],
                "revenue": [100.0, 110.0],
                "search": [0.0, 0.0],
            }
        )
        with pytest.raises(ValueError, match="total spend in the input window is zero"):
            PyMCEngine().fit(spec, data, seed=1, runtime_mode="quick")
        assert "pymc" not in sys.modules

    def test_lift_spend_check_uses_the_full_input_window(self) -> None:
        # Calibration ROI is sum(contribution) / sum(spend) over every row, so
        # spend that falls only in holdout rows still makes it well defined.
        spec = ModelSpec(
            channels=[ChannelSpec(name="search", category="paid_search")],
            target_column="revenue",
            date_column="week",
            lift_test_priors={"search": LiftPrior(mean_roi=2.0, sd_roi=0.2)},
            holdout_config=HoldoutConfig("2024-01-15", "2024-01-15"),
        )
        data = pd.DataFrame(
            {
                "week": ["2024-01-01", "2024-01-08", "2024-01-15"],
                "revenue": [100.0, 110.0, 130.0],
                "search": [0.0, 0.0, 40.0],
            }
        )
        _validate_lift_test_spend(spec, data, "week")  # does not raise


def _windowed_spec(start: str, end: str) -> ModelSpec:
    window = LiftTestWindow(test_start=start, test_end=end, mean_roi=2.0, sd_roi=0.2)
    return ModelSpec(
        channels=[ChannelSpec(name="search", category="paid_search")],
        target_column="revenue",
        date_column="week",
        lift_test_priors={"search": LiftPrior(mean_roi=2.0, sd_roi=0.2, windows=(window,))},
    )


def _weekly_frame(spend: list[float]) -> pd.DataFrame:
    weeks = pd.date_range("2024-01-01", periods=len(spend), freq="W-MON")
    return pd.DataFrame({"week": weeks, "revenue": [100.0] * len(spend), "search": spend})


class TestLiftTestWindows:
    def test_mask_selects_weeks_that_overlap_the_test(self) -> None:
        # Monday-dated weeks; Wed 3 Jan to Tue 16 Jan touches the weeks of
        # 1, 8 and 15 Jan, not 22 Jan.
        data = _weekly_frame([1.0] * 5)
        window = LiftTestWindow("2024-01-03", "2024-01-16", 2.0, 0.2)
        assert _lift_window_mask(data, "week", window).tolist() == [
            True,
            True,
            True,
            False,
            False,
        ]

    def test_mask_follows_row_dates_not_row_order(self) -> None:
        data = _weekly_frame([1.0] * 4).iloc[[2, 0, 3, 1]].reset_index(drop=True)
        window = LiftTestWindow("2024-01-08", "2024-01-14", 2.0, 0.2)
        selected = data.loc[_lift_window_mask(data, "week", window), "week"]
        assert [str(d.date()) for d in selected] == ["2024-01-08"]

    def test_test_outside_the_data_raises(self) -> None:
        spec = _windowed_spec("2023-06-01", "2023-06-30")
        with pytest.raises(ValueError, match="doesn't overlap the input data"):
            _validate_lift_test_spend(spec, _weekly_frame([10.0] * 4), "week")

    def test_zero_spend_during_the_test_raises(self) -> None:
        # Spend exists elsewhere, but not in the test's weeks.
        spec = _windowed_spec("2024-01-08", "2024-01-21")
        data = _weekly_frame([10.0, 0.0, 0.0, 10.0])
        with pytest.raises(ValueError, match="zero spend in the input data for those dates"):
            _validate_lift_test_spend(spec, data, "week")

    def test_partial_overlap_warns(self) -> None:
        spec = _windowed_spec("2024-01-15", "2024-02-11")  # data ends week of 22 Jan
        with pytest.warns(UserWarning, match="overlapping periods only"):
            _validate_lift_test_spend(spec, _weekly_frame([10.0] * 4), "week")

    def test_test_inside_the_data_is_quiet(self) -> None:
        spec = _windowed_spec("2024-01-08", "2024-01-21")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _validate_lift_test_spend(spec, _weekly_frame([10.0] * 4), "week")

    def test_mid_week_test_warns_that_it_covers_extra_rows(self) -> None:
        # The #158 example: a 14-day test from Wed 3 Jan covers three Monday
        # weeks, 1 Jan to 21 Jan, so the comparison spans 21 days.
        spec = _windowed_spec("2024-01-03", "2024-01-16")
        with pytest.warns(UserWarning, match="doesn't line up") as record:
            _validate_lift_test_spend(spec, _weekly_frame([10.0] * 6), "week")
        message = str(record[0].message)
        assert "3 row(s)" in message
        assert "2024-01-01 to 2024-01-21 (21 days for a 14-day test)" in message

    @pytest.mark.parametrize(
        ("start", "end"),
        [("2024-01-09", "2024-01-21"), ("2024-01-08", "2024-01-19"), ("2024-01-10", "2024-01-20")],
    )
    def test_misalignment_of_two_days_or_less_is_quiet(self, start: str, end: str) -> None:
        spec = _windowed_spec(start, end)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _validate_lift_test_spend(spec, _weekly_frame([10.0] * 6), "week")

    def test_alignment_follows_row_dates_not_row_order(self) -> None:
        data = _weekly_frame([10.0] * 6).iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True)
        spec = _windowed_spec("2024-01-03", "2024-01-16")
        with pytest.warns(UserWarning, match="2024-01-01 to 2024-01-21"):
            _validate_lift_test_spend(spec, data, "week")


class TestHalfLifeAtTheDataCadence:
    """Half-lives are in weeks; adstock advances one row at a time (issue #153)."""

    def test_weekly_rows_are_one_week(self) -> None:
        from wanamaker.engine.pymc import _weeks_per_period

        df = pd.DataFrame({"week": pd.date_range("2023-01-02", periods=60, freq="7D")})
        assert _weeks_per_period(df, "week") == 1.0

    def test_rows_without_usable_dates_are_taken_as_weeks(self) -> None:
        from wanamaker.engine.pymc import _weeks_per_period

        df = pd.DataFrame({"label": ["Q1", "Q2", "Q3"], "one": ["2024-01-01"] * 3})
        assert _weeks_per_period(df, None) == 1.0
        assert _weeks_per_period(df, "missing") == 1.0
        assert _weeks_per_period(df, "label") == 1.0
        assert _weeks_per_period(df, "one") == 1.0

    def test_monthly_rows_are_about_4_35_weeks(self) -> None:
        from wanamaker.engine.pymc import _weeks_per_period

        df = pd.DataFrame({"month": pd.date_range("2021-01-01", periods=37, freq="MS")})
        # 36 intervals over 1,095 days (2021-01-01 to 2024-01-01).
        assert _weeks_per_period(df, "month") == pytest.approx(1095 / 36 / 7)

    def test_decay_worked_examples(self) -> None:
        from wanamaker.engine.pymc import _decay_per_period

        # Weekly rows: the reference doc's theta for a 6-week half-life.
        assert _decay_per_period(6.0, 1.0) == 0.5 ** (1.0 / 6.0)
        assert _decay_per_period(6.0, 1.0) == pytest.approx(0.8909, abs=1e-4)
        # A row as long as the half-life keeps exactly half.
        assert _decay_per_period(6.0, 6.0) == pytest.approx(0.5)
        # Monthly rows (4.345 weeks): 0.5 ** (4.345 / 6) = 0.6053, not 0.8909.
        assert _decay_per_period(6.0, 4.345) == pytest.approx(0.6053, abs=1e-4)
        # Daily rows: seven steps make one week.
        assert _decay_per_period(1.0, 1.0 / 7.0) ** 7 == pytest.approx(0.5)

    def test_same_carryover_in_weeks_whatever_the_row_length(self) -> None:
        """After six weeks of rows, half of a one-off spend is left."""
        from wanamaker.engine.pymc import _decay_per_period
        from wanamaker.transforms.adstock import geometric_adstock

        weekly = geometric_adstock(np.array([100.0] + [0.0] * 6), _decay_per_period(6.0, 1.0))
        fortnightly = geometric_adstock(np.array([100.0] + [0.0] * 3), _decay_per_period(6.0, 2.0))
        assert weekly[6] == pytest.approx(50.0)
        assert fortnightly[3] == pytest.approx(50.0)

    def test_coefficient_prior_scale_follows_the_row_length(self) -> None:
        from wanamaker.engine.pymc import _coefficient_prior_sigma
        from wanamaker.model.priors import default_priors_for_category

        spend = np.full(36, 100.0)
        kwargs = dict(
            target_type="revenue",
            spend=spend,
            observed_positions=np.arange(36),
            priors=default_priors_for_category("linear_tv"),
            adstock_family="geometric",
            ec50=100.0,
            target_std=1000.0,
        )
        weekly = _coefficient_prior_sigma(**kwargs)
        assert _coefficient_prior_sigma(**kwargs, weeks_per_period=1.0) == weekly
        # Less carryover per row means less adstocked spend, less saturation,
        # and so a different break-even scale.
        assert _coefficient_prior_sigma(**kwargs, weeks_per_period=4.345) != weekly


class TestSpendInvariantDetection:
    def test_explicit_channel_is_invariant_even_with_high_cv(self) -> None:
        spend = np.array([10.0, 50.0, 100.0, 20.0])
        assert _is_spend_invariant("tv", spend, {"tv"}) is True

    def test_constant_and_all_zero_spend_are_invariant(self) -> None:
        assert _is_spend_invariant("tv", np.array([100.0, 100.0, 100.0]), set()) is True
        assert _is_spend_invariant("tv", np.array([0.0, 0.0, 0.0]), set()) is True

    def test_near_constant_below_threshold_is_invariant(self) -> None:
        # Mirrors static_display in low_variation_channel benchmark (CV ~ 0.0008).
        spend = np.array([1000.0, 1001.0, 999.0, 1000.5])
        assert _is_spend_invariant("static_display", spend, set()) is True

    def test_moderately_varying_spend_is_not_invariant(self) -> None:
        spend = np.array([90.0, 100.0, 110.0, 120.0])  # CV ~ 0.106 > 0.05
        assert SPEND_INVARIANT_CV_THRESHOLD == 0.05
        assert _is_spend_invariant("tv", spend, set()) is False


class TestSeasonalityAndHoldoutHelpers:
    def test_time_features_worked_example(self) -> None:
        dates = pd.date_range("2024-01-01", periods=5, freq="W-MON")
        df = pd.DataFrame({"week": dates})
        weeks, t0, span = _training_time_grid(df, "week")
        assert t0 == pd.Timestamp("2024-01-01")
        assert span == pytest.approx(4.0)
        assert weeks.tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])

        spec = SeasonalitySpec(fourier_order=2, period_weeks=52.0, include_trend=True)
        trend, fourier = _build_time_features(weeks, spec, span)
        assert trend is not None
        assert trend.tolist() == pytest.approx([-0.5, -0.25, 0.0, 0.25, 0.5])
        assert fourier is not None
        assert fourier.shape == (5, 4)
        # At t=0: sin(0)=0, cos(0)=1 for every harmonic.
        assert fourier[0].tolist() == pytest.approx([0.0, 1.0, 0.0, 1.0])

        # Forecast 2 weeks after training continues elapsed weeks from t0.
        raw = PyMCRawPosterior(
            idata=None,
            model=None,
            model_spec=SimpleNamespace(),
            date_column="week",
            target_column="revenue",
            train_start_timestamp=t0,
            train_time_scale=span,
            n_train_periods=5,
        )
        future = pd.DataFrame({"week": pd.date_range("2024-02-05", periods=2, freq="W-MON")})
        assert _forecast_time_weeks(raw, future).tolist() == pytest.approx([5.0, 6.0])

    def test_undated_forecast_continues_the_fitted_grid_after_leading_holdout(self) -> None:
        # Five weekly rows; rows 0-1 are a leading holdout, so the grid's
        # origin is row 2 and the fitted weeks are [-2, -1, 0, 1, 2]. The
        # next week is week 3 whether or not the plan carries dates.
        dates = pd.date_range("2024-01-01", periods=5, freq="W-MON")
        df = pd.DataFrame({"week": dates})
        observed = np.array([False, False, True, True, True])
        weeks, t0, span = _training_time_grid(df, "week", observed_mask=observed)
        assert weeks.tolist() == pytest.approx([-2.0, -1.0, 0.0, 1.0, 2.0])

        raw = PyMCRawPosterior(
            idata=None,
            model=None,
            model_spec=SimpleNamespace(),
            date_column="week",
            target_column="revenue",
            period_labels=df["week"].astype(str).tolist(),
            train_start_timestamp=t0,
            train_time_scale=span,
            n_train_periods=5,
        )
        dated = pd.DataFrame({"week": pd.date_range("2024-02-05", periods=2, freq="W-MON")})
        undated = pd.DataFrame({"tv": [1.0, 2.0]})
        assert _forecast_time_weeks(raw, dated).tolist() == pytest.approx([3.0, 4.0])
        assert _forecast_time_weeks(raw, undated).tolist() == pytest.approx([3.0, 4.0])

    @pytest.mark.parametrize(
        ("freq", "n_fitted", "periods_later", "expected_gap"),
        [
            ("W-MON", 24, 1, 0),
            ("W-MON", 24, 3, 2),
            ("MS", 24, 1, 0),
            ("MS", 24, 3, 2),
            ("MS", 25, 1, 0),  # fitted through January, plan starts 1 February
            ("MS", 26, 1, 0),  # fitted through February (28 days), plan starts 1 March
            ("MS", 24, 36, 35),  # 36 months / 31 days would round to 35 and lose one
            ("D", 24, 8, 7),
        ],
    )
    def test_gap_before_a_plan_is_counted_in_fitted_periods(
        self, freq: str, n_fitted: int, periods_later: int, expected_gap: int
    ) -> None:
        # Adstock decays once per row. Counting the gap in weeks put three
        # empty rows between monthly data and the very next month.
        dates = pd.date_range("2024-01-01", periods=n_fitted + periods_later, freq=freq)
        raw = PyMCRawPosterior(
            idata=None,
            model=None,
            model_spec=SimpleNamespace(),
            date_column="week",
            target_column="revenue",
            period_labels=[str(d.date()) for d in dates[:n_fitted]],
            train_start_timestamp=dates[0],
            n_train_periods=n_fitted,
        )
        plan = pd.DataFrame({"week": [str(dates[-1].date())]})
        assert _forecast_history_layout(raw, plan) == (n_fitted, expected_gap)

    def test_undated_monthly_forecast_advances_a_month_per_row(self) -> None:
        # 2023 has 365 days, so twelve undated rows after it cover one year.
        dates = pd.date_range("2023-01-01", periods=13, freq="MS")
        raw = PyMCRawPosterior(
            idata=None,
            model=None,
            model_spec=SimpleNamespace(),
            date_column="week",
            target_column="revenue",
            period_labels=[str(d.date()) for d in dates],
            train_start_timestamp=dates[0],
            n_train_periods=13,
        )
        weeks = _forecast_time_weeks(raw, pd.DataFrame({"tv": [1.0] * 12}))
        assert weeks[0] == pytest.approx((365 + 365 / 12) / 7)
        assert weeks[-1] == pytest.approx(2 * 365 / 7)

    def test_undated_forecast_without_dates_continues_after_last_row(self) -> None:
        raw = PyMCRawPosterior(
            idata=None,
            model=None,
            model_spec=SimpleNamespace(),
            date_column=None,
            target_column="revenue",
            n_train_periods=5,
        )
        undated = pd.DataFrame({"tv": [1.0, 2.0]})
        assert _forecast_time_weeks(raw, undated).tolist() == pytest.approx([5.0, 6.0])

    def test_holdout_mask_is_inclusive_and_validates(self) -> None:
        dates = pd.date_range("2024-01-01", periods=6, freq="W-MON")
        df = pd.DataFrame({"week": dates, "revenue": np.arange(6, dtype=float)})
        hc = HoldoutConfig(start_date="2024-01-22", end_date="2024-02-05")

        mask = _holdout_mask(df, "week", hc)
        assert mask.tolist() == [False, False, False, True, True, True]

        with pytest.raises(ValueError, match="matched 0 rows"):
            _holdout_mask(df, "week", HoldoutConfig("2025-01-01", "2025-02-01"))
        with pytest.raises(ValueError, match="excluded every row"):
            _holdout_mask(df, "week", HoldoutConfig("2020-01-01", "2030-01-01"))
        with pytest.raises(ValueError, match="before start_date"):
            _holdout_mask(df, "week", HoldoutConfig("2024-02-05", "2024-01-01"))

    def test_time_grid_origin_and_span_come_from_training_rows(self) -> None:
        # Worked example: 10 weekly rows, holdout at rows 0-1 and 8-9.
        # Training rows are 2..7, so t0 is row 2's date and the span is
        # 7 - 2 = 5 weeks. Holdout rows are evaluated at their actual dates
        # relative to that origin (negative before it).
        dates = pd.date_range("2024-01-01", periods=10, freq="W-MON")
        df = pd.DataFrame({"week": dates})
        observed = np.array([False, False] + [True] * 6 + [False, False])

        weeks, t0, span = _training_time_grid(df, "week", observed_mask=observed)

        assert t0 == pd.Timestamp("2024-01-15")
        assert span == pytest.approx(5.0)
        assert weeks.tolist() == pytest.approx([-2.0, -1.0, 0, 1, 2, 3, 4, 5, 6, 7])

        # Moving only the holdout rows leaves the trend scaling untouched:
        # all-rows-observed would give span 9 and change the trend prior.
        trend, _ = _build_time_features(
            weeks, SeasonalitySpec(fourier_order=0, include_trend=True), span
        )
        assert trend is not None
        assert trend[2] == pytest.approx(-0.5)  # first training row
        assert trend[7] == pytest.approx(0.5)  # last training row
        assert trend[0] == pytest.approx(-0.9)  # holdout row, extrapolated

    def test_safe_target_std_handles_edge_cases(self) -> None:
        assert _safe_target_std(np.array([100.0])) == pytest.approx(100.0)
        assert _safe_target_std(np.array([50.0, 50.0, 50.0])) == pytest.approx(50.0)
        assert _safe_target_std(np.array([0.0, 0.0])) == pytest.approx(1.0)
        assert _safe_target_std(np.array([])) == pytest.approx(1.0)
        assert _safe_target_std(np.array([10.0, 20.0, 30.0])) == pytest.approx(10.0)
