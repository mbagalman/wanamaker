"""PyMC backend for Wanamaker's Bayesian engine abstraction.

PyMC is the selected modeling engine (Decision 0001). This module is the only
production location where direct PyMC imports belong. Imports of PyMC, ArviZ,
and PyTensor are intentionally lazy so core modules remain importable before
the engine extra has been installed and so import-graph tests can still guard
the local-first rules.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from wanamaker.data.dates import (
    average_interval,
    describe_gaps,
    expected_interval,
    find_close_dates,
    find_date_gaps,
    parse_dates,
)
from wanamaker.engine.base import FitResult, IncompleteSamplingError, Posterior
from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ConvergenceSummary,
    FitWithoutLiftTests,
    ForecastLayout,
    LiftTestWindowSummary,
    OverallRoiSummary,
    ParameterSummary,
    PosteriorSummary,
    PredictiveSummary,
    ResponseCurvePoint,
)
from wanamaker.model.marginal import (
    RESPONSE_CURVE_MULTIPLIERS,
    SPEND_STEP,
    marginal_roi,
    step_returns,
)
from wanamaker.model.priors import (
    ChannelPriors,
    default_priors_for_category,
    roi_scaled_coefficient_sigma,
)
from wanamaker.seeding import derive_seed
from wanamaker.spend_variation import SPEND_FIXED_CV
from wanamaker.transforms.adstock import (
    geometric_adstock,
    half_life_to_decay,
    weibull_adstock,
)
from wanamaker.transforms.saturation import hill_saturation

# Naming conventions for the ``pm.Data`` containers wired into the model graph
# at fit time. These are stable and callers (forecast, scenario comparison) use
# them indirectly through the captured names in ``PyMCRawPosterior``.
_CHANNEL_DATA_PREFIX = "data__channel__"
_LIFT_WINDOW_ROI_PREFIX = "lift_window_roi__"

# A channel's total contribution with every period's spend multiplied by a
# fixed factor: ``scaled_total__<channel>__<index into _SCALED_SPEND_MULTIPLIERS>``.
# The summary turns these into marginal ROI and the response curve
# (``wanamaker.model.marginal``). The last factor is the 1 % step behind
# marginal ROI; factor 1 is the channel's ordinary contribution.
_SCALED_TOTAL_PREFIX = "scaled_total__"
_SCALED_SPEND_MULTIPLIERS: tuple[float, ...] = (
    *(m for m in RESPONSE_CURVE_MULTIPLIERS if m != 1.0),
    1.0 + SPEND_STEP,
)
_CONTROL_DATA_PREFIX = "data__control__"
_TARGET_DATA_NAME = "data__target"
_OBS_INDEX_DATA_NAME = "data__obs_index"
_TREND_DATA_NAME = "data__trend"
# The sampler's coordinate for the intercept: see ``_build_model``.
_LEVEL_NAME = "baseline__level"
_FOURIER_DATA_NAME = "data__fourier"
_FOURIER_NAME = "baseline__fourier"
_TIME_COORD_NAME = "time"
_FOURIER_COORD_NAME = "fourier"

_SUPPORTED_ADSTOCK_FAMILIES: tuple[str, ...] = ("geometric", "weibull")
_WEIBULL_SHAPE_PRIOR_MU: float = math.log(2.0)
_WEIBULL_SHAPE_PRIOR_SIGMA: float = 0.45

# Spend coefficient of variation below which a channel is treated as
# spend-invariant automatically (in addition to explicit
# ``ModelSpec.spend_invariant_channels``). This is the lower of the two
# levels defined in ``wanamaker.spend_variation``; channels between the two
# keep an estimated curve and are flagged by the diagnostic and Trust Card.
SPEND_INVARIANT_CV_THRESHOLD: float = SPEND_FIXED_CV

RuntimeMode = Literal["quick", "standard", "full"]
INTERVAL_MASS = 0.95


@dataclass(frozen=True)
class RuntimeSettings:
    """Sampler settings for a runtime tier."""

    draws: int
    tune: int
    chains: int
    target_accept: float


@dataclass(frozen=True)
class PyMCRawPosterior:
    """PyMC-native payload stored inside ``Posterior.raw``."""

    idata: Any
    model: Any
    model_spec: Any
    date_column: str | None
    target_column: str
    period_labels: list[str] | None = None
    """ISO-8601 date strings for each fitted period, extracted from the input
    data at fit time.  Used by ``posterior_predictive`` to populate
    ``PredictiveSummary.periods`` with real dates rather than integer indices."""

    control_means: dict[str, float] = field(default_factory=dict)
    """Per-control training-data mean used to centre new-plan controls.

    Forecasting on a future plan must apply the *same* centring as fit time —
    re-centring on the future plan would let post-fit covariate drift leak
    into the predictive draws.
    """
    control_stds: dict[str, float] = field(default_factory=dict)
    """Per-control training-data standard deviation used to scale new-plan
    controls. ``0.0`` means the control was constant in training and is left
    uncentered for forecasting (matches the fit-time guard)."""
    train_start_timestamp: pd.Timestamp | None = None
    """First training-period timestamp (when ``date_column`` parses as
    datetimes). Used to continue trend and Fourier seasonality phases cleanly
    into future forecast plans."""
    train_time_scale: float = 1.0
    """Elapsed weeks spanned by the training window (>= 1.0), used to scale
    the optional linear trend term consistently across fit and forecast."""
    n_train_periods: int = 0
    """Number of periods on the fitted model's time axis, including any holdout
    periods (fallback time origin when future plans omit parseable dates)."""
    resolved_spend_invariant_channels: frozenset[str] = field(default_factory=frozenset)
    """Channels whose adstock/saturation parameters were fixed at prior
    medians during fitting (FR-3.2)."""


RUNTIME_SETTINGS: dict[str, RuntimeSettings] = {
    "quick": RuntimeSettings(draws=250, tune=250, chains=2, target_accept=0.9),
    "standard": RuntimeSettings(draws=1000, tune=1000, chains=4, target_accept=0.9),
    "full": RuntimeSettings(draws=2000, tune=2000, chains=4, target_accept=0.95),
}


# Draws for the lift-test comparison fit, as a multiple of the main fit's. In
# quick mode (500 draws) the channel a test covers fell short of the Trust
# Card's ESS limit of 100 without the test, so the check came back inconclusive.
_COMPARISON_DRAWS_MULTIPLIER = 2


class PyMCEngine:
    """Concrete PyMC implementation of the ``Engine`` Protocol."""

    name = "pymc"

    def fit(
        self,
        model_spec: Any,
        data: pd.DataFrame,
        seed: int,
        runtime_mode: RuntimeMode,
    ) -> FitResult:
        """Fit ``model_spec`` to ``data`` with PyMC.

        When the spec has lift tests, the model is fitted a second time
        without them, so the Trust Card can tell whether the tests and the
        rest of the model conflict (``summary.without_lift_tests``). That
        roughly doubles the runtime and doesn't affect any other result.

        Args:
            model_spec: Engine-neutral model specification.
            data: Input data frame containing target, channel, and control columns.
            seed: Explicit sampler seed.
            runtime_mode: One of ``"quick"``, ``"standard"``, or ``"full"``.

        Returns:
            Fit result containing the PyMC posterior and engine-neutral summary.

        Raises:
            ValueError: If the model spec or data is missing required fields.
            RuntimeError: If PyMC or its backend dependencies are not installed.
            IncompleteSamplingError: If sampling was interrupted.
        """
        settings = runtime_settings(runtime_mode)
        target_column = _target_column(model_spec, data)
        date_column = getattr(model_spec, "date_column", None) or None
        _validate_columns(model_spec, data, target_column)
        _validate_model_spec(model_spec)

        # Holdout (FR-5.4): the model graph always spans the full, contiguous
        # input window so adstock carries over across holdout boundaries; only
        # the holdout rows' target observations are left out of the likelihood.
        # This is validation conditional on known inputs: holdout-period spend
        # and controls are used, holdout-period targets are not.
        holdout_config = getattr(model_spec, "holdout_config", None)
        observed_mask = _observed_mask(data, date_column, holdout_config)

        # Each lift test is compared with the model's ROI over the periods it
        # ran; check those periods exist and had spend before building.
        _validate_lift_test_spend(model_spec, data, date_column)

        period_labels = _period_labels(data, date_column)

        pm, _, _, _ = _require_pymc_stack()
        (
            model,
            control_means,
            control_stds,
            train_start_ts,
            train_time_scale,
            resolved_invariant,
        ) = self._build_model(
            pm,
            model_spec,
            data,
            target_column,
            date_column,
            observed_mask=observed_mask,
        )
        with model:
            idata = pm.sample(
                draws=settings.draws,
                tune=settings.tune,
                chains=settings.chains,
                target_accept=settings.target_accept,
                random_seed=seed,
                return_inferencedata=True,
            )
        _require_all_draws(idata, draws=settings.draws, chains=settings.chains)

        # Predict from the graph whose intercept is a free parameter, as
        # ``load_posterior`` does: each draw's saved intercept is then used
        # as-is, whatever spend a forecast feeds in (see ``_build_model``).
        model = self._build_model(
            pm,
            model_spec,
            data,
            target_column,
            date_column,
            observed_mask=observed_mask,
            sample_level=False,
        )[0]
        raw = PyMCRawPosterior(
            idata=idata,
            model=model,
            model_spec=model_spec,
            date_column=date_column,
            target_column=target_column,
            period_labels=period_labels,
            control_means=control_means,
            control_stds=control_stds,
            train_start_timestamp=train_start_ts,
            train_time_scale=train_time_scale,
            n_train_periods=len(data),
            resolved_spend_invariant_channels=resolved_invariant,
        )
        summary = summarize_inference_data(
            idata,
            model_spec,
            data,
            target_column,
            date_column,
            spend_invariant_channels=resolved_invariant,
            observed_mask=observed_mask,
        )
        # One predictive pass over the full reporting window, on every fit.
        # Reports pair it with full-window contributions (same dates): the
        # showcase waterfall's baseline is predicted total minus media. When a
        # holdout is configured, its rows alone feed the holdout accuracy
        # score. The seed key predates no-holdout runs getting this pass and
        # is kept so holdout runs reproduce their earlier numbers.
        _, az, _, _ = _require_pymc_stack()
        window = self._posterior_predictive_in_sample(raw, derive_seed(seed, "holdout"))
        holdout_predictive = None
        if not observed_mask.all():
            holdout_positions = np.flatnonzero(~observed_mask)
            window_draws = np.asarray(window.draws, dtype=np.float64)
            holdout_predictive = _predictive_summary(
                window_draws[:, holdout_positions],
                [window.periods[i] for i in holdout_positions],
                az,
            )
        # The full draws matrix (draws x periods) is not stored: nothing reads
        # it from a saved run, and in full mode it would add hundreds of
        # thousands of numbers to summary.json.
        summary = dataclasses.replace(
            summary,
            in_sample_predictive=dataclasses.replace(window, draws=None),
            holdout_predictive=holdout_predictive,
            without_lift_tests=self._fit_without_lift_tests(
                model_spec,
                data,
                target_column,
                date_column,
                observed_mask=observed_mask,
                settings=settings,
                seed=derive_seed(seed, "without_lift_tests"),
            ),
        )
        diagnostics = {
            "engine": self.name,
            "runtime_mode": runtime_mode,
            "draws": settings.draws,
            "tune": settings.tune,
            "chains": settings.chains,
            "target_accept": settings.target_accept,
            "convergence": summary.convergence,
        }
        return FitResult(posterior=Posterior(raw=raw), summary=summary, diagnostics=diagnostics)

    def _fit_without_lift_tests(
        self,
        model_spec: Any,
        data: pd.DataFrame,
        target_column: str,
        date_column: str | None,
        *,
        observed_mask: NDArray[np.bool_],
        settings: RuntimeSettings,
        seed: int,
    ) -> FitWithoutLiftTests | None:
        """Fit the model without its lift tests, or return ``None`` if it has none.

        A lift test can only be checked against a posterior that hasn't
        already used it. The check is a simple interval version of a
        prior-data conflict check, with the test as the new data (Box 1980;
        Evans & Moshonov 2006, "Checking for prior-data conflict").

        It samples ``_COMPARISON_DRAWS_MULTIPLIER`` times the main fit's draws:
        with no lift test to pin a channel down, its coefficient mixes more
        slowly, and the check is only read from a reliable fit.
        """
        if not getattr(model_spec, "lift_test_priors", None):
            return None
        pm, _, _, _ = _require_pymc_stack()
        model, _, _, _, _, resolved_invariant = self._build_model(
            pm,
            model_spec,
            data,
            target_column,
            date_column,
            observed_mask=observed_mask,
            without_lift_tests=True,
        )
        with model:
            idata = pm.sample(
                draws=settings.draws * _COMPARISON_DRAWS_MULTIPLIER,
                tune=settings.tune,
                chains=settings.chains,
                target_accept=settings.target_accept,
                random_seed=seed,
                return_inferencedata=True,
            )
        _require_all_draws(
            idata,
            draws=settings.draws * _COMPARISON_DRAWS_MULTIPLIER,
            chains=settings.chains,
        )
        summary = summarize_inference_data(
            idata,
            model_spec,
            data,
            target_column,
            date_column,
            spend_invariant_channels=resolved_invariant,
            observed_mask=observed_mask,
        )
        return FitWithoutLiftTests(
            channel_contributions=summary.channel_contributions,
            lift_test_windows=summary.lift_test_windows,
            convergence=summary.convergence,
        )

    def posterior_predictive(
        self,
        posterior: Posterior,
        new_data: pd.DataFrame | None,
        seed: int,
    ) -> PredictiveSummary:
        """Draw posterior predictive samples for the fitted PyMC model.

        ``new_data=None`` returns an in-sample predictive summary keyed by
        the original training periods.

        Passing a future-plan ``DataFrame`` swaps the model's mutable data
        containers via ``pm.set_data`` and resamples — this is the path used
        by ``wanamaker forecast`` and ``wanamaker compare-scenarios``.
        Validation runs before any PyMC code is touched so the engine import
        stays lazy when the plan is malformed.

        Media carryover from the fitted data reaches the plan: the plan's
        rows are appended to the fitted spend history before adstock is
        applied, and predictions are returned for the plan rows only. A
        dated plan that starts inside the fitted window continues from the
        fitted rows dated before its first period. A plan that starts after
        a gap assumes no spend in the unseen periods between the end of the
        fitted data and the plan.

        Args:
            posterior: A ``Posterior`` whose ``raw`` is a ``PyMCRawPosterior``
                produced by ``self.fit``.
            new_data: Future plan as a ``DataFrame`` with one row per future
                period. Must contain the channels and control columns the
                model was fit on. ``None`` requests in-sample predictive draws.
            seed: Posterior-predictive sampling seed.

        Returns:
            ``PredictiveSummary`` over either the training periods (in-sample)
            or the future plan periods (forecast).

        Raises:
            ValueError: If ``new_data`` is missing required columns, has
                missing or negative spend, or is empty.
        """
        raw = _as_pymc_raw(posterior)
        if new_data is None:
            return self._posterior_predictive_in_sample(raw, seed)
        _validate_new_data(raw, new_data)
        return self._posterior_predictive_forecast(raw, new_data, seed)

    def forecast_layout(self, posterior: Posterior, new_data: pd.DataFrame) -> ForecastLayout:
        """Where ``posterior_predictive`` would place a plan, without sampling (#162).

        Runs the same validation and the same placement code as a forecast:
        the fitted rows carried in as history, the zero-spend gap before the
        plan, and any fitted rows the plan replaces.

        Args:
            posterior: A ``Posterior`` from ``fit`` or ``load_posterior``.
            new_data: The plan, as for ``posterior_predictive``.

        Returns:
            The plan's ``ForecastLayout``.

        Raises:
            ValueError: If ``new_data`` is not a valid plan, as for
                ``posterior_predictive``.
        """
        raw = _as_pymc_raw(posterior)
        _validate_new_data(raw, new_data)
        return _forecast_layout(raw, new_data)

    def _posterior_predictive_in_sample(
        self, raw: PyMCRawPosterior, seed: int
    ) -> PredictiveSummary:
        pm, az, _, _ = _require_pymc_stack()
        # Restore training data coordinates and data in case the model was
        # mutated by a previous forecast call.
        # The fitted window length. An intercept-only posterior has no
        # time-dimensioned variables, so the posterior's sizes can't supply it.
        n_periods = raw.n_train_periods or int(raw.idata.posterior.sizes.get(_TIME_COORD_NAME, 0))
        coord_updates = {_TIME_COORD_NAME: np.arange(n_periods, dtype=np.int64)}
        data_updates = {}
        for var_name in raw.idata.constant_data:
            data_updates[var_name] = raw.idata.constant_data[var_name].values
        # Predict every period of the fitted window, including holdout periods
        # whose targets were withheld from the likelihood. The target's values
        # are unused by sample_posterior_predictive, but its length must match.
        data_updates[_OBS_INDEX_DATA_NAME] = np.arange(n_periods, dtype=np.int64)
        data_updates[_TARGET_DATA_NAME] = np.zeros(n_periods, dtype=np.float64)

        with raw.model:
            if data_updates:
                pm.set_data(data_updates, coords=coord_updates)
            ppc = pm.sample_posterior_predictive(
                raw.idata,
                var_names=["target"],
                random_seed=seed,
                return_inferencedata=True,
                progressbar=False,
            )
        target_values = ppc.posterior_predictive["target"]
        target = target_values.values.reshape(-1, target_values.shape[-1])
        mean = target.mean(axis=0)
        hdi = _hdi_2d(target, az)
        n_periods = target.shape[1]
        periods = raw.period_labels if raw.period_labels else [str(i) for i in range(n_periods)]
        return PredictiveSummary(
            periods=periods,
            mean=mean.tolist(),
            hdi_low=hdi[:, 0].tolist(),
            hdi_high=hdi[:, 1].tolist(),
            interval_mass=INTERVAL_MASS,
            draws=target.tolist(),
        )

    def _posterior_predictive_forecast(
        self, raw: PyMCRawPosterior, new_data: pd.DataFrame, seed: int
    ) -> PredictiveSummary:
        pm, az, _, _ = _require_pymc_stack()
        data_updates, coord_updates, _ = self._forecast_data_updates(raw, new_data)

        with raw.model:
            pm.set_data(data_updates, coords=coord_updates)
            ppc = pm.sample_posterior_predictive(
                raw.idata,
                var_names=["target"],
                random_seed=seed,
                return_inferencedata=True,
                progressbar=False,
            )

        target_values = ppc.posterior_predictive["target"]
        target = target_values.values.reshape(-1, target_values.shape[-1])
        mean = target.mean(axis=0)
        hdi = _hdi_2d(target, az)
        periods = _new_data_period_labels(raw, new_data)
        return PredictiveSummary(
            periods=periods,
            mean=mean.tolist(),
            hdi_low=hdi[:, 0].tolist(),
            hdi_high=hdi[:, 1].tolist(),
            interval_mass=INTERVAL_MASS,
            draws=target.tolist(),
        )

    def _forecast_data_updates(
        self,
        raw: PyMCRawPosterior,
        new_data: pd.DataFrame,
        spend_multiplier: float = 1.0,
    ) -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[np.int64]], int]:
        """Model data for predicting a plan: ``(data, coords, n_lead)``.

        ``n_lead`` is the number of rows before the plan's first row.
        ``spend_multiplier`` scales every channel's spend in the plan rows
        only; the fitted history is left as it was.
        """
        n_new = len(new_data)
        channels = list(getattr(raw.model_spec, "channels", []))
        control_columns = list(getattr(raw.model_spec, "control_columns", []))

        # The model sees [fitted history prefix | zero-spend gap | plan], so
        # adstock (a causal convolution, geometric or Weibull) carries spend from
        # the fitted data into the plan. Only the plan rows are predicted.
        n_prefix, n_gap = _forecast_history_layout(raw, new_data)
        n_lead = n_prefix + n_gap
        n_total = n_lead + n_new

        def _with_history(name: str, plan_values: NDArray[Any]) -> NDArray[Any]:
            history = _fitted_history(raw, name, n_prefix)
            gap_shape = (n_gap, *plan_values.shape[1:])
            gap = np.zeros(gap_shape, dtype=np.float64)
            return np.concatenate([history, gap, plan_values], axis=0)

        data_updates: dict[str, NDArray[Any]] = {}
        for channel in channels:
            name = f"{_CHANNEL_DATA_PREFIX}{channel.name}"
            data_updates[name] = _with_history(
                name, new_data[channel.name].to_numpy(dtype=np.float64) * spend_multiplier
            )
        for control_column in control_columns:
            raw_values = new_data[control_column].to_numpy(dtype=np.float64)
            mean = raw.control_means.get(control_column, 0.0)
            std = raw.control_stds.get(control_column, 0.0)
            name = f"{_CONTROL_DATA_PREFIX}{control_column}"
            data_updates[name] = _with_history(
                name, _apply_control_centering(raw_values, mean, std)
            )
        # Target's observed values are not used by sample_posterior_predictive,
        # but the length has to match the predicted period count or PyMC raises.
        data_updates[_TARGET_DATA_NAME] = np.zeros(n_new, dtype=np.float64)
        data_updates[_OBS_INDEX_DATA_NAME] = np.arange(n_lead, n_total, dtype=np.int64)

        seasonality = getattr(raw.model_spec, "seasonality", None)
        if seasonality is not None:
            future_weeks = _forecast_time_weeks(raw, new_data)
            trend_vec, fourier_mat = _build_time_features(
                future_weeks, seasonality, raw.train_time_scale
            )
            if trend_vec is not None:
                data_updates[_TREND_DATA_NAME] = _with_history(_TREND_DATA_NAME, trend_vec)
            if fourier_mat is not None:
                data_updates[_FOURIER_DATA_NAME] = _with_history(_FOURIER_DATA_NAME, fourier_mat)

        coord_updates = {_TIME_COORD_NAME: np.arange(n_total, dtype=np.int64)}
        return data_updates, coord_updates, n_lead

    def channel_response(
        self,
        posterior: Posterior,
        new_data: pd.DataFrame,
        multipliers: Sequence[float],
        seed: int,
    ) -> dict[str, NDArray[np.float64]]:
        """Each channel's contribution over a plan at scaled spend, per draw.

        For each multiplier, every channel's spend in the plan rows is scaled
        by it and the channel contributions are recomputed from the posterior
        through the fitted adstock and saturation, with carryover from the
        fitted history as in ``posterior_predictive``. Channels add up in the
        model, so a channel's contribution depends on its own spend only, and
        one pass per multiplier covers every channel.

        Contributions are deterministic given a posterior draw: no noise is
        added, and draws line up with those of ``posterior_predictive``.

        Args:
            posterior: A ``Posterior`` produced by ``self.fit`` or
                ``self.load_posterior``.
            new_data: The plan, as for ``posterior_predictive``.
            multipliers: Non-negative factors applied to the plan's spend.
            seed: Seed passed to PyMC; the result doesn't depend on it.

        Returns:
            Channel name to an array of shape ``(n_multipliers, n_draws)``:
            the channel's contribution summed over the plan's periods.

        Raises:
            ValueError: If ``new_data`` is not a valid plan or a multiplier is
                negative.
        """
        raw = _as_pymc_raw(posterior)
        _validate_new_data(raw, new_data)
        if any(m < 0 for m in multipliers):
            raise ValueError(f"spend multipliers must not be negative; got {list(multipliers)}")
        pm, _, _, _ = _require_pymc_stack()
        channels = [c.name for c in getattr(raw.model_spec, "channels", [])]
        var_names = [f"contribution__{name}" for name in channels]
        out: dict[str, list[NDArray[np.float64]]] = {name: [] for name in channels}
        for multiplier in multipliers:
            data_updates, coord_updates, n_lead = self._forecast_data_updates(
                raw, new_data, spend_multiplier=float(multiplier)
            )
            with raw.model:
                pm.set_data(data_updates, coords=coord_updates)
                ppc = pm.sample_posterior_predictive(
                    raw.idata,
                    var_names=var_names,
                    random_seed=seed,
                    return_inferencedata=True,
                    progressbar=False,
                )
            for name, var_name in zip(channels, var_names, strict=True):
                values = np.asarray(ppc.posterior_predictive[var_name].values, dtype=np.float64)
                flat = values.reshape(-1, values.shape[-1])
                out[name].append(flat[:, n_lead:].sum(axis=1))
        return {name: np.stack(rows) for name, rows in out.items()}

    def load_posterior(
        self,
        run_dir: Path,
        model_spec: Any,
        data: pd.DataFrame,
    ) -> Posterior:
        """Reconstruct a ``Posterior`` from a saved run artifact directory.

        Rebuilds the PyMC model graph from the same ``model_spec`` and
        ``data`` the run was fit on, then loads the persisted
        ``posterior.nc`` (an ArviZ ``InferenceData``) and wires them
        together. The returned ``Posterior`` is suitable for
        ``posterior_predictive`` calls — both the in-sample path and the
        new-data forecast path.

        The caller must supply the original training data; we need it to
        recompute control centring statistics and to seed the saturation
        prior on each channel's spend median.

        Args:
            run_dir: Root directory of the run (``<artifact_dir>/runs/<run_id>``).
            model_spec: The ``ModelSpec`` used at fit time.
            data: The training data the run was fit on.

        Returns:
            A ``Posterior`` whose ``raw`` is a ``PyMCRawPosterior`` with the
            loaded ``idata`` and a freshly-built model graph.

        Raises:
            FileNotFoundError: If ``posterior.nc`` is missing from ``run_dir``.
            IncompatiblePosteriorError: If the rebuilt graph does not match the
                saved posterior (e.g. the run was fit by an older Wanamaker
                version with a different model structure). Predicting from a
                mismatched pair would make PyMC draw the missing parameters
                from their priors, silently changing the run's results.
        """
        pm, az, _, _ = _require_pymc_stack()

        nc_path = run_dir / "posterior.nc"
        if not nc_path.exists():
            raise FileNotFoundError(
                f"posterior.nc not found in {run_dir}. "
                "Run 'wanamaker fit' to produce a complete artifact directory."
            )
        idata = az.from_netcdf(nc_path)

        target_column = _target_column(model_spec, data)
        date_column = getattr(model_spec, "date_column", None) or None
        _validate_columns(model_spec, data, target_column)
        _validate_model_spec(model_spec)

        holdout_config = getattr(model_spec, "holdout_config", None)
        observed_mask = _observed_mask(data, date_column, holdout_config)
        period_labels = _period_labels(data, date_column)

        (
            model,
            control_means,
            control_stds,
            train_start_ts,
            train_time_scale,
            resolved_invariant,
        ) = self._build_model(
            pm,
            model_spec,
            data,
            target_column,
            date_column,
            observed_mask=observed_mask,
            sample_level=False,
        )
        _check_posterior_matches_model(idata, model, n_periods=len(data), run_dir=run_dir)
        return Posterior(
            raw=PyMCRawPosterior(
                idata=idata,
                model=model,
                model_spec=model_spec,
                date_column=date_column,
                target_column=target_column,
                period_labels=period_labels,
                control_means=control_means,
                control_stds=control_stds,
                train_start_timestamp=train_start_ts,
                train_time_scale=train_time_scale,
                n_train_periods=len(data),
                resolved_spend_invariant_channels=resolved_invariant,
            )
        )

    def contribution_draws(self, posterior: Posterior) -> dict[str, NDArray[np.float64]]:
        """Per-period contribution draws for each channel of a fitted posterior.

        Args:
            posterior: A ``Posterior`` produced by ``fit`` or ``load_posterior``.

        Returns:
            Mapping of channel name to a ``(n_draws, n_periods)`` array, one
            column per period of the fitted window (chains are stacked).
        """
        return _contribution_draws_from_idata(_as_pymc_raw(posterior).idata)

    def saved_contribution_draws(self, run_dir: Path) -> dict[str, NDArray[np.float64]]:
        """Per-period contribution draws read from a run's saved ``posterior.nc``.

        Unlike ``load_posterior`` this needs no input data, so it works for
        a previous run whose CSV has since been replaced (the usual refresh
        workflow appends rows to the same file).

        Args:
            run_dir: Root directory of the run.

        Returns:
            Same shape as ``contribution_draws``.

        Raises:
            FileNotFoundError: If ``posterior.nc`` is missing from ``run_dir``.
        """
        _, az, _, _ = _require_pymc_stack()
        nc_path = Path(run_dir) / "posterior.nc"
        if not nc_path.exists():
            raise FileNotFoundError(f"posterior.nc not found in {run_dir}")
        return _contribution_draws_from_idata(az.from_netcdf(nc_path))

    def _build_model(
        self,
        pm: Any,
        model_spec: Any,
        data: pd.DataFrame,
        target_column: str,
        date_column: str | None = None,
        *,
        observed_mask: NDArray[np.bool_] | None = None,
        without_lift_tests: bool = False,
        sample_level: bool = True,
    ) -> tuple[
        Any,
        dict[str, float],
        dict[str, float],
        pd.Timestamp | None,
        float,
        frozenset[str],
    ]:
        """Build the PyMC model with mutable ``pm.Data`` containers.

        Wrapping channel spend, control variables, time features, and the
        target observation in ``pm.Data`` lets ``posterior_predictive`` later
        swap in a future plan via ``pm.set_data`` and re-sample without
        rebuilding the model.

        Spend, controls, and time features always cover every row of
        ``data`` so adstock runs over the unbroken timeline. The likelihood
        only sees the rows selected by ``observed_mask`` (all rows when
        ``None``), through the ``data__obs_index`` container. Holdout rows
        (FR-5.4) are therefore withheld as target observations only: an
        interior holdout is validation conditional on known inputs, not a
        forward forecast test.

        Which rows each data-derived quantity uses:

        - Training rows only: target scale and intercept prior mean, control
          centring, the spend-invariance check, the EC50 prior median, and
          the trend origin and span (time features are then evaluated at every
          row's actual date).
        - Each lift test's dates: that test's calibration. The model-implied
          ROI is the contribution that spend in the test's periods adds within
          those periods, divided by that spend (holdout rows included).
          Priors without dates use the ROI over the full input window.

        With ``without_lift_tests``, the ROI each dated test would be compared
        with is still recorded, but no test is observed and ``anchor_priors``
        are ignored: they come from an earlier posterior that may have been
        calibrated to the same tests.

        Intercept parameterization. The model is
        ``intercept ~ Normal(mean(y), 2 sd(y))`` with mean function
        ``mu_t = intercept + ... + sum_c contribution_c[t]``. Media
        contributions are positive and nearly constant from week to week, so
        the intercept and total media are almost perfectly negatively
        correlated in the posterior, which NUTS explores slowly. With
        ``sample_level`` (the default, used for fitting) the sampler instead
        works on the average level over the training rows,
        ``baseline__level = intercept + M`` where ``M`` is the training-row
        mean of total media contribution, with
        ``baseline__level | M ~ Normal(mean(y) + M, 2 sd(y))``. That is a
        shift of one coordinate by a function of the others (unit Jacobian),
        so the joint prior, likelihood and posterior are unchanged: only the
        sampler's coordinates differ (Gelman et al. 2013, BDA3 §12.4-12.5 on
        reparameterization; Betancourt & Girolami 2015). ``intercept`` is
        saved per draw as a deterministic. With ``sample_level=False``, or
        when there are no channels, ``intercept`` is the free parameter:
        prediction uses that graph and reads each draw's saved intercept, so
        a forecast never recomputes the training-row media mean from the
        plan's spend.

        Returns:
            ``(model, control_means, control_stds, train_start_timestamp,
            train_time_scale, resolved_spend_invariant_channels)``.
        """
        pm, _, pt, _ = _require_pymc_stack()

        if observed_mask is None:
            observed_mask = np.ones(len(data), dtype=bool)
        observed_positions = np.flatnonzero(observed_mask).astype(np.int64)
        if observed_positions.size == 0:
            raise ValueError("at least one observed (non-holdout) period is required to fit.")
        observed = data.loc[observed_mask]

        n_periods = len(data)
        coords: dict[str, Any] = {_TIME_COORD_NAME: np.arange(n_periods, dtype=np.int64)}
        channels = list(getattr(model_spec, "channels", []))
        control_columns = list(getattr(model_spec, "control_columns", []))
        lift_test_priors = dict(getattr(model_spec, "lift_test_priors", {}) or {})
        explicit_invariant = set(getattr(model_spec, "spend_invariant_channels", set()) or set())
        seasonality = getattr(model_spec, "seasonality", None)

        # Trend origin and span come from the training rows; the features are
        # then evaluated at every row's actual date. Moving a holdout boundary
        # must not quietly rescale the prior on weekly trend.
        time_weeks, train_start_ts, train_time_scale = _training_time_grid(
            data, date_column, observed_mask=observed_mask
        )
        # Half-life priors are stated in weeks; adstock advances one row at a
        # time. This converts between the two (1.0 for weekly data).
        weeks_per_period = _weeks_per_period(data, date_column)
        trend_vec: NDArray[np.float64] | None = None
        fourier_mat: NDArray[np.float64] | None = None
        if seasonality is not None:
            trend_vec, fourier_mat = _build_time_features(time_weeks, seasonality, train_time_scale)
            if fourier_mat is not None:
                coords[_FOURIER_COORD_NAME] = np.arange(fourier_mat.shape[1], dtype=np.int64)

        # Data-adaptive scale for priors whose natural magnitude is proportional
        # to the target.  Using 2 × std for the intercept gives a weakly
        # informative prior that covers plausible baseline values without
        # constraining the model.  The same scale (1 × std) is used for controls
        # and baseline time terms (Gelman et al. 2008), and for channel
        # coefficients when the target isn't revenue; for revenue, those are
        # scaled to ROI instead (see ``_coefficient_prior_sigma``).
        target_std = _safe_target_std(observed[target_column].to_numpy(dtype=np.float64))

        anchor_priors = dict(getattr(model_spec, "anchor_priors", {}) or {})
        if without_lift_tests:
            anchor_priors = {}

        # Pre-compute control centring stats from the training data. The same
        # statistics are reused at predict time so post-fit covariate drift
        # cannot leak into the predictive distribution.
        control_means: dict[str, float] = {}
        control_stds: dict[str, float] = {}
        control_centered_arrays: dict[str, NDArray[np.float64]] = {}
        for control_column in control_columns:
            values = data[control_column].to_numpy(dtype=np.float64)
            observed_values = values[observed_positions]
            mean = float(observed_values.mean())
            std = float(observed_values.std())
            control_means[control_column] = mean
            control_stds[control_column] = std
            control_centered_arrays[control_column] = _apply_control_centering(values, mean, std)

        resolved_invariant: set[str] = set()

        with pm.Model(coords=coords) as model:
            sample_level = sample_level and bool(channels)
            target_mean = float(observed[target_column].mean())
            # Everything in the mean except the intercept, which is added
            # after the channel loop (see "Intercept parameterization").
            mu: Any = 0.0
            train_media_mean: Any = 0.0

            if trend_vec is not None:
                trend_data = pm.Data(_TREND_DATA_NAME, trend_vec, dims=_TIME_COORD_NAME)
                beta_trend = pm.Normal("baseline__trend", mu=0.0, sigma=target_std)
                mu = mu + beta_trend * trend_data

            if fourier_mat is not None:
                fourier_data = pm.Data(
                    _FOURIER_DATA_NAME,
                    fourier_mat,
                    dims=(_TIME_COORD_NAME, _FOURIER_COORD_NAME),
                )
                beta_fourier = pm.Normal(
                    _FOURIER_NAME,
                    mu=0.0,
                    sigma=target_std,
                    dims=_FOURIER_COORD_NAME,
                )
                mu = mu + pt.dot(fourier_data, beta_fourier)

            for channel in channels:
                spend_array = data[channel.name].to_numpy(dtype=np.float64)
                observed_spend = spend_array[observed_positions]
                spend_data = pm.Data(
                    f"{_CHANNEL_DATA_PREFIX}{channel.name}",
                    spend_array,
                    dims=_TIME_COORD_NAME,
                )
                priors = _resolve_channel_priors(model_spec, channel)
                adstock_family = getattr(channel, "adstock_family", "geometric")
                is_invariant = _is_spend_invariant(channel.name, observed_spend, explicit_invariant)
                if is_invariant:
                    resolved_invariant.add(channel.name)

                # --- adstock (FR-3.1, FR-3.2, FR-3.4) ---
                if adstock_family == "geometric":
                    if is_invariant:
                        # Prior-only treatment (FR-3.2 / adstock_and_saturation.md §7.5):
                        # fix adstock at prior median; do not sample unidentifiable
                        # carryover parameters from constant spend.
                        decay: Any = _decay_per_period(
                            math.exp(priors.half_life_mu), weeks_per_period
                        )
                    else:
                        half_life = _lognormal_prior(
                            pm,
                            f"channel__{channel.name}__half_life",
                            priors.half_life_mu,
                            priors.half_life_sigma,
                            anchor_priors.get(f"channel.{channel.name}.half_life"),
                        )
                        decay = pm.Deterministic(
                            f"channel__{channel.name}__decay",
                            pt.power(0.5, weeks_per_period / half_life),
                        )
                    apply_adstock = partial(_geometric_adstock_tensor, pt, decay=decay)
                elif adstock_family == "weibull":
                    # Weibull CDF adstock (Jin et al. 2017 §3;
                    # docs/references/adstock_and_saturation.md §2.2).
                    # Scale prior median is calibrated so the implied CDF
                    # half-life at shape=2 matches the channel's half-life prior.
                    mu_scale_default = _weibull_scale_prior_mu(priors.half_life_mu)
                    if is_invariant:
                        w_shape: Any = math.exp(_WEIBULL_SHAPE_PRIOR_MU)
                        w_scale: Any = math.exp(mu_scale_default)
                    else:
                        w_shape = _lognormal_prior(
                            pm,
                            f"channel__{channel.name}__weibull_shape",
                            _WEIBULL_SHAPE_PRIOR_MU,
                            _WEIBULL_SHAPE_PRIOR_SIGMA,
                            anchor_priors.get(f"channel.{channel.name}.weibull_shape"),
                        )
                        w_scale = _lognormal_prior(
                            pm,
                            f"channel__{channel.name}__weibull_scale",
                            mu_scale_default,
                            priors.half_life_sigma,
                            anchor_priors.get(f"channel.{channel.name}.weibull_scale"),
                        )
                        pm.Deterministic(
                            f"channel__{channel.name}__half_life",
                            w_scale * pt.power(math.log(2.0), 1.0 / w_shape),
                        )
                    # The scale is in weeks; lags are counted in rows.
                    apply_adstock = partial(
                        _weibull_cdf_adstock_tensor,
                        pt,
                        shape=w_shape,
                        scale=w_scale / weeks_per_period,
                    )
                else:
                    valid = ", ".join(_SUPPORTED_ADSTOCK_FAMILIES)
                    raise ValueError(
                        f"Unknown adstock_family {adstock_family!r} for channel "
                        f"{channel.name!r}; expected one of: {valid}"
                    )

                adstocked = apply_adstock(spend_data)

                # --- Hill saturation (FR-3.1, FR-3.2) ---
                mu_ec50_default = _log_positive_median(observed_spend)
                if is_invariant:
                    # Fix Hill EC50 and slope at prior medians when spend does
                    # not vary enough to identify curvature from data (FR-3.2).
                    ec50: Any = math.exp(mu_ec50_default)
                    slope: Any = math.exp(priors.hill_alpha_mu)
                else:
                    ec50 = _lognormal_prior(
                        pm,
                        f"channel__{channel.name}__ec50",
                        mu_ec50_default,
                        1.0,
                        anchor_priors.get(f"channel.{channel.name}.ec50"),
                    )
                    slope = _lognormal_prior(
                        pm,
                        f"channel__{channel.name}__slope",
                        priors.hill_alpha_mu,
                        priors.hill_alpha_sigma,
                        anchor_priors.get(f"channel.{channel.name}.slope"),
                    )

                saturated = _hill_saturation_tensor(pt, adstocked, ec50, slope)

                # --- channel coefficient ---
                coefficient = _coefficient_prior(
                    pm=pm,
                    name=f"channel__{channel.name}__coefficient",
                    anchor_prior=anchor_priors.get(f"channel.{channel.name}.coefficient"),
                    default_sigma=_coefficient_prior_sigma(
                        target_type=getattr(model_spec, "target_type", "revenue"),
                        spend=spend_array,
                        observed_positions=observed_positions,
                        priors=priors,
                        adstock_family=adstock_family,
                        ec50=math.exp(mu_ec50_default),
                        target_std=target_std,
                        weeks_per_period=weeks_per_period,
                    ),
                )
                contribution = pm.Deterministic(
                    f"contribution__{channel.name}",
                    coefficient * saturated,
                    dims=_TIME_COORD_NAME,
                )
                mu = mu + contribution
                if sample_level:
                    train_media_mean = train_media_mean + pt.mean(contribution[observed_positions])

                # --- contribution at scaled spend (marginal ROI, response curve) ---
                # Recorded per draw, through the same adstock and saturation,
                # and used by nothing in the likelihood. Skipped when spend
                # doesn't vary: the curve's shape is then prior-only (FR-3.2).
                if not is_invariant:
                    for index, multiplier in enumerate(_SCALED_SPEND_MULTIPLIERS):
                        pm.Deterministic(
                            f"{_SCALED_TOTAL_PREFIX}{channel.name}__{index}",
                            pt.sum(
                                coefficient
                                * _hill_saturation_tensor(
                                    pt, apply_adstock(spend_data * multiplier), ec50, slope
                                )
                            ),
                        )

                # --- lift-test calibration on implied ROI (FR-1.3, FR-3.3) ---
                # Calibrate total_contribution / total_spend directly in ROI
                # units rather than placing an ROI-scale prior on ``coefficient``
                # (which is in weekly target units).
                lift_prior = lift_test_priors.get(channel.name)
                if lift_prior is not None and lift_prior.windows:
                    # One observation per test, of the return on the spend in
                    # the test's periods, counted within those periods: the
                    # contribution there minus what it would have been with
                    # that spend removed. Subtracting the second term takes
                    # out carryover from spend before the test, which the test
                    # didn't buy. Adstock is causal, so rows after the test
                    # can't matter and are left out.
                    for index, window in enumerate(lift_prior.windows):
                        mask = _lift_window_mask(data, date_column, window)
                        window_spend = float(np.sum(spend_array[mask]))
                        positions = np.flatnonzero(mask).astype(np.int64)
                        stop = int(positions[-1]) + 1
                        spend_without_test = np.where(mask, 0.0, spend_array)[:stop]
                        saturated_without_test = _hill_saturation_tensor(
                            pt,
                            apply_adstock(pt.as_tensor_variable(spend_without_test)),
                            ec50,
                            slope,
                        )
                        added = contribution[positions] - (
                            coefficient * saturated_without_test[positions]
                        )
                        implied_roi = pm.Deterministic(
                            f"{_LIFT_WINDOW_ROI_PREFIX}{channel.name}__{index}",
                            pt.sum(added) / window_spend,
                        )
                        if not without_lift_tests:
                            _add_lift_test_calibration(
                                pm=pm,
                                name=f"lift_test__{channel.name}__{index}",
                                implied_roi=implied_roi,
                                lift_prior=window,
                            )
                elif lift_prior is not None and not without_lift_tests:
                    # No test dates (a LiftPrior built through the Python
                    # API): calibrate the ROI over the full input window.
                    # Removing all spend leaves no contribution, so no second
                    # term is needed.
                    total_spend = float(np.sum(spend_array))
                    implied_roi = pt.sum(contribution) / total_spend
                    _add_lift_test_calibration(
                        pm=pm,
                        name=f"lift_test__{channel.name}",
                        implied_roi=implied_roi,
                        lift_prior=lift_prior,
                    )

            for control_column in control_columns:
                control_data = pm.Data(
                    f"{_CONTROL_DATA_PREFIX}{control_column}",
                    control_centered_arrays[control_column],
                    dims=_TIME_COORD_NAME,
                )
                beta = _control_coefficient_prior(
                    pm=pm,
                    name=f"control__{control_column}__coefficient",
                    target_std=target_std,
                )
                mu = mu + beta * control_data

            if sample_level:
                level = pm.Normal(
                    _LEVEL_NAME,
                    mu=target_mean + train_media_mean,
                    sigma=target_std * 2.0,
                )
                intercept = pm.Deterministic("intercept", level - train_media_mean)
            else:
                intercept = pm.Normal("intercept", mu=target_mean, sigma=target_std * 2.0)
            mu = intercept + mu

            sigma = pm.HalfNormal("sigma", sigma=target_std)
            # The likelihood covers only the observed periods. ``obs_index``
            # picks them out of the full-timeline mean; forecasts reset it to
            # every period of the new plan.
            obs_index = pm.Data(_OBS_INDEX_DATA_NAME, observed_positions)
            target_data = pm.Data(
                _TARGET_DATA_NAME,
                data[target_column].to_numpy(dtype=np.float64)[observed_positions],
            )
            mu_tensor = pt.as_tensor_variable(mu)
            mu_observed = (
                pt.alloc(mu_tensor, obs_index.shape[0])
                if mu_tensor.ndim == 0
                else mu_tensor[obs_index]
            )
            pm.Normal(
                "target",
                mu=mu_observed,
                sigma=sigma,
                observed=target_data,
            )
        return (
            model,
            control_means,
            control_stds,
            train_start_ts,
            train_time_scale,
            frozenset(resolved_invariant),
        )


def runtime_settings(runtime_mode: str) -> RuntimeSettings:
    """Return sampler settings for a runtime mode.

    Raises:
        ValueError: If ``runtime_mode`` is not one of quick, standard, or full.
    """
    try:
        return RUNTIME_SETTINGS[runtime_mode]
    except KeyError as exc:
        valid = ", ".join(RUNTIME_SETTINGS)
        raise ValueError(
            f"unknown runtime_mode {runtime_mode!r}; expected one of: {valid}"
        ) from exc


def _fourier_term_label(index: int) -> str:
    """Name the Fourier coefficient at ``index`` in ``baseline__fourier``.

    ``_build_time_features`` lays the columns out as sin and cos pairs by
    harmonic: ``sin_1, cos_1, sin_2, cos_2, ...``.

    Args:
        index: Zero-based position along the Fourier coordinate.

    Returns:
        ``"sin_<k>"`` for even positions and ``"cos_<k>"`` for odd ones,
        with ``k`` the harmonic starting at 1.
    """
    return f"{'sin' if index % 2 == 0 else 'cos'}_{index // 2 + 1}"


def summarize_inference_data(
    idata: Any,
    model_spec: Any,
    data: pd.DataFrame,
    target_column: str,
    date_column: str | None,
    *,
    spend_invariant_channels: frozenset[str] | set[str] | None = None,
    observed_mask: NDArray[np.bool_] | None = None,
) -> PosteriorSummary:
    """Create a ``PosteriorSummary`` from PyMC / ArviZ inference data.

    Args:
        idata: ArviZ ``InferenceData`` from ``pm.sample``.
        model_spec: The ``ModelSpec`` that was fit.
        data: The full input window the model graph spans (training and any
            holdout rows). Contributions and spend are both summed over it, so
            aggregate ROI pairs modelled contribution with spend from the same
            dates.
        target_column: Target column name.
        date_column: Date column name, if any.
        spend_invariant_channels: Channels fit with prior-only adstock and
            saturation (FR-3.2).
        observed_mask: Rows whose targets entered the fit (``None``: all
            rows). Spend bounds used for extrapolation warnings and the
            spend-invariance flag come from these rows only: the model never
            saw outcomes at holdout-only spend levels.
    """
    _, az, _, _ = _require_pymc_stack()
    posterior = idata.posterior
    # Scaled-spend totals are left out of the convergence figures: they are
    # functions of parameters that are already in them.
    az_summary = az.summary(
        idata,
        var_names=[f"~{_SCALED_TOTAL_PREFIX}"],
        filter_vars="like",
        hdi_prob=INTERVAL_MASS,
    )

    parameters = []
    for variable in posterior.data_vars:
        derived = ("contribution__", _LIFT_WINDOW_ROI_PREFIX, _SCALED_TOTAL_PREFIX)
        if variable.startswith(derived) or variable == "target":
            continue
        values = np.asarray(posterior[variable].values)
        name = variable.replace("__", ".")
        # Each entry is (summary name, flattened draws, row label in az.summary).
        entries: list[tuple[str, NDArray[np.float64], str]]
        if values.ndim <= 2:
            entries = [(name, values.reshape(-1), variable)]
        elif variable == _FOURIER_NAME and values.ndim == 3:
            # One row per coefficient, so the yearly cycle reaches the
            # summary, the Excel export and the refresh diff (issue #155).
            entries = [
                (
                    f"{name}.{_fourier_term_label(index)}",
                    values[:, :, index].reshape(-1),
                    f"{variable}[{index}]",
                )
                for index in range(values.shape[2])
            ]
        else:
            continue
        for entry_name, flat, summary_label in entries:
            hdi_low, hdi_high = _hdi_1d(flat, az)
            row = az_summary.loc[summary_label] if summary_label in az_summary.index else None
            parameters.append(
                ParameterSummary(
                    name=entry_name,
                    mean=float(np.mean(flat)),
                    sd=float(np.std(flat, ddof=1)) if flat.size > 1 else 0.0,
                    hdi_low=float(hdi_low),
                    hdi_high=float(hdi_high),
                    interval_mass=INTERVAL_MASS,
                    r_hat=_optional_summary_value(row, "r_hat"),
                    ess_bulk=_optional_summary_value(row, "ess_bulk"),
                )
            )

    channel_contributions = _channel_contribution_summaries(
        posterior,
        model_spec,
        data,
        az,
        spend_invariant_channels=spend_invariant_channels,
        observed_mask=observed_mask,
    )
    convergence = _convergence_summary(az_summary, idata)
    predictive = _in_sample_predictive_summary(idata, data, date_column, az)
    periods = _period_labels(data, date_column) or [str(i) for i in range(len(data))]
    return PosteriorSummary(
        parameters=parameters,
        channel_contributions=channel_contributions,
        convergence=convergence,
        in_sample_predictive=predictive,
        periods=periods,
        lift_test_windows=_lift_test_window_summaries(posterior, model_spec, data, date_column, az),
        overall_roi=_overall_roi_summary(posterior, model_spec, data, channel_contributions, az),
    )


def _lift_test_window_summaries(
    posterior: Any,
    model_spec: Any,
    data: pd.DataFrame,
    date_column: str | None,
    az: Any,
) -> list[LiftTestWindowSummary] | None:
    """The model's ROI for each dated lift test (FR-1.3).

    Reads the draws of the quantity the calibration observed, so the Trust
    Card compares each test with exactly what it calibrated.
    """
    rows: list[LiftTestWindowSummary] = []
    lift_test_priors = dict(getattr(model_spec, "lift_test_priors", {}) or {})
    for channel_name, prior in lift_test_priors.items():
        if channel_name not in data.columns:
            continue
        spend = data[channel_name].to_numpy(dtype=np.float64)
        for index, window in enumerate(prior.windows):
            var_name = f"{_LIFT_WINDOW_ROI_PREFIX}{channel_name}__{index}"
            if var_name not in posterior:
                continue
            mask = _lift_window_mask(data, date_column, window)
            window_spend = float(spend[mask].sum())
            roi = np.asarray(posterior[var_name].values, dtype=np.float64).reshape(-1)
            low, high = _hdi_1d(roi, az)
            rows.append(
                LiftTestWindowSummary(
                    channel=channel_name,
                    test_start=window.test_start,
                    test_end=window.test_end,
                    n_periods=int(mask.sum()),
                    spend=window_spend,
                    roi_mean=float(np.mean(roi)),
                    roi_hdi_low=float(low),
                    roi_hdi_high=float(high),
                    lift_roi_mean=float(window.mean_roi),
                    lift_roi_sd=float(window.sd_roi),
                    interval_mass=INTERVAL_MASS,
                )
            )
    return rows or None


def _contribution_draws_from_idata(idata: Any) -> dict[str, NDArray[np.float64]]:
    prefix = "contribution__"
    posterior = idata.posterior
    draws: dict[str, NDArray[np.float64]] = {}
    for variable in posterior.data_vars:
        if not str(variable).startswith(prefix):
            continue
        values = np.asarray(posterior[variable].values, dtype=np.float64)
        draws[str(variable)[len(prefix) :]] = values.reshape(-1, values.shape[-1])
    return draws


def _require_pymc_stack() -> tuple[Any, Any, Any, Any]:
    try:
        import arviz as az
        import pymc as pm
        import pytensor
        import pytensor.tensor as pt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PyMC backend requires pymc, arviz, and pytensor. "
            "Install Wanamaker with its production dependencies."
        ) from exc
    return pm, az, pt, pytensor


def _target_column(model_spec: Any, data: pd.DataFrame) -> str:
    target_column = getattr(model_spec, "target_column", None)
    if not target_column:
        raise ValueError(
            "ModelSpec.target_column is required. "
            "Pass the name of the target metric column when constructing ModelSpec."
        )
    return str(target_column)


def _validate_columns(model_spec: Any, data: pd.DataFrame, target_column: str) -> None:
    required = [target_column]
    required.extend(channel.name for channel in getattr(model_spec, "channels", []))
    required.extend(getattr(model_spec, "control_columns", []))
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"data is missing columns required by ModelSpec: {missing}")


def _validate_model_spec(model_spec: Any) -> None:
    """Validate engine-supported ``ModelSpec`` fields before importing PyMC."""
    for channel in getattr(model_spec, "channels", []):
        family = getattr(channel, "adstock_family", "geometric")
        if family not in _SUPPORTED_ADSTOCK_FAMILIES:
            valid = ", ".join(_SUPPORTED_ADSTOCK_FAMILIES)
            raise ValueError(
                f"Unknown adstock_family {family!r} for channel {channel.name!r}; "
                f"expected one of: {valid}"
            )

    seasonality = getattr(model_spec, "seasonality", None)
    if seasonality is not None:
        if seasonality.fourier_order < 0:
            raise ValueError(
                f"SeasonalitySpec.fourier_order must be >= 0; got {seasonality.fourier_order!r}"
            )
        if seasonality.period_weeks <= 0:
            raise ValueError(
                f"SeasonalitySpec.period_weeks must be > 0; got {seasonality.period_weeks!r}"
            )


def _validate_lift_test_spend(model_spec: Any, data: pd.DataFrame, date_column: str | None) -> None:
    """Check that every lift test can be compared with the model.

    A test with dates is compared with the model's ROI over the periods it
    ran, so it needs at least one period in the input data and positive
    spend in those periods. A prior without dates uses the full input
    window and needs positive spend there. A test that only partly overlaps
    the data is used over the overlap, with a warning.

    Raises:
        ValueError: If a test falls outside the input data, has no spend in
            its periods, or has dates but the data has no date column.
    """
    lift_test_priors = dict(getattr(model_spec, "lift_test_priors", {}) or {})
    for channel_name, prior in lift_test_priors.items():
        if channel_name not in data.columns:
            continue
        spend = data[channel_name].to_numpy(dtype=np.float64)
        if not prior.windows:
            if float(spend.sum()) <= 0.0:
                raise ValueError(
                    f"Cannot apply lift-test calibration to channel {channel_name!r}: "
                    "total spend in the input window is zero."
                )
            continue
        if not date_column or date_column not in data.columns:
            raise ValueError(
                f"the lift tests for channel {channel_name!r} have dates, but the input data "
                "has no date column to match them against."
            )
        dates = pd.to_datetime(data[date_column])
        first, last = dates.min().date(), dates.max().date()
        for window in prior.windows:
            label = f"lift test for {channel_name!r} ({window.test_start} to {window.test_end})"
            mask = _lift_window_mask(data, date_column, window)
            if not mask.any():
                raise ValueError(
                    f"the {label} doesn't overlap the input data ({first} to {last}), so it "
                    "can't be compared with the model. Remove the row or fit on data that "
                    "covers the test."
                )
            if float(spend[mask].sum()) <= 0.0:
                raise ValueError(
                    f"the {label} has zero spend in the input data for those dates, so the "
                    "model's ROI over the test is undefined. Check the dates and the spend "
                    "column."
                )
            if pd.Timestamp(window.test_start).date() < first or (
                pd.Timestamp(window.test_end).date() > _period_end(dates).date()
            ):
                warnings.warn(
                    f"The {label} runs outside the input data ({first} to {last}); it is "
                    "compared with the model's ROI over the overlapping periods only.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                _warn_if_lift_window_misaligned(data, date_column, window, mask, label)


def _period_end(dates: pd.Series) -> pd.Timestamp:
    """Return the last day covered by the final period (its start + cadence - 1 day)."""
    ordered = pd.Series(dates).sort_values().reset_index(drop=True)
    steps = ordered.diff().dropna()
    cadence = steps.median() if len(steps) else pd.Timedelta(days=7)
    end: pd.Timestamp = ordered.iloc[-1] + cadence - pd.Timedelta(days=1)
    return end


def _lift_window_mask(
    data: pd.DataFrame, date_column: str | None, window: Any
) -> NDArray[np.bool_]:
    """Rows whose periods overlap a lift test's ``[test_start, test_end]``.

    Each row's date is read as the first day of its period; a period runs
    until the next row's date (the last row uses the median spacing, or
    seven days for a single row). A row is in the window when its period
    shares at least one day with the test. Weekly rows dated Mondays and a
    test from Wednesday 3 Jan to Tuesday 16 Jan 2024 therefore select the
    weeks of 1 Jan, 8 Jan and 15 Jan.
    """
    if not date_column or date_column not in data.columns:
        return np.zeros(len(data), dtype=bool)
    starts, ends = _row_periods(data, date_column)
    test_start = pd.Timestamp(window.test_start)
    test_end_exclusive = pd.Timestamp(window.test_end) + pd.Timedelta(days=1)
    return np.asarray((starts < test_end_exclusive) & (ends > test_start), dtype=bool)


def _row_periods(data: pd.DataFrame, date_column: str) -> tuple[pd.Series, pd.Series]:
    """Each row's period as ``(start, exclusive end)``, in the data's row order.

    A period runs from the row's date until the next row's date; the last row
    uses the median spacing, or seven days for a single row.
    """
    starts = pd.to_datetime(data[date_column]).reset_index(drop=True)
    order = np.argsort(starts.to_numpy(), kind="stable")
    sorted_starts = starts.iloc[order].reset_index(drop=True)
    steps = sorted_starts.diff().dropna()
    cadence = steps.median() if len(steps) else pd.Timedelta(days=7)
    sorted_ends = sorted_starts.shift(-1)
    sorted_ends.iloc[-1] = sorted_starts.iloc[-1] + cadence
    ends = pd.Series(pd.NaT, index=range(len(starts)), dtype=sorted_ends.dtype)
    ends.iloc[order] = sorted_ends.to_numpy()
    return starts, ends


# A lift test whose dates miss the row boundaries by more than this many days
# at either end gets a warning: the model's return is computed over the whole
# rows, so it covers spend outside the test (#158).
_LIFT_ALIGNMENT_TOLERANCE_DAYS = 2


def _warn_if_lift_window_misaligned(
    data: pd.DataFrame, date_column: str, window: Any, mask: NDArray[np.bool_], label: str
) -> None:
    """Warn when the rows a lift test selects run well past the test's dates."""
    starts, ends = _row_periods(data, date_column)
    covered_start = starts[mask].min()
    covered_end = ends[mask].max()  # exclusive
    test_start = pd.Timestamp(window.test_start)
    test_end_exclusive = pd.Timestamp(window.test_end) + pd.Timedelta(days=1)
    extra_before = (test_start - covered_start).days
    extra_after = (covered_end - test_end_exclusive).days
    if max(extra_before, extra_after) <= _LIFT_ALIGNMENT_TOLERANCE_DAYS:
        return
    n_rows = int(mask.sum())
    test_days = (test_end_exclusive - test_start).days
    covered_days = (covered_end - covered_start).days
    last_day = (covered_end - pd.Timedelta(days=1)).date()
    warnings.warn(
        f"The {label} doesn't line up with the data's periods. It is compared with "
        f"the model's return on the spend in the {n_rows} row(s) it overlaps, "
        f"{covered_start.date()} to {last_day} ({covered_days} days for a "
        f"{test_days}-day test). If you can, enter test dates that match the rows.",
        UserWarning,
        stacklevel=3,
    )


def _holdout_mask(
    data: pd.DataFrame,
    date_column: str | None,
    holdout_config: Any,
) -> NDArray[np.bool_]:
    """Return a boolean mask marking the rows inside the holdout window.

    Rows with dates in ``[start_date, end_date]`` (inclusive) are holdout
    rows (FR-5.4).

    Raises:
        ValueError: If the date column is absent, the window is inverted, or
            the window matches no rows or every row.
    """
    if not date_column or date_column not in data.columns:
        raise ValueError("HoldoutConfig requires ModelSpec.date_column to be present in data.")
    start = pd.to_datetime(holdout_config.start_date)
    end = pd.to_datetime(holdout_config.end_date)
    if end < start:
        raise ValueError(
            f"HoldoutConfig end_date ({holdout_config.end_date!r}) is before "
            f"start_date ({holdout_config.start_date!r})."
        )
    dates = pd.to_datetime(data[date_column])
    mask: NDArray[np.bool_] = np.asarray((dates >= start) & (dates <= end), dtype=bool)
    n_holdout = int(mask.sum())
    if n_holdout == 0:
        raise ValueError(
            f"HoldoutConfig [{holdout_config.start_date}, {holdout_config.end_date}] "
            "matched 0 rows in data."
        )
    if n_holdout == len(data):
        raise ValueError(
            f"HoldoutConfig [{holdout_config.start_date}, {holdout_config.end_date}] "
            "excluded every row; at least one training observation is required."
        )
    return mask


def _observed_mask(
    data: pd.DataFrame,
    date_column: str | None,
    holdout_config: Any | None,
) -> NDArray[np.bool_]:
    """Rows whose target enters the likelihood: everything outside the holdout."""
    if holdout_config is None:
        return np.ones(len(data), dtype=bool)
    return ~_holdout_mask(data, date_column, holdout_config)


def _require_all_draws(idata: Any, *, draws: int, chains: int) -> None:
    """Raise unless the sampler returned every requested draw.

    ``pm.sample`` catches ``KeyboardInterrupt`` and returns whatever it has
    drawn so far. Without this check an interrupted fit would be summarised
    and saved as if it had finished.

    Raises:
        IncompleteSamplingError: If draws or chains are missing.
    """
    sizes = idata.posterior.sizes
    got_draws, got_chains = int(sizes.get("draw", 0)), int(sizes.get("chain", 0))
    if (got_draws, got_chains) != (draws, chains):
        raise IncompleteSamplingError(
            f"sampling stopped early: {got_chains} chain(s) of {got_draws} draws, "
            f"expected {chains} of {draws}. The fit was not saved; run it again."
        )


class IncompatiblePosteriorError(ValueError):
    """A saved posterior does not match the model graph rebuilt from its config."""


def _check_posterior_matches_model(
    idata: Any,
    model: Any,
    *,
    n_periods: int,
    run_dir: Path,
) -> None:
    """Reject a saved posterior that the rebuilt model graph cannot use as-is.

    ``load_posterior`` rebuilds the graph with the current code. If a run was
    fit with a different model structure (an older Wanamaker version, or a
    config edited after fitting), ``pm.sample_posterior_predictive`` would
    fill any parameter absent from the trace by drawing from its prior, and
    the run's forecasts would change without warning. Refuse instead.

    Raises:
        IncompatiblePosteriorError: If the graph has free parameters missing
            from the posterior, the posterior has variables the graph does
            not define, or the fitted timeline length differs.
    """
    free = {rv.name for rv in model.free_RVs}
    # ``baseline__level`` is the sampler's coordinate for the intercept in
    # runs fit since the level parameterization; prediction doesn't use it.
    known = free | {d.name for d in model.deterministics} | {_LEVEL_NAME}
    saved = set(idata.posterior.data_vars)
    missing = sorted(free - saved)
    unexpected = sorted(saved - known)
    saved_periods = idata.posterior.sizes.get(_TIME_COORD_NAME)
    problems: list[str] = []
    if missing:
        problems.append(f"parameters the model needs but the run does not have: {missing}")
    if unexpected:
        problems.append(f"saved variables the model no longer defines: {unexpected}")
    if saved_periods is not None and int(saved_periods) != n_periods:
        problems.append(
            f"the run covers {int(saved_periods)} periods but the model is built over {n_periods}"
        )
    if problems:
        raise IncompatiblePosteriorError(
            f"The saved posterior in {run_dir} does not match the model this version of "
            "Wanamaker builds from the run's config ("
            + "; ".join(problems)
            + "). This usually means the run was fit by an earlier version or its config "
            "was edited afterwards. Its saved summary and reports are still valid, but "
            "forecasts from it would not be. Re-run 'wanamaker fit' to forecast from it."
        )


def _resolve_channel_priors(model_spec: Any, channel: Any) -> ChannelPriors:
    """Return ``ModelSpec.channel_priors`` override if present, else taxonomy default."""
    overrides: dict[str, ChannelPriors] = dict(getattr(model_spec, "channel_priors", None) or {})
    if channel.name in overrides:
        return overrides[channel.name]
    return default_priors_for_category(channel.category)


def _is_spend_invariant(
    channel_name: str,
    spend: NDArray[np.float64],
    explicit_invariant_channels: set[str] | frozenset[str],
    cv_threshold: float = SPEND_INVARIANT_CV_THRESHOLD,
) -> bool:
    """Determine whether a channel's spend lacks variation to learn saturation (FR-3.2).

    A channel is spend-invariant if it is named in
    ``ModelSpec.spend_invariant_channels``, has strictly constant or all-zero
    spend, or has a coefficient of variation strictly below ``cv_threshold``.

    Reference: FR-3.2 and ``docs/references/adstock_and_saturation.md`` §7.5.
    """
    if channel_name in explicit_invariant_channels:
        return True
    if spend.size == 0:
        return True
    mean_abs = float(abs(np.mean(spend)))
    std = float(np.std(spend))
    if mean_abs == 0.0 or std == 0.0:
        return True
    return (std / mean_abs) < cv_threshold


def _weibull_scale_prior_mu(half_life_mu: float) -> float:
    """Return log-scale prior median for Weibull CDF scale matching a half-life.

    For Weibull CDF lag weights ``exp(-(lag / scale) ** shape)``, the half-life
    ``h`` satisfies ``exp(-(h / scale) ** shape) = 0.5``, so
    ``scale = h / (ln 2) ** (1 / shape)``. At the default prior median
    ``shape = 2``, ``log(scale) = log(h) - 0.5 * log(ln 2)``.

    Reference: Jin et al. (2017) §3; ``docs/references/adstock_and_saturation.md`` §2.2.
    """
    return half_life_mu - 0.5 * math.log(math.log(2.0))


def _training_time_grid(
    data: pd.DataFrame,
    date_column: str | None,
    *,
    observed_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], pd.Timestamp | None, float]:
    """Compute the elapsed-week time grid for baseline trend and Fourier seasonality.

    The origin (``t0``) and span are taken from the training rows
    (``observed_mask``; all rows when ``None``). Elapsed weeks are then
    evaluated at every row's actual date, so holdout rows before the first
    training row get negative values. Forecasts reuse the same origin and
    span, which keeps the prior on weekly trend fixed when a holdout boundary
    moves.

    Returns:
        ``(weeks_for_every_row, t0, span_in_weeks)``; ``span >= 1``.
    """
    n = len(data)
    if n == 0:
        return np.zeros(0, dtype=np.float64), None, 1.0
    if observed_mask is None:
        observed_mask = np.ones(n, dtype=bool)
    observed_positions = np.flatnonzero(observed_mask)
    first, last = int(observed_positions[0]), int(observed_positions[-1])
    if date_column and date_column in data.columns:
        try:
            dates = pd.to_datetime(data[date_column])
            t0 = pd.Timestamp(dates.iloc[first])
            weeks: NDArray[np.float64] = np.asarray(
                (dates - t0) / pd.Timedelta(days=7), dtype=np.float64
            )
            span = max(float(weeks[last] - weeks[first]), 1.0)
            return weeks, t0, span
        except (ValueError, TypeError):
            pass
    fallback_weeks: NDArray[np.float64] = np.arange(n, dtype=np.float64) - first
    span = max(float(last - first), 1.0)
    return fallback_weeks, None, span


def _weeks_per_period(data: pd.DataFrame, date_column: str | None) -> float:
    """Length of one row's period, in weeks.

    Half-life priors (``model/priors.py``) and the reported half-lives are in
    weeks, while adstock advances one row at a time. On monthly data a
    six-week half-life applied per row would be a six-month half-life
    (issue #153), so the model converts with this factor.

    The period is the average interval between the rows' dates
    (``data.dates.average_interval``), which is exactly seven days for weekly
    data and about 30.4 days for monthly data.

    Args:
        data: The input frame.
        date_column: Name of the date column, if any.

    Returns:
        Weeks per row. ``1.0`` when there is no date column, the dates cannot
        be parsed, or there are fewer than two distinct dates: rows are then
        taken to be weeks, the design center.

    Examples:
        >>> import pandas as pd
        >>> weekly = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=8, freq="7D")})
        >>> _weeks_per_period(weekly, "d")
        1.0
        >>> _weeks_per_period(weekly, None)
        1.0
    """
    if not date_column or date_column not in data.columns:
        return 1.0
    dates = parse_dates(data[date_column])
    period = average_interval(dates) if dates is not None else None
    if period is None or period <= pd.Timedelta(0):
        return 1.0
    return float(period / pd.Timedelta(days=7))


def _decay_per_period(half_life_weeks: float, weeks_per_period: float) -> float:
    """Geometric decay per row for a half-life stated in weeks.

    ``decay = 0.5 ** (weeks_per_period / half_life_weeks)``: after
    ``half_life_weeks`` weeks, whatever the row length, half the effect
    remains. With weekly rows this is
    ``transforms.adstock.half_life_to_decay`` (reference doc §2.1).

    Args:
        half_life_weeks: Half-life in weeks; strictly positive.
        weeks_per_period: Length of one row in weeks; strictly positive.

    Returns:
        Decay rate per row, in ``(0, 1)``.

    Examples:
        >>> _decay_per_period(6.0, 1.0) == 0.5 ** (1 / 6)
        True
        >>> round(_decay_per_period(6.0, 6.0), 3)
        0.5
    """
    return half_life_to_decay(half_life_weeks / weeks_per_period)


def _period_labels(data: pd.DataFrame, date_column: str | None) -> list[str] | None:
    """Period labels for every row of the input window, or ``None`` without dates."""
    if date_column and date_column in data.columns:
        return data[date_column].astype(str).tolist()
    return None


def _forecast_time_weeks(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> NDArray[np.float64]:
    """Compute elapsed-week positions for ``new_data`` relative to training start."""
    n_new = len(new_data)
    date_candidates = [c for c in (raw.date_column, "period") if c and c in new_data.columns]
    if raw.train_start_timestamp is not None:
        for col in date_candidates:
            try:
                dates = pd.to_datetime(new_data[col])
                return np.asarray(
                    (dates - raw.train_start_timestamp) / pd.Timedelta(days=7),
                    dtype=np.float64,
                )
            except (ValueError, TypeError):
                continue
    weeks_per_period = _fitted_period(raw) / pd.Timedelta(days=7)
    periods_ahead = np.arange(1, n_new + 1, dtype=np.float64)
    return np.asarray(_last_fitted_week(raw) + weeks_per_period * periods_ahead, dtype=np.float64)


def _fitted_period(raw: PyMCRawPosterior) -> pd.Timedelta:
    """Average length of one fitted row's period.

    A week when there are no usable dates: the fitted time grid then counts
    one week per row (``_training_time_grid``).
    """
    if raw.train_start_timestamp is None or not raw.period_labels:
        return pd.Timedelta(days=7)
    fitted = parse_dates(raw.period_labels)
    period = average_interval(fitted) if fitted is not None else None
    return pd.Timedelta(days=7) if period is None else period


def _forecast_history_layout(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> tuple[int, int]:
    """Return ``(n_prefix, n_gap)``: fitted rows and empty periods that precede a plan.

    ``n_prefix`` counts the fitted rows dated before the plan's first period
    (all fitted rows when the plan has no usable dates). ``n_gap`` counts
    the whole periods between the last fitted period and the plan's first
    period when the plan starts after the fitted window; those periods are
    given zero spend. Adstock decays once per row, so they are counted at the
    fitted data's cadence (months for monthly data), not in weeks.
    """
    layout = _forecast_layout(raw, new_data)
    return layout.history_periods, layout.gap_periods


def _forecast_layout(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> ForecastLayout:
    """Place a plan relative to the fitted data; see ``_forecast_history_layout``.

    The one implementation behind both the forecast's data layout and the
    plan inspection (#162), so the two cannot disagree.
    """
    n_fitted = raw.n_train_periods or int(raw.idata.posterior.sizes.get(_TIME_COORD_NAME, 0))
    labels = list(raw.period_labels or [])
    fitted_start = labels[0] if labels else None
    fitted_end = labels[-1] if labels else None

    def _undated() -> ForecastLayout:
        return ForecastLayout(
            fitted_periods=n_fitted,
            history_periods=n_fitted,
            gap_periods=0,
            placed_by_date=False,
            fitted_start=fitted_start,
            fitted_end=fitted_end,
        )

    date_candidates = [c for c in (raw.date_column, "period") if c and c in new_data.columns]
    if raw.train_start_timestamp is None or not raw.period_labels or not date_candidates:
        return _undated()
    try:
        fitted_dates = pd.DatetimeIndex(pd.to_datetime(raw.period_labels))
    except (ValueError, TypeError):
        return _undated()
    for col in date_candidates:
        try:
            plan_start = pd.Timestamp(pd.to_datetime(new_data[col]).min())
        except (ValueError, TypeError):
            continue
        n_prefix = int(np.sum(fitted_dates < plan_start))
        n_gap = 0
        if n_prefix >= len(fitted_dates):
            periods_after = (plan_start - fitted_dates[-1]) / _fitted_period(raw)
            n_gap = max(int(round(periods_after)) - 1, 0)
        return ForecastLayout(
            fitted_periods=len(fitted_dates),
            history_periods=n_prefix,
            gap_periods=n_gap,
            placed_by_date=True,
            fitted_start=fitted_start,
            fitted_end=fitted_end,
            plan_start=str(plan_start.date()),
        )
    return _undated()


def _fitted_history(raw: PyMCRawPosterior, name: str, n_rows: int) -> NDArray[np.float64]:
    """First ``n_rows`` of a data container's fitted values, from the saved posterior."""
    constant_data = getattr(raw.idata, "constant_data", None)
    if constant_data is None or name not in constant_data:
        raise ValueError(
            f"The saved posterior has no fitted values for {name!r}, so media carryover "
            "from the fitted period can't be carried into the forecast. Refit the model "
            "with this version of Wanamaker."
        )
    return np.asarray(constant_data[name].values, dtype=np.float64)[:n_rows]


def _last_fitted_week(raw: PyMCRawPosterior) -> float:
    """Elapsed week of the last fitted period on the fitted time grid.

    The grid's origin is the first training date, which may follow leading
    holdout rows, so the row count alone does not locate the last period.
    Undated forecast plans continue one fitted period after this value.
    """
    if raw.train_start_timestamp is not None and raw.period_labels:
        try:
            last = pd.Timestamp(raw.period_labels[-1])
            return float((last - raw.train_start_timestamp) / pd.Timedelta(days=7))
        except (ValueError, TypeError):
            pass
    return float(raw.n_train_periods - 1)


def _build_time_features(
    time_weeks: NDArray[np.float64],
    seasonality: Any,
    time_scale: float,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Build centered linear-trend and Fourier seasonality design matrices.

    Follows the standard Prophet / Bayesian time-series Fourier formulation
    (Taylor & Letham, 2018): pairs of ``sin(2πk t / P)`` and
    ``cos(2πk t / P)`` for ``k = 1..fourier_order``.
    """
    trend_vec: NDArray[np.float64] | None = None
    if getattr(seasonality, "include_trend", False):
        scale = max(float(time_scale), 1.0)
        trend_vec = (time_weeks / scale) - 0.5

    fourier_mat: NDArray[np.float64] | None = None
    order = int(getattr(seasonality, "fourier_order", 0))
    period = float(getattr(seasonality, "period_weeks", 365.25 / 7.0))
    if order > 0:
        cols: list[NDArray[np.float64]] = []
        for k in range(1, order + 1):
            angle = 2.0 * math.pi * k * time_weeks / period
            cols.append(np.sin(angle))
            cols.append(np.cos(angle))
        fourier_mat = np.column_stack(cols).astype(np.float64)
    return trend_vec, fourier_mat


def _as_pymc_raw(posterior: Posterior) -> PyMCRawPosterior:
    raw = posterior.raw
    if not isinstance(raw, PyMCRawPosterior):
        raise TypeError("posterior.raw is not a PyMCRawPosterior")
    return raw


def _validate_new_data(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> None:
    """Reject a future plan that does not match the fitted model's contract.

    Validation runs *before* any PyMC code is touched so the lazy-import
    contract is preserved when a caller hands in a malformed plan.
    """
    if len(new_data) == 0:
        raise ValueError("new_data is empty; expected at least one future period")

    channels = list(getattr(raw.model_spec, "channels", []))
    control_columns = list(getattr(raw.model_spec, "control_columns", []))
    required = [channel.name for channel in channels] + list(control_columns)
    missing = [column for column in required if column not in new_data.columns]
    if missing:
        raise ValueError(f"new_data is missing columns required by the fitted ModelSpec: {missing}")
    for column in required:
        if new_data[column].isna().any():
            raise ValueError(f"new_data has missing values in column {column!r}")
    for channel in channels:
        if (new_data[channel.name] < 0).any():
            raise ValueError(
                f"new_data has negative spend for channel {channel.name!r}; "
                "spend must be non-negative."
            )
    _validate_plan_cadence(raw, new_data)


def _validate_plan_cadence(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> None:
    """Reject a dated plan whose rows are not spaced like the fitted data's.

    Adstock runs row by row, so plan rows must be consecutive periods. A
    two-row plan can't reveal its own cadence, so the plan's dates are
    checked against the fitted data's (``wanamaker.data.dates``). The gap
    between the end of the fitted data and the plan's first period is
    allowed; ``_forecast_history_layout`` fills it with zero spend.
    """
    if len(new_data) < 2 or not raw.period_labels:
        return
    fitted = parse_dates(raw.period_labels)
    interval = expected_interval(fitted) if fitted is not None else None
    if interval is None:
        return
    for col in (c for c in (raw.date_column, "period") if c and c in new_data.columns):
        plan_dates = parse_dates(new_data[col])
        if plan_dates is None:
            continue
        gaps = find_date_gaps(plan_dates, interval)
        if gaps:
            raise ValueError(
                f"the plan skips periods at the fitted data's cadence: {describe_gaps(gaps)}. "
                "Carryover is computed row by row, so every period needs a row. Add the "
                "missing periods (zero spend if nothing is planned)."
            )
        close = find_close_dates(plan_dates, interval)
        if close:
            raise ValueError(
                f"the plan's rows are closer together than the fitted data's "
                f"(about {interval / pd.Timedelta(days=1):g} days apart): "
                f"{describe_gaps(close)}. Carryover is computed row by row, so it would "
                "decay too fast. Add the plan's spend up to the same periods as the fitted data."
            )
        return


def _apply_control_centering(
    values: NDArray[np.float64], mean: float, std: float
) -> NDArray[np.float64]:
    """Centre and scale a control column using fit-time training statistics."""
    centered = values - mean
    if std > 0:
        centered = centered / std
    return centered


def _new_data_period_labels(raw: PyMCRawPosterior, new_data: pd.DataFrame) -> list[str]:
    """Period labels for forecast output.

    Prefers the model's date column from the future plan; falls back to
    integer indices when the plan does not carry one (e.g. an in-memory
    DataFrame the caller built without dates).
    """
    if raw.date_column and raw.date_column in new_data.columns:
        return new_data[raw.date_column].astype(str).tolist()
    return [str(i) for i in range(len(new_data))]


def _geometric_adstock_tensor(pt: Any, spend: Any, decay: Any) -> Any:
    """Geometric adstock in PyTensor, as a causal convolution.

    Computes the closed form of the recurrence ``A_t = X_t + d * A_{t-1}``
    (``A_{-1} = 0``) that ``wanamaker.transforms.adstock.geometric_adstock``
    owns: ``A_t = sum_{k=0}^{t} d^k * X_{t-k}``, with no truncation. The
    kernel is ``d^k`` for every lag the series has, so the result is the
    recurrence exactly, up to float64 rounding.

    The kernel length follows the spend tensor's runtime length, so the same
    graph serves variable-length ``pm.Data`` containers during posterior
    predictive forecasting.

    ``k == 0`` is masked before calling ``pt.power`` so the gradient never
    evaluates ``0 * d^-1`` when ``decay`` underflows to 0 for very short
    half-lives.

    Reference: Jin et al. (2017) §3; ``docs/references/adstock_and_saturation.md`` §2.1.
    """
    spend_tensor = pt.as_tensor_variable(spend, dtype="float64")
    lags = pt.arange(spend_tensor.shape[0])
    safe_lags = pt.maximum(lags, 1).astype("float64")
    kernel = pt.where(pt.eq(lags, 0), 1.0, pt.power(decay, safe_lags))
    return _causal_convolution(pt, spend_tensor, kernel)


def _weibull_cdf_adstock_tensor(pt: Any, spend: Any, shape: Any, scale: Any) -> Any:
    """Weibull CDF adstock in PyTensor, as a causal convolution.

    Matches ``wanamaker.transforms.adstock.weibull_adstock(..., variant="cdf")``
    exact lag weights ``w_k = exp(-(k / scale) ** shape)`` for ``k >= 0``
    without truncation, and adapts automatically to variable-length ``pm.Data``
    containers during posterior predictive forecasting.

    ``lag == 0`` is masked before calling ``pt.power`` so PyTensor never
    differentiates ``0 ** shape`` with respect to ``shape``.

    Reference: Jin et al. (2017) §3; ``docs/references/adstock_and_saturation.md`` §2.2.
    """
    spend_tensor = pt.as_tensor_variable(spend, dtype="float64")
    lags = pt.arange(spend_tensor.shape[0])
    safe_lags = pt.maximum(lags, 1).astype("float64")
    kernel = pt.where(pt.eq(lags, 0), 1.0, pt.exp(-pt.power(safe_lags / scale, shape)))
    return _causal_convolution(pt, spend_tensor, kernel)


def _causal_convolution(pt: Any, spend: Any, kernel: Any) -> Any:
    """Return ``out_t = sum_{k=0}^{t} kernel_k * spend_{t-k}`` for every period ``t``.

    ``kernel`` has one weight per lag, the same length as ``spend``. Adstock
    is the bulk of the model's gradient cost, so the form matters: a
    ``pytensor.scan`` recurrence ran as a Python-level loop and made NUTS
    roughly 20x slower per gradient than this convolution, and building the
    full lags x periods weight matrix with ``pt.power`` per cell was little
    better. Older PyTensor releases without ``pytensor.tensor.signal`` fall
    back to the same lower-triangular matrix built by indexing the kernel,
    which gives identical values.
    """
    n_periods = spend.shape[0]
    try:
        from pytensor.tensor.signal import convolve1d
    except ImportError:  # PyTensor without the signal module
        idx = pt.arange(n_periods)
        lag_matrix = idx[:, None] - idx[None, :]
        weights = pt.where(lag_matrix >= 0, kernel[pt.maximum(lag_matrix, 0)], 0.0)
        return pt.dot(weights, spend)
    return convolve1d(spend, kernel, mode="full")[:n_periods]


def _hill_saturation_tensor(pt: Any, spend: Any, ec50: Any, slope: Any) -> Any:
    """Log-space Hill saturation matching ``wanamaker.transforms.saturation.hill_saturation``.

    Computes ``S(x) = sigmoid(slope * (log(x) - log(ec50)))`` for ``x > 0``
    and ``0`` for ``x <= 0``, avoiding float64 overflow from ``x ** slope``
    and keeping gradients finite at ``x == 0``.

    Reference: Jin et al. (2017) §4; ``docs/references/adstock_and_saturation.md`` §3.1, §7.1.
    """
    positive = spend > 0.0
    safe_spend = pt.where(positive, spend, 1.0)
    safe_ec50 = pt.maximum(ec50, 1e-12)
    log_ratio = slope * (pt.log(safe_spend) - pt.log(safe_ec50))
    return pt.where(positive, pt.sigmoid(log_ratio), 0.0)


def _lognormal_params_from_moments(mean: float, sd: float) -> tuple[float, float]:
    """Return log-space ``(mu, sigma)`` of the LogNormal with the given mean and sd.

    Uses the exact lognormal moment equations (Johnson, Kotz & Balakrishnan,
    *Continuous Univariate Distributions*, Vol. 1, ch. 14):

        mu_log  = log(mean) - 0.5 * log(1 + cv²)
        sig_log = sqrt(log(1 + cv²))   where cv = sd / mean

    ``mean`` is floored at 1e-9 and ``sig_log`` at 1e-6 so a degenerate
    previous posterior still yields a valid distribution.
    """
    mean_pos = max(float(mean), 1e-9)
    cv2 = (max(float(sd), 0.0) / mean_pos) ** 2
    mu_log = math.log(mean_pos) - 0.5 * math.log1p(cv2)
    sigma_log = max(math.sqrt(math.log1p(cv2)), 1e-6)
    return mu_log, sigma_log


def _lognormal_prior(
    pm: Any,
    name: str,
    mu_default: float,
    sigma_default: float,
    anchor_prior: Any | None,
) -> Any:
    """Return a positive channel-parameter prior, anchored per FR-4.4 if requested.

    Used for adstock half-life, Weibull shape and scale, Hill EC50 and Hill
    slope. The anchored prior is the exact FR-4.4 mixture

        (1 - w) · LogNormal(mu_default, sigma_default) + w · LogNormal(mu_prev, sigma_prev)

    where ``(mu_prev, sigma_prev)`` match the previous posterior's mean and sd
    (``_lognormal_params_from_moments``). Cases:

    - ``anchor_prior is None`` or ``weight <= 0``: the default LogNormal.
    - ``weight >= 1``: the previous-posterior LogNormal alone.
    - ``0 < weight < 1``: a two-component ``pm.Mixture``. Both components are
      LogNormal, so they share support and PyMC's log transform.

    Reference: BRD/PRD FR-4.4; ``docs/references/adstock_and_saturation.md`` §7.4.
    """
    if anchor_prior is not None:
        w = float(anchor_prior.weight)
        if w > 0.0:
            mu_prev, sigma_prev = _lognormal_params_from_moments(anchor_prior.mean, anchor_prior.sd)
            if w >= 1.0:
                return pm.LogNormal(name, mu=mu_prev, sigma=sigma_prev)
            return pm.Mixture(
                name,
                w=[1.0 - w, w],
                comp_dists=[
                    pm.LogNormal.dist(mu=mu_default, sigma=sigma_default),
                    pm.LogNormal.dist(mu=mu_prev, sigma=sigma_prev),
                ],
            )
    return pm.LogNormal(name, mu=mu_default, sigma=sigma_default)


def _coefficient_prior_sigma(
    *,
    target_type: str,
    spend: NDArray[np.float64],
    observed_positions: NDArray[np.int64],
    priors: ChannelPriors,
    adstock_family: str,
    ec50: float,
    target_std: float,
    weeks_per_period: float = 1.0,
) -> float:
    """Scale of a channel's default coefficient prior (FR-3.1).

    For a revenue target, the scale that makes the prior mean ROI break-even at
    the prior-median carryover and saturation (``model/priors.py``). Carryover
    runs over every row, as in the model; the ROI uses training rows only.
    Otherwise, and for a channel with no spend, the target's standard deviation.

    ``weeks_per_period`` converts the half-life prior, stated in weeks, to the
    data's rows, as in the model.
    """
    if target_type != "revenue":
        return target_std
    if adstock_family == "weibull":
        adstocked = weibull_adstock(
            spend,
            shape=math.exp(_WEIBULL_SHAPE_PRIOR_MU),
            scale=math.exp(_weibull_scale_prior_mu(priors.half_life_mu)) / weeks_per_period,
        )
    else:
        adstocked = geometric_adstock(
            spend, _decay_per_period(math.exp(priors.half_life_mu), weeks_per_period)
        )
    saturated = hill_saturation(adstocked, ec50=ec50, slope=math.exp(priors.hill_alpha_mu))
    sigma = roi_scaled_coefficient_sigma(spend[observed_positions], saturated[observed_positions])
    return target_std if sigma is None else sigma


def _coefficient_prior(
    pm: Any,
    name: str,
    anchor_prior: Any | None,
    default_sigma: float,
) -> Any:
    """Return the channel coefficient prior in target-units-per-period scale.

    Implements FR-4.4 marginal posterior anchoring for channel coefficients:
    - ``anchor_prior is None`` or ``weight <= 0``: unanchored
      ``HalfNormal(sigma=default_sigma)``.
    - ``weight >= 1``: ``LogNormal(mu_prev, sigma_prev)``.
    - ``0 < weight < 1``: exact two-component ``pm.Mixture`` combining
      ``(1 - w) * HalfNormal(sigma=default_sigma)`` with
      ``w * LogNormal(mu_prev, sigma_prev)``.

    ``(mu_prev, sigma_prev)`` give the LogNormal with exactly the previous
    posterior's mean and sd (``_lognormal_params_from_moments``), as for the
    other anchored parameters. The previous component used to be
    ``TruncatedNormal(mu=prev_mean, sigma=prev_sd, lower=0)``, which does not
    have those moments once the posterior sits within about 2 sd of zero
    (mean 100, sd 100 gave mean 128.8, sd 79.4), so it pulled weakly
    identified channels upward and was tighter than the posterior (#150). No
    truncated normal can match a coefficient of variation above 1, which
    fitted coefficient posteriors do reach; a LogNormal matches any. Both
    components use PyMC's log transform, so the mixture samples on
    ``log(coefficient)``.

    Lift-test calibration is applied separately in ROI units via
    ``_add_lift_test_calibration`` so ROI constraints are never confused with
    target-scale channel coefficients.

    Reference: BRD/PRD FR-4.4; ``docs/references/adstock_and_saturation.md`` §7.4.
    """
    if anchor_prior is not None:
        w = float(anchor_prior.weight)
        if w > 0.0:
            mu_prev, sigma_prev = _lognormal_params_from_moments(anchor_prior.mean, anchor_prior.sd)
            if w >= 1.0:
                return pm.LogNormal(name, mu=mu_prev, sigma=sigma_prev)
            return pm.Mixture(
                name,
                w=[1.0 - w, w],
                comp_dists=[
                    pm.HalfNormal.dist(sigma=default_sigma),
                    pm.LogNormal.dist(mu=mu_prev, sigma=sigma_prev),
                ],
            )
    return pm.HalfNormal(name, sigma=default_sigma)


def _add_lift_test_calibration(
    pm: Any,
    name: str,
    implied_roi: Any,
    lift_prior: Any,
) -> Any:
    """Attach a Gaussian ROI calibration observation from a lift test (FR-1.3, FR-3.3).

    Places ``Normal(mu=implied_roi, sigma=lift_prior.sd_roi, observed=lift_prior.mean_roi)``
    on the model-implied channel ROI ``sum(contribution) / sum(spend)`` over
    the test's periods (``lift_prior`` is a ``LiftTestWindow``) or, for a
    prior without dates, over the full input window. This
    operates in exact dimensionless ROI units regardless of spend or target
    scale and leaves adstock and saturation priors untouched.

    Reference: Jin et al. (2017); Meridian / PyMC-Marketing lift-test
    calibration; BRD/PRD FR-1.3 and FR-3.3.
    """
    return pm.Normal(
        name,
        mu=implied_roi,
        sigma=float(lift_prior.sd_roi),
        observed=float(lift_prior.mean_roi),
    )


def _control_coefficient_prior(pm: Any, name: str, target_std: float) -> Any:
    """Weakly informative Normal prior for a standardized control predictor.

    Controls are z-scored to mean 0, std 1 while the target stays in raw units,
    so the prior scale must be proportional to ``target_std`` (Gelman et al.
    2008) rather than unit scale.
    """
    return pm.Normal(name, mu=0.0, sigma=float(target_std))


def _safe_target_std(values: NDArray[np.float64]) -> float:
    """Return a finite, strictly positive target scale (safe for 1-row or constant targets)."""
    if values.size == 0:
        return 1.0
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    if math.isfinite(std) and std > 0.0:
        return std
    mean_abs = float(abs(np.mean(values)))
    if math.isfinite(mean_abs) and mean_abs > 0.0:
        return mean_abs
    return 1.0


def _log_positive_median(values: NDArray[np.float64]) -> float:
    positive = values[values > 0]
    median = float(np.median(positive)) if positive.size else 1.0
    return float(np.log(max(median, 1e-6)))


def _channel_contribution_summaries(
    posterior: Any,
    model_spec: Any,
    data: pd.DataFrame,
    az: Any,
    *,
    spend_invariant_channels: frozenset[str] | set[str] | None = None,
    observed_mask: NDArray[np.bool_] | None = None,
) -> list[ChannelContributionSummary]:
    channels = list(getattr(model_spec, "channels", []))
    explicit_invariant = (
        set(spend_invariant_channels)
        if spend_invariant_channels is not None
        else set(getattr(model_spec, "spend_invariant_channels", set()) or set())
    )
    totals_by_channel: dict[str, NDArray[np.float64]] = {}
    mean_totals = []
    for channel in channels:
        var_name = f"contribution__{channel.name}"
        if var_name not in posterior:
            continue
        values = np.asarray(posterior[var_name].values)
        flattened = values.reshape(-1, values.shape[-1])
        totals = flattened.sum(axis=1)
        totals_by_channel[channel.name] = totals
        mean_totals.append(float(np.mean(totals)))

    total_media = sum(mean_totals)
    out = []
    for channel in channels:
        totals = totals_by_channel.get(channel.name)
        if totals is None:
            continue
        hdi_low, hdi_high = _hdi_1d(totals, az)
        # Totals and ROI: full input window. Spend bounds and invariance: rows
        # whose targets entered the fit.
        spend = data[channel.name].to_numpy(dtype=np.float64)
        fitted_spend = spend if observed_mask is None else spend[observed_mask]
        total_spend = float(np.sum(spend))
        roi_samples = totals / total_spend if total_spend > 0 else np.zeros_like(totals)
        roi_hdi_low, roi_hdi_high = _hdi_1d(roi_samples, az)
        mean_total = float(np.mean(totals))
        invariant = _is_spend_invariant(channel.name, fitted_spend, explicit_invariant)
        scaled = None if invariant else _scaled_totals(posterior, channel.name)
        mroi_fields: dict[str, Any] = {}
        if scaled is not None and total_spend > 0:
            mroi_samples = marginal_roi(totals, scaled[1.0 + SPEND_STEP], total_spend)
            mroi_low, mroi_high = _hdi_1d(mroi_samples, az)
            mroi_fields = {
                "mroi_mean": float(np.mean(mroi_samples)),
                "mroi_hdi_low": float(mroi_low),
                "mroi_hdi_high": float(mroi_high),
                "mroi_evaluation_spend": total_spend,
                "response_curve": _response_curve(totals, scaled, total_spend, az),
            }
        out.append(
            ChannelContributionSummary(
                channel=channel.name,
                mean_contribution=mean_total,
                hdi_low=float(hdi_low),
                hdi_high=float(hdi_high),
                interval_mass=INTERVAL_MASS,
                share_of_effect=mean_total / total_media if total_media else 0.0,
                roi_mean=float(np.mean(roi_samples)),
                roi_hdi_low=float(roi_hdi_low),
                roi_hdi_high=float(roi_hdi_high),
                observed_spend_min=float(np.min(fitted_spend)) if fitted_spend.size else 0.0,
                observed_spend_max=float(np.max(fitted_spend)) if fitted_spend.size else 0.0,
                spend_invariant=invariant,
                **mroi_fields,
            )
        )
    return out


def _scaled_totals(posterior: Any, channel_name: str) -> dict[float, NDArray[np.float64]] | None:
    """Draws of a channel's total contribution at each scaled-spend factor.

    Returns ``None`` when the posterior doesn't hold them (a spend-invariant
    channel, or a posterior saved before they were recorded).
    """
    out: dict[float, NDArray[np.float64]] = {}
    for index, multiplier in enumerate(_SCALED_SPEND_MULTIPLIERS):
        var_name = f"{_SCALED_TOTAL_PREFIX}{channel_name}__{index}"
        if var_name not in posterior:
            return None
        out[multiplier] = np.asarray(posterior[var_name].values, dtype=np.float64).reshape(-1)
    return out


def _response_curve(
    totals: NDArray[np.float64],
    scaled: dict[float, NDArray[np.float64]],
    total_spend: float,
    az: Any,
) -> list[ResponseCurvePoint]:
    """Contribution and step return at each of ``RESPONSE_CURVE_MULTIPLIERS``."""
    by_level = np.stack([totals if m == 1.0 else scaled[m] for m in RESPONSE_CURVE_MULTIPLIERS])
    returns = step_returns(by_level, RESPONSE_CURVE_MULTIPLIERS, total_spend)
    points = []
    for multiplier, level_totals, level_returns in zip(
        RESPONSE_CURVE_MULTIPLIERS, by_level, returns, strict=True
    ):
        low, high = _hdi_1d(level_totals, az)
        return_low, return_high = _hdi_1d(level_returns, az)
        points.append(
            ResponseCurvePoint(
                spend_multiplier=multiplier,
                total_spend=multiplier * total_spend,
                contribution_mean=float(np.mean(level_totals)),
                contribution_hdi_low=float(low),
                contribution_hdi_high=float(high),
                step_roi_mean=float(np.mean(level_returns)),
                step_roi_hdi_low=float(return_low),
                step_roi_hdi_high=float(return_high),
                interval_mass=INTERVAL_MASS,
            )
        )
    return points


def _overall_roi_summary(
    posterior: Any,
    model_spec: Any,
    data: pd.DataFrame,
    channel_contributions: list[ChannelContributionSummary],
    az: Any,
) -> OverallRoiSummary | None:
    """Average and marginal ROI of all paid media together, per draw.

    The marginal ROI is the return on 1 % more spend on every channel it covers.
    Channels add up in the model, so that is the channels' added contribution
    summed, over their added spend summed. It covers the channels that report
    a marginal ROI.
    """
    reported = {c.channel: c for c in channel_contributions}
    total: NDArray[np.float64] | None = None
    total_spend = 0.0
    added: NDArray[np.float64] | None = None
    mroi_spend = 0.0
    mroi_channels: list[str] = []
    for channel in getattr(model_spec, "channels", []):
        summary = reported.get(channel.name)
        spend = float(np.sum(data[channel.name].to_numpy(dtype=np.float64)))
        if summary is None or spend <= 0:
            continue
        values = np.asarray(posterior[f"contribution__{channel.name}"].values)
        totals = values.reshape(-1, values.shape[-1]).sum(axis=1)
        total = totals if total is None else total + totals
        total_spend += spend
        scaled = _scaled_totals(posterior, channel.name)
        if summary.mroi_mean is None or scaled is None:
            continue
        step_added = scaled[1.0 + SPEND_STEP] - totals
        added = step_added if added is None else added + step_added
        mroi_spend += spend
        mroi_channels.append(channel.name)
    if total is None:
        return None
    roi = total / total_spend
    roi_low, roi_high = _hdi_1d(roi, az)
    mroi_fields: dict[str, Any] = {}
    if added is not None:
        mroi = added / (SPEND_STEP * mroi_spend)
        mroi_low, mroi_high = _hdi_1d(mroi, az)
        mroi_fields = {
            "mroi_mean": float(np.mean(mroi)),
            "mroi_hdi_low": float(mroi_low),
            "mroi_hdi_high": float(mroi_high),
            "mroi_evaluation_spend": mroi_spend,
        }
    return OverallRoiSummary(
        total_spend=total_spend,
        roi_mean=float(np.mean(roi)),
        roi_hdi_low=float(roi_low),
        roi_hdi_high=float(roi_high),
        mroi_channels=mroi_channels,
        interval_mass=INTERVAL_MASS,
        **mroi_fields,
    )


def _convergence_summary(az_summary: Any, idata: Any) -> ConvergenceSummary:
    r_hat = az_summary["r_hat"].dropna() if "r_hat" in az_summary else []
    ess_bulk = az_summary["ess_bulk"].dropna() if "ess_bulk" in az_summary else []
    sample_stats = getattr(idata, "sample_stats", None)
    divergences = 0
    if sample_stats is not None and "diverging" in sample_stats:
        divergences = int(np.asarray(sample_stats["diverging"].values).sum())
    n_chains = int(idata.posterior.sizes.get("chain", 0))
    n_draws = int(idata.posterior.sizes.get("draw", 0))
    return ConvergenceSummary(
        max_r_hat=float(np.max(r_hat)) if len(r_hat) else None,
        min_ess_bulk=float(np.min(ess_bulk)) if len(ess_bulk) else None,
        n_divergences=divergences,
        n_chains=n_chains,
        n_draws=n_draws,
    )


def _in_sample_predictive_summary(
    idata: Any,
    data: pd.DataFrame,
    date_column: str | None,
    az: Any,
) -> PredictiveSummary | None:
    posterior_predictive = getattr(idata, "posterior_predictive", None)
    if posterior_predictive is None or "target" not in posterior_predictive:
        return None
    n_periods = len(data)
    target = np.asarray(posterior_predictive["target"].values).reshape(-1, n_periods)
    mean = target.mean(axis=0)
    hdi = _hdi_2d(target, az)
    if date_column and date_column in data.columns:
        periods = data[date_column].astype(str).tolist()
    else:
        periods = [str(i) for i in range(n_periods)]
    return PredictiveSummary(
        periods=periods,
        mean=mean.tolist(),
        hdi_low=hdi[:, 0].tolist(),
        hdi_high=hdi[:, 1].tolist(),
        interval_mass=INTERVAL_MASS,
        draws=target.tolist(),
    )


def _predictive_summary(
    draws: NDArray[np.float64],
    periods: list[str],
    az: Any,
) -> PredictiveSummary:
    """Build a ``PredictiveSummary`` from a ``(n_draws, n_periods)`` array."""
    hdi = _hdi_2d(draws, az)
    return PredictiveSummary(
        periods=periods,
        mean=draws.mean(axis=0).tolist(),
        hdi_low=hdi[:, 0].tolist(),
        hdi_high=hdi[:, 1].tolist(),
        interval_mass=INTERVAL_MASS,
        draws=draws.tolist(),
    )


def _hdi_1d(values: NDArray[np.float64], az: Any) -> tuple[float, float]:
    """Return the 95% highest-density interval for a 1-D sample array.

    Uses ArviZ's ``hdi`` function, which finds the shortest interval containing
    ``INTERVAL_MASS`` of the posterior mass.  For skewed posteriors (log-normal
    half-life, EC50, slope samples) this differs meaningfully from an equal-
    tailed quantile interval.
    """
    if values.size == 0:
        return 0.0, 0.0
    result = az.hdi(values, hdi_prob=INTERVAL_MASS)
    return float(result[0]), float(result[1])


def _hdi_2d(values: NDArray[np.float64], az: Any) -> NDArray[np.float64]:
    """Return 95% HDI bounds for each column of a 2-D sample matrix.

    Args:
        values: Shape ``(n_samples, n_periods)``.
        az: ArviZ module returned by ``_require_pymc_stack()``.

    Returns:
        Shape ``(n_periods, 2)`` array of ``[hdi_low, hdi_high]`` per period.
    """
    n_periods = values.shape[1]
    out = np.empty((n_periods, 2), dtype=float)
    for i in range(n_periods):
        lo, hi = _hdi_1d(values[:, i], az)
        out[i] = [lo, hi]
    return out


def _optional_summary_value(row: Any, column: str) -> float | None:
    if row is None or column not in row:
        return None
    value = row[column]
    return None if pd.isna(value) else float(value)
