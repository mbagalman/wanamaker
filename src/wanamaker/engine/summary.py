"""Engine-neutral typed posterior summaries.

These types are the stable contract between the engine backend and all
downstream modules (refresh/diff, trust_card, reports, forecast, advisor).
Core modules must depend on these typed summaries rather than reaching
into ``Posterior.raw``, which is engine-specific and opaque.

The raw engine object is still accessible for expert users via
``Posterior.raw``, but it must not appear in any import that crosses the
engine boundary.

All summary types are frozen dataclasses so they can be safely cached,
compared, and serialised to ``summary.json`` in the run artifact.

**Credible interval mass:** All HDI bounds in this module use
``interval_mass = 0.95`` (95%) by default, matching the BRD/PRD acceptance
criteria (FR-3.1) and user-facing wording. Engine backends must compute
intervals at the mass specified in each summary object, not the ArviZ
default of 0.94. Pass ``interval_mass=0.95`` explicitly when calling
``az.hdi`` or the equivalent in the chosen backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParameterSummary:
    """Marginal posterior summary for a single scalar parameter.

    Covers channel-level parameters (ROI coefficient, adstock half-life,
    saturation EC50, saturation slope), baseline, and control coefficients.
    """

    name: str
    """Stable dot-separated identifier, e.g. ``"channel.paid_search.roi"``."""

    mean: float
    sd: float
    hdi_low: float
    """Lower bound of the highest-density interval."""
    hdi_high: float
    """Upper bound of the highest-density interval."""
    interval_mass: float = 0.95
    """Probability mass of the HDI. Must be 0.95 for all v1 outputs (FR-3.1)."""
    r_hat: float | None = None
    """Gelman-Rubin convergence statistic. None if only one chain was run."""
    ess_bulk: float | None = None
    """Bulk effective sample size."""


@dataclass(frozen=True)
class ResponseCurvePoint:
    """A channel's modelled contribution at a multiple of its observed spend.

    Every period's spend is multiplied by ``spend_multiplier`` and the
    contribution recomputed through the fitted adstock and saturation
    (``wanamaker.model.marginal``).
    """

    spend_multiplier: float
    total_spend: float
    """Channel spend over the reporting window at this multiple."""
    contribution_mean: float
    contribution_hdi_low: float
    contribution_hdi_high: float
    step_roi_mean: float
    """Return on the spend added since the previous point (since zero spend
    for the first point): added contribution divided by added spend."""
    step_roi_hdi_low: float
    step_roi_hdi_high: float
    interval_mass: float = 0.95


@dataclass(frozen=True)
class ChannelContributionSummary:
    """Posterior summary of a channel's absolute contribution to the target.

    Used in the executive summary waterfall, scenario comparison, and
    the Experiment Advisor's spend-vs-uncertainty analysis.
    """

    channel: str
    mean_contribution: float
    """Expected contribution in target units (e.g. revenue)."""
    hdi_low: float
    hdi_high: float
    interval_mass: float = 0.95
    """Probability mass of the HDI. Must be 0.95 for all v1 outputs (FR-3.1)."""
    share_of_effect: float = 0.0
    """Mean contribution as a fraction of total media contribution."""
    roi_mean: float = 0.0
    """Expected return per unit of spend."""
    roi_hdi_low: float = 0.0
    roi_hdi_high: float = 0.0
    observed_spend_min: float = 0.0
    """Minimum observed spend per period during the model training window."""
    observed_spend_max: float = 0.0
    """Maximum observed spend per period during the model training window.

    Used by forecast and scenario comparison to flag extrapolation: any
    plan that exceeds ``observed_spend_max`` for this channel is outside
    the range the model has observed and must be visually distinguished
    (FR-5.1) and warned about (FR-5.2).
    """
    spend_invariant: bool = False
    """True when saturation could not be estimated from data (FR-3.2)."""
    mroi_mean: float | None = None
    """Marginal ROI: the return on a further 1 % of spend in every period,
    added contribution divided by added spend (``wanamaker.model.marginal``).
    Lower than ``roi_mean`` when the channel has diminishing returns at its
    observed spend.

    ``None`` when the channel had no spend, when its spend didn't vary (the
    curve's shape then comes from the prior, not the data), or in summaries
    written before this field existed."""
    mroi_hdi_low: float | None = None
    mroi_hdi_high: float | None = None
    mroi_evaluation_spend: float | None = None
    """Channel spend over the reporting window, the level the marginal ROI is
    taken at."""
    response_curve: list[ResponseCurvePoint] | None = None
    """Contribution at fixed multiples of observed spend, lowest first.
    ``None`` in the same cases as ``mroi_mean``."""


@dataclass(frozen=True)
class OverallRoiSummary:
    """Average and marginal ROI of all paid media together.

    The average covers every channel with spend. The marginal ROI is the
    return on a further 1 % of spend on every channel it covers, so it describes
    the next dollar spread across the current mix, not the next dollar on the
    strongest channel. It covers only the channels that report a marginal ROI
    (``mroi_channels``).
    """

    total_spend: float
    roi_mean: float
    roi_hdi_low: float
    roi_hdi_high: float
    mroi_mean: float | None = None
    mroi_hdi_low: float | None = None
    mroi_hdi_high: float | None = None
    mroi_evaluation_spend: float | None = None
    """Spend of the channels in ``mroi_channels`` over the reporting window."""
    mroi_channels: list[str] = field(default_factory=list)
    interval_mass: float = 0.95


@dataclass(frozen=True)
class PredictiveSummary:
    """Posterior predictive summary for a set of time periods.

    Returned by ``Engine.posterior_predictive`` and used by
    ``wanamaker.forecast`` for scenario comparison.
    """

    periods: list[str]
    """ISO-8601 date strings, one per row, matching the input data order."""
    mean: list[float]
    hdi_low: list[float]
    hdi_high: list[float]
    interval_mass: float = 0.95
    """Probability mass of the HDI. Must be 0.95 for all v1 outputs (FR-3.1)."""
    draws: list[list[float]] | None = None
    """Raw posterior predictive draws, shape ``(n_draws, n_periods)``.

    Included so downstream consumers (like risk-adjusted allocation) can compute
    tail risks (e.g. CVaR, P_loss) without dropping back to engine-native code.
    """


@dataclass(frozen=True)
class ForecastLayout:
    """Where a plan sits relative to the fitted data (#162).

    The model predicts a plan as ``[fitted history | gap | plan]``: the fitted
    rows before the plan's first period carry adstock into it, and whole
    periods between the end of the fitted data and the plan's start are
    given zero spend. ``Engine.forecast_layout`` reports that arrangement
    from the same code the forecast uses, without sampling.
    """

    fitted_periods: int
    """Rows in the fitted data."""
    history_periods: int
    """Fitted rows placed before the plan, carrying adstock into it."""
    gap_periods: int
    """Whole periods between the last fitted period and the plan's first,
    forecast with zero spend."""
    placed_by_date: bool
    """``True`` when the plan's dates set its position; ``False`` when the plan
    is undated (or its dates can't be read) and follows the fitted data."""
    fitted_start: str | None = None
    """First fitted period, when the run has dated periods."""
    fitted_end: str | None = None
    """Last fitted period, when the run has dated periods."""
    plan_start: str | None = None
    """The plan's first period, when it was placed by date."""

    @property
    def overlapping_fitted_periods(self) -> int:
        """Fitted rows on or after the plan's start, which the plan replaces."""
        if not self.placed_by_date:
            return 0
        return max(self.fitted_periods - self.history_periods, 0)


@dataclass(frozen=True)
class ConvergenceSummary:
    """Aggregate convergence statistics for a fit.

    Feeds the Trust Card ``convergence`` dimension (FR-5.4).
    """

    max_r_hat: float | None
    """Worst (highest) R-hat across all parameters. Target: < 1.01.
    ``None`` when R-hat is not computable (e.g. single-chain run)."""
    min_ess_bulk: float | None
    """Worst (lowest) bulk ESS across all parameters. Target: > 400.
    ``None`` when ESS is not computable (e.g. single-chain run)."""
    n_divergences: int
    """Number of divergent transitions (NUTS). Target: 0."""
    n_chains: int
    n_draws: int


@dataclass(frozen=True)
class LiftTestWindowSummary:
    """The model's ROI for one lift test, next to the test's result.

    Calibration compares each lift test with the return on spend during the
    test, counted within the test's periods, not the channel's ROI over the
    whole history; the Trust Card's lift-test check reads these rows for the
    same comparison (FR-1.3, FR-3.3).
    """

    channel: str
    test_start: str
    test_end: str
    n_periods: int
    """Periods of the input data that overlap the test."""
    spend: float
    """Channel spend over those periods."""
    roi_mean: float
    """Posterior mean of the contribution that ``spend`` adds within those
    periods (modelled contribution minus the contribution without that
    spend), divided by ``spend``."""
    roi_hdi_low: float
    roi_hdi_high: float
    lift_roi_mean: float
    """The test's ROI estimate."""
    lift_roi_sd: float
    """Standard deviation of the test's ROI estimate."""
    interval_mass: float = 0.95


@dataclass(frozen=True)
class FitWithoutLiftTests:
    """What the same model finds when it isn't shown the lift tests (FR-5.4).

    A calibrated fit is pulled toward its lift tests, so comparing a test
    with that fit can't reveal a conflict: the more precise the test, the
    closer the agreement. This second fit leaves out every lift test, and any
    anchoring to a previous run, whose posterior may already contain the same
    tests. The Trust Card's lift-test check reads it; no reported ROI,
    contribution or forecast does.
    """

    channel_contributions: list[ChannelContributionSummary] = field(default_factory=list)
    lift_test_windows: list[LiftTestWindowSummary] | None = None
    """This fit's ROI over each dated test's periods, one row per test."""
    convergence: ConvergenceSummary | None = None


@dataclass(frozen=True)
class PosteriorSummary:
    """Complete engine-neutral summary of a model fit.

    This is what gets written to ``summary.json`` in the run artifact and
    what all downstream modules consume. Backends produce this; feature
    code consumes it.
    """

    parameters: list[ParameterSummary] = field(default_factory=list)
    channel_contributions: list[ChannelContributionSummary] = field(default_factory=list)
    convergence: ConvergenceSummary | None = None
    in_sample_predictive: PredictiveSummary | None = None
    """Posterior predictive over the reporting window: every period of the
    input data, including any holdout periods. This is the same window that
    ``channel_contributions`` and ROI are summed over, so reports can pair the
    two (e.g. the waterfall baseline) and use it for the period range."""
    holdout_predictive: PredictiveSummary | None = None
    """Out-of-sample posterior predictive over the holdout periods (FR-5.4),
    or ``None`` when no holdout was configured. The Trust Card's holdout
    accuracy dimension reads this field and nothing else."""
    periods: list[str] | None = None
    """Label of every period in the reporting window, in order (the date
    column as text, or row positions ``"0"``, ``"1"``, ... for undated data).
    Refresh uses it to compare two runs' contributions over the periods both
    runs cover. ``None`` in summaries written before this field existed."""
    lift_test_windows: list[LiftTestWindowSummary] | None = None
    """The model's ROI over each dated lift test's periods, one row per test.
    ``None`` when the run had no dated lift tests or was written before this
    field existed."""
    without_lift_tests: FitWithoutLiftTests | None = None
    """The comparison fit for the Trust Card's lift-test check. ``None`` when
    the run had no lift tests or was written before this field existed."""
    overall_roi: OverallRoiSummary | None = None
    """Average and marginal ROI of all paid media together. ``None`` when no
    channel had spend or the summary was written before this field existed."""
