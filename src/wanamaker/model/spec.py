"""Engine-agnostic model specification (FR-3.1, FR-3.4, FR-4.4).

A ``ModelSpec`` is a declarative description of the model: which channels,
which transforms, which priors, and how to run the sampler. It is pure
data — no engine, no sampling. Engines consume it via
``Engine.fit(model_spec, data, seed, runtime_mode)``.

Keeping the spec data-only means the same description can be rendered into
PyMC, NumPyro, or Stan code without leakage between layers.

**Design rules:**

- All types are frozen dataclasses so they are safely hashable, cacheable,
  and comparable.  The "frozen" guarantee covers attribute reassignment;
  mutable containers (``list``, ``dict``) used as field types are frozen
  references, not deeply immutable.  Callers must not mutate the contents
  after construction.
- ``ModelSpec`` carries *resolved* state: priors are already looked up,
  channel categories are already validated, the runtime mode is already
  set.  Building a ``ModelSpec`` from raw config is the responsibility of
  the config → model wiring layer, not of this module.
- Optional fields default to ``None`` or empty containers so a
  ``ModelSpec`` can be constructed incrementally for tests without
  specifying every field.

**Field summary:**

    channels           Per-channel structural description
    target_column      Target metric column name (required)
    date_column        Date column name (required)
    control_columns    Non-media predictor column names
    frequency          Temporal resolution; ``"weekly"`` only in v1
    channel_priors     Per-channel prior overrides (empty = use defaults)
    lift_test_priors   Informative ROI priors from lift test CSVs
    holdout_config     Hold-out window for Trust Card accuracy
    seasonality        Fourier seasonality / trend treatment
    anchor_priors      Mixture priors for refresh posterior anchoring
    spend_invariant_channels  Channels with no spend variation
    runtime_mode       Sampler effort tier (quick / standard / full)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from wanamaker.model.priors import ChannelPriors

# ---------------------------------------------------------------------------
# Per-channel structural spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelSpec:
    """Structural description of a single media channel.

    Attributes:
        name: Column name in the input data frame.
        category: One of the 10 strings in
            ``wanamaker.data.taxonomy.DEFAULT_CHANNEL_CATEGORIES``.
            Used to look up default priors when ``channel_priors`` does
            not contain an entry for this channel.
        adstock_family: Which carryover family to use. ``"geometric"``
            (default) uses a single decay parameter; ``"weibull"`` uses
            the two-parameter Weibull adstock defined in
            ``wanamaker.transforms.adstock``.
    """

    name: str
    category: str
    adstock_family: Literal["geometric", "weibull"] = "geometric"


# ---------------------------------------------------------------------------
# Lift-test calibration prior (FR-1.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiftTestWindow:
    """One lift test's result and the dates it ran (FR-1.3).

    The engine calibrates against the return on the spend in the periods that
    overlap ``[test_start, test_end]``, counted within those periods: the
    modelled contribution there, minus what it would have been without that
    spend, divided by that spend. Carryover from earlier spend is therefore
    left out, and so is any effect after ``test_end``. With long carryover
    this is well below the channel's ROI over the whole history.

    Attributes:
        test_start: First day of the test, ``YYYY-MM-DD``.
        test_end: Last day of the test (inclusive), ``YYYY-MM-DD``.
        mean_roi: The test's ROI estimate, counting only the effect measured
            from ``test_start`` to ``test_end``.
        sd_roi: Standard deviation of that estimate. Must be positive.
    """

    test_start: str
    test_end: str
    mean_roi: float
    sd_roi: float

    def __post_init__(self) -> None:
        """Validate the window and its uncertainty."""
        if not math.isfinite(self.sd_roi) or self.sd_roi <= 0.0:
            raise ValueError(f"sd_roi must be strictly positive; got {self.sd_roi!r}")
        if self.test_end < self.test_start:
            raise ValueError(f"test_end {self.test_end!r} is before test_start {self.test_start!r}")


@dataclass(frozen=True)
class LiftPrior:
    """Informative ROI calibration constraint derived from lift test results.

    Each test in ``windows`` adds a Gaussian observation of the model's
    return on spend during that test (see ``LiftTestWindow``), centred at the
    test's estimate with the test's standard deviation. ``mean_roi`` and ``sd_roi`` are the
    precision-weighted pool of those tests, kept for summaries; the
    calibration itself uses each window separately. A prior with no
    ``windows`` (built directly through the Python API) calibrates the
    ROI over the full input window instead. Adstock and saturation
    parameters continue to use their configured priors.

    Reference: FR-1.3, FR-3.3 — lift-test calibration.

    Attributes:
        mean_roi: Point estimate of revenue per unit of spend from the
            lift test (e.g. ``roi_estimate``).
        sd_roi: Standard deviation of the ROI estimate from the lift test.
            Wider intervals result in a less informative calibration
            constraint. Must be strictly positive.
        confidence: Nominal confidence level of the lift test interval
            (e.g. 0.95).  Stored for auditing; not used directly (``sd_roi``
            already encodes the uncertainty).
        n_tests: Number of underlying lift-test rows that contributed to
            this prior. ``1`` for a single-test prior. When multiple
            tests for the same channel are pooled (#78), this records
            how many rows the precision-weighted pool consumed so the
            Trust Card calibration message can report the right total.
        windows: The individual tests and their dates, one per lift-test
            row. Empty for priors without test dates.
    """

    mean_roi: float
    sd_roi: float
    confidence: float = 0.95
    n_tests: int = 1
    windows: tuple[LiftTestWindow, ...] = ()

    def __post_init__(self) -> None:
        """Validate lift-prior uncertainty."""
        if not math.isfinite(self.sd_roi) or self.sd_roi <= 0.0:
            raise ValueError(f"sd_roi must be strictly positive; got {self.sd_roi!r}")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(f"confidence must be in (0, 1); got {self.confidence!r}")
        if self.n_tests < 1:
            raise ValueError(f"n_tests must be >= 1; got {self.n_tests!r}")


# ---------------------------------------------------------------------------
# Hold-out configuration (for Trust Card accuracy, FR-5.4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldoutConfig:
    """Hold-out period excluded from fitting and used for accuracy evaluation.

    The engine withholds observations in ``[start_date, end_date]`` from
    the likelihood during sampling.  After fitting, the posterior predictive
    over this window is compared to actual values to produce the out-of-sample
    MAPE / coverage statistics in the Trust Card.

    Both dates are ISO-8601 strings (``YYYY-MM-DD``) matching the values in
    the ``date_column`` of the input data.

    Attributes:
        start_date: First date of the hold-out window (inclusive).
        end_date: Last date of the hold-out window (inclusive).
    """

    start_date: str
    end_date: str


# ---------------------------------------------------------------------------
# Seasonality specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeasonalitySpec:
    """Trend and seasonality treatment applied to the model intercept.

    Wanamaker v1 supports two optional adjustments to the additive baseline:

    1. **Fourier seasonality** — a sum of ``fourier_order`` sine / cosine
       pairs at the specified annual period, capturing repeating
       within-year patterns (holiday lift, summer trough, etc.).
       Setting ``fourier_order = 0`` disables seasonality.

    2. **Linear trend** — a linear time index term.  Useful when the target
       series shows a sustained upward or downward trend over the training
       window.  Off by default here, but the YAML config turns it on
       (``wanamaker.config.SeasonalityConfig``).

    Reference: standard Bayesian time-series decomposition; see also
    Prophet (Taylor & Letham, 2018) for the Fourier seasonality formulation.

    Attributes:
        fourier_order: Number of Fourier (sine/cosine) pairs for annual
            seasonality.  0 = no seasonality term.  Values of 2–6 are
            typical for weekly data.
        period_weeks: Seasonality period in weeks.  Defaults to 365.25/7
            ≈ 52.18 for annual seasonality on weekly data.
        include_trend: If ``True``, add a linear trend term to the baseline.
    """

    fourier_order: int = 2
    period_weeks: float = 365.25 / 7.0  # ≈ 52.18 weeks
    include_trend: bool = False


# ---------------------------------------------------------------------------
# Refresh posterior anchoring (FR-4.4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchoredPrior:
    """Single-parameter mixture prior for refresh posterior anchoring.

    Implements the posterior anchoring formula from FR-4.4::

        Prior_new(θ) = (1 - weight) · Prior_default(θ)
                     + weight · Normal(mean, sd)

    where ``mean`` and ``sd`` are taken from the previous run's
    ``ParameterSummary`` for the same parameter, and ``weight`` is the
    global anchoring strength configured by the user (default 0.3 per
    FR-4.4; see issue #18 for tuning).

    The ``anchor_priors`` dict on ``ModelSpec`` is keyed by the stable
    parameter name from ``ParameterSummary.name`` (e.g.
    ``"channel.paid_search.half_life"``).  The engine is responsible for
    translating this mixture into its native prior syntax.

    Attributes:
        mean: Posterior mean from the previous run.
        sd: Posterior standard deviation from the previous run.
        weight: Mixture weight for the previous posterior component.
            Must be in ``[0, 1]``. 0 = no anchoring; 1 = full anchoring.
    """

    mean: float
    sd: float
    weight: float


# ---------------------------------------------------------------------------
# Top-level model specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Complete engine-agnostic model specification.

    This is the single object passed to ``Engine.fit``.  It carries
    everything the engine needs to build the probabilistic program.

    **Required fields:** ``channels``, ``target_column``, ``date_column``.

    All other fields have sensible defaults so tests and interactive use
    can construct minimal specs without specifying every option.

    Attributes:
        channels: Ordered list of media channels to include in the model.
            At least one channel is required for a meaningful fit.
        target_column: Name of the column in the input data frame that
            contains the target metric (e.g. ``"revenue"``).
        date_column: Name of the date column in the input data frame.
            The column must be parseable by ``pd.to_datetime``.
        control_columns: Non-media predictor column names (e.g. promotions,
            holiday flags, macroeconomic controls).
        frequency: Temporal resolution.  ``"weekly"`` is the only supported
            value in v1 and is not read by the engine: the engine takes the
            row length from the dates and converts the week-based half-life
            priors to it (issue #153).
        channel_priors: Per-channel prior overrides.  Keys are channel
            *names* (matching ``ChannelSpec.name``).  If a channel is
            absent from this dict the engine falls back to
            ``default_priors_for_category(channel.category)``.
        target_type: ``"revenue"`` when the target is money in the same units
            as spend, so a channel's prior can be set on its ROI; ``"other"``
            for conversions or leads, where ROI has no natural scale.
        lift_test_priors: Informative ROI priors from lift tests, keyed by
            channel name.  Each test enters the fit as an observation of the
            channel's ROI (FR-3.3); the coefficient, adstock and saturation
            priors stay as they are.
        holdout_config: Optional hold-out window for Trust Card out-of-
            sample accuracy evaluation.  ``None`` means no holdout.
        seasonality: Optional Fourier seasonality and/or linear trend.
            ``None`` means no seasonality adjustment.
        anchor_priors: Parameter-level mixture priors for refresh posterior
            anchoring (FR-4.4).  Keys are stable parameter names from
            ``ParameterSummary.name``.  ``None`` means a fresh fit with no
            anchoring (first run, or explicit override).
        spend_invariant_channels: Set of channel names where spend has
            insufficient variation to estimate saturation.  The engine fixes
            Hill parameters at their prior medians for these channels and
            flags them in the Trust Card (FR-3.2).
        runtime_mode: Sampler effort tier.  One of ``"quick"``,
            ``"standard"`` (default), or ``"full"``.  Passed through to
            the engine backend; see ``engine/pymc.py`` for the mapping to
            concrete sampler settings.
    """

    # -- Required ---------------------------------------------------------
    channels: list[ChannelSpec]
    target_column: str
    date_column: str

    # -- Optional with defaults -------------------------------------------
    control_columns: list[str] = field(default_factory=list)
    target_type: Literal["revenue", "other"] = "revenue"
    frequency: Literal["weekly"] = "weekly"
    channel_priors: dict[str, ChannelPriors] = field(default_factory=dict)
    lift_test_priors: dict[str, LiftPrior] = field(default_factory=dict)
    holdout_config: HoldoutConfig | None = None
    seasonality: SeasonalitySpec | None = None
    anchor_priors: dict[str, AnchoredPrior] | None = None
    spend_invariant_channels: set[str] = field(default_factory=set)
    runtime_mode: str = "standard"
