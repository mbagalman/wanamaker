"""Trust Card computation (FR-5.4).

This module converts completed fit artifacts into the six v1 Trust Card
dimensions. It is deliberately deterministic and template-friendly: every
dimension returns a status plus a plain-English explanation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ConvergenceSummary,
    FitWithoutLiftTests,
    LiftTestWindowSummary,
    PosteriorSummary,
)
from wanamaker.model.spec import LiftPrior
from wanamaker.refresh.classify import unexplained_fraction, weakly_identified_count
from wanamaker.refresh.diff import RefreshDiff
from wanamaker.spend_variation import SPEND_LOW_VARIATION_CV
from wanamaker.trust_card.card import NOT_EVALUATED, TrustCard, TrustDimension, TrustStatus

CONVERGENCE_RHAT_PASS = 1.01
CONVERGENCE_RHAT_MODERATE = 1.05
CONVERGENCE_ESS_PASS = 400.0
CONVERGENCE_ESS_MODERATE = 100.0
HOLDOUT_WAPE_PASS = 0.10
HOLDOUT_WAPE_MODERATE = 0.20
REFRESH_UNEXPLAINED_PASS = 0.10
REFRESH_UNEXPLAINED_MODERATE = 0.25
PRIOR_SHIFT_PASS = 0.10
PRIOR_SHIFT_MODERATE = 0.25
SPEND_CV_THRESHOLD = SPEND_LOW_VARIATION_CV
# Largest share of divergent draws at which a fit is still usable: above it,
# convergence is rated weak, and the fit without lift tests is not compared.
# Any divergence can signal bias, which is why "pass" needs none. But a zero
# limit here would treat most real fits as unusable: on the calibration
# benchmark, fits with up to 0.4% divergent draws gave the same 95% ROI ranges
# as fits with none (target_accept 0.99).
CONVERGENCE_MAX_DIVERGENCE_RATE = 0.02
COMPARISON_MAX_DIVERGENCE_RATE = CONVERGENCE_MAX_DIVERGENCE_RATE
NORMAL_95_Z = 1.959963984540054


@dataclass(frozen=True)
class PriorSensitivityResult:
    """Summary of a prior-sensitivity refit.

    ``max_relative_shift`` is the largest posterior mean movement observed
    under a prior perturbation, expressed relative to the original posterior
    magnitude. For example, ``0.12`` means the largest movement was 12%.
    """

    max_relative_shift: float


def build_trust_card(
    summary: PosteriorSummary,
    *,
    holdout_actuals: Sequence[float] | None = None,
    refresh_diff: RefreshDiff | None = None,
    prior_sensitivity: PriorSensitivityResult | float | None = None,
    spend_cv_by_channel: Mapping[str, float] | None = None,
    lift_test_priors: Mapping[str, LiftPrior] | None = None,
    spend_by_channel: Mapping[str, float] | None = None,
    validation_skipped: bool = False,
    refreshed_from: str | None = None,
) -> TrustCard:
    """Build a v1 Trust Card from completed fit artifacts.

    Args:
        summary: Engine-neutral posterior summary from the completed fit.
        holdout_actuals: Actual target values for the same periods as
            ``summary.holdout_predictive``.
        refresh_diff: Optional diff against a previous run. When absent, the
            refresh-stability dimension is omitted.
        prior_sensitivity: Optional prior sensitivity result. When absent, the
            dimension is included as ``moderate`` because the check has not yet
            been run.
        spend_cv_by_channel: Optional coefficient of variation by channel,
            usually from the data diagnostic.
        lift_test_priors: Optional lift-test priors keyed by channel. When
            absent or empty, the lift-test consistency dimension is omitted.
        spend_by_channel: Optional total spend per channel. Used to calculate
            the percentage of media spend covered by lift tests.
        validation_skipped: When ``True`` (the run used ``--skip-validation``),
            includes a ``weak`` ``data_validation`` dimension flagging that
            pre-fit readiness checks were bypassed (FR-2.4).
        refreshed_from: The previous run's ID when this run is a refresh.
            With no ``refresh_diff``, refresh stability is then included as
            not evaluated instead of omitted.

    Returns:
        Trust card with deterministic v1 dimensions.
    """
    dimensions = [
        convergence_dimension(summary),
        holdout_accuracy_dimension(summary, holdout_actuals),
        prior_sensitivity_dimension(prior_sensitivity),
        saturation_identifiability_dimension(summary.channel_contributions, spend_cv_by_channel),
    ]

    if refresh_diff is not None:
        dimensions.append(refresh_stability_dimension(refresh_diff))
    elif refreshed_from is not None:
        dimensions.append(refresh_stability_not_evaluated_dimension(refreshed_from or None))
    if lift_test_priors:
        dimensions.append(
            lift_test_consistency_dimension(
                summary.channel_contributions,
                lift_test_priors,
                spend_by_channel,
                lift_test_windows=summary.lift_test_windows,
                without_lift_tests=summary.without_lift_tests,
            )
        )
    if validation_skipped:
        dimensions.append(
            TrustDimension(
                name="data_validation",
                status=TrustStatus.WEAK,
                explanation=(
                    "Pre-fit data readiness validation was bypassed (--skip-validation). "
                    "Inspect data quality before using these results for decisions."
                ),
            )
        )

    return TrustCard(dimensions=dimensions)


def convergence_dimension(summary: PosteriorSummary) -> TrustDimension:
    """Assess sampler convergence from ``ConvergenceSummary``."""
    convergence = summary.convergence
    if convergence is None:
        return TrustDimension(
            name="convergence",
            status=TrustStatus.WEAK,
            explanation="Convergence diagnostics are missing.",
        )

    r_hat = convergence.max_r_hat
    ess = convergence.min_ess_bulk
    divergences = convergence.n_divergences

    if r_hat is None or ess is None:
        return TrustDimension(
            name="convergence",
            status=TrustStatus.MODERATE,
            explanation="R-hat or ESS was not available; review sampler output manually.",
        )

    stats = f"max R-hat {r_hat:.3f}, min ESS {ess:.0f}, {_divergence_text(convergence)}"

    if r_hat < CONVERGENCE_RHAT_PASS and ess > CONVERGENCE_ESS_PASS and divergences == 0:
        return TrustDimension(
            name="convergence",
            status=TrustStatus.PASS,
            explanation=f"Sampler diagnostics passed: {stats}.",
        )

    if (
        r_hat <= CONVERGENCE_RHAT_MODERATE
        and ess >= CONVERGENCE_ESS_MODERATE
        and _divergence_rate(convergence) <= CONVERGENCE_MAX_DIVERGENCE_RATE
    ):
        return TrustDimension(
            name="convergence",
            status=TrustStatus.MODERATE,
            explanation=f"Sampler diagnostics are mixed: {stats}.",
        )

    return TrustDimension(
        name="convergence",
        status=TrustStatus.WEAK,
        explanation=f"Sampler diagnostics are weak: {stats}.",
    )


def _divergence_rate(convergence: ConvergenceSummary) -> float:
    """Share of all post-warmup draws that were divergent.

    With no draw count recorded, any divergence counts as over the limit.
    """
    draws = convergence.n_chains * convergence.n_draws
    if draws <= 0:
        return 0.0 if convergence.n_divergences == 0 else 1.0
    return convergence.n_divergences / draws


def _divergence_text(convergence: ConvergenceSummary) -> str:
    """``"divergences 12 (0.3% of draws)"``, or just the count without draws."""
    count = convergence.n_divergences
    if count == 0 or convergence.n_chains * convergence.n_draws <= 0:
        return f"divergences {count}"
    return f"divergences {count} ({_divergence_rate(convergence):.1%} of draws)"


def holdout_accuracy_dimension(
    summary: PosteriorSummary,
    actuals: Sequence[float] | None,
) -> TrustDimension:
    """Assess held-out predictive accuracy using WAPE.

    Reads only ``summary.holdout_predictive``. In-sample predictions are fit
    to the same observations they would be scored against, so they are never
    treated as holdout evidence.
    """
    predictive = summary.holdout_predictive
    if predictive is not None and actuals is None:
        return TrustDimension(
            name="holdout_accuracy",
            status=TrustStatus.MODERATE,
            explanation=(
                "Not evaluated: this run forecast a holdout period, but the actual "
                "values for those weeks could not be read from the input data, so the "
                "forecasts were not scored. Counted as moderate as a precaution, not as "
                "a finding. Check that the input CSV's dates match the run's holdout "
                "weeks."
            ),
            incomplete_check=NOT_EVALUATED,
        )
    if predictive is None or actuals is None:
        return TrustDimension(
            name="holdout_accuracy",
            status=TrustStatus.MODERATE,
            explanation=(
                "Not evaluated: this run had no holdout period, so accuracy on "
                "weeks the model did not see was not measured. Counted as moderate "
                "as a precaution, not as a finding. Set a holdout window in the config "
                "to evaluate it."
            ),
            incomplete_check=NOT_EVALUATED,
        )

    y_true = np.asarray(actuals, dtype=float)
    y_pred = np.asarray(predictive.mean, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            "holdout_actuals must have the same length as PredictiveSummary.mean "
            f"({len(y_true)} != {len(y_pred)})"
        )
    denominator = float(np.sum(np.abs(y_true)))
    if denominator == 0.0:
        return TrustDimension(
            name="holdout_accuracy",
            status=TrustStatus.MODERATE,
            explanation=(
                "Inconclusive: holdout actuals sum to zero, so WAPE is undefined. "
                "Counted as moderate as a precaution, not as a finding."
            ),
            incomplete_check="inconclusive",
        )

    wape = float(np.sum(np.abs(y_true - y_pred)) / denominator)
    if wape <= HOLDOUT_WAPE_PASS:
        status = TrustStatus.PASS
    elif wape <= HOLDOUT_WAPE_MODERATE:
        status = TrustStatus.MODERATE
    else:
        status = TrustStatus.WEAK

    return TrustDimension(
        name="holdout_accuracy",
        status=status,
        explanation=f"Holdout WAPE is {wape:.1%}.",
    )


def refresh_stability_not_evaluated_dimension(previous_run_id: str | None) -> TrustDimension:
    """Refresh stability for a refreshed run whose diff can't be read.

    A refresh run always writes ``refresh_diff.json``. When it is missing,
    the check is kept on the card as not evaluated instead of dropped, so
    the card is never cleaner than the evidence (#161).
    """
    source = f" from run {previous_run_id}" if previous_run_id else ""
    return TrustDimension(
        name="refresh_stability",
        status=TrustStatus.MODERATE,
        explanation=(
            f"Not evaluated: this run was refreshed{source}, but its refresh diff "
            "(refresh_diff.json) is missing, so how far the estimates moved was not "
            "checked. Counted as moderate as a precaution, not as a finding. Restore "
            "the file or re-run 'wanamaker refresh'."
        ),
        incomplete_check=NOT_EVALUATED,
    )


def refresh_stability_dimension(refresh_diff: RefreshDiff) -> TrustDimension:
    """Assess refresh stability from the fraction of unexplained movements."""
    fraction = unexplained_fraction(refresh_diff.movements)
    n_movements = len(refresh_diff.movements)

    if fraction <= REFRESH_UNEXPLAINED_PASS:
        status = TrustStatus.PASS
    elif fraction <= REFRESH_UNEXPLAINED_MODERATE:
        status = TrustStatus.MODERATE
    else:
        status = TrustStatus.WEAK

    explanation = f"{fraction:.1%} of {n_movements} parameter movement(s) were unexplained."
    n_weak = weakly_identified_count(refresh_diff.movements)
    if n_weak:
        explanation += (
            f" {n_weak} of the compared estimate(s) are weakly identified (interval wider "
            "than the estimate itself); this is reported for context and does not excuse "
            "a movement."
        )

    return TrustDimension(
        name="refresh_stability",
        status=status,
        explanation=explanation,
    )


def prior_sensitivity_dimension(
    prior_sensitivity: PriorSensitivityResult | float | None,
) -> TrustDimension:
    """Assess posterior stability under perturbed priors."""
    if prior_sensitivity is None:
        return TrustDimension(
            name="prior_sensitivity",
            status=TrustStatus.MODERATE,
            explanation=(
                "Not evaluated: this version of Wanamaker does not yet run the "
                "prior-sensitivity check. Counted as moderate as a precaution, not "
                "as a finding."
            ),
            incomplete_check=NOT_EVALUATED,
        )

    shift = (
        float(prior_sensitivity.max_relative_shift)
        if isinstance(prior_sensitivity, PriorSensitivityResult)
        else float(prior_sensitivity)
    )

    if shift <= PRIOR_SHIFT_PASS:
        status = TrustStatus.PASS
    elif shift <= PRIOR_SHIFT_MODERATE:
        status = TrustStatus.MODERATE
    else:
        status = TrustStatus.WEAK

    return TrustDimension(
        name="prior_sensitivity",
        status=status,
        explanation=f"Maximum posterior shift under prior perturbation was {shift:.1%}.",
    )


def saturation_identifiability_dimension(
    channel_contributions: Sequence[ChannelContributionSummary],
    spend_cv_by_channel: Mapping[str, float] | None,
) -> TrustDimension:
    """Assess whether channel saturation can be learned from observed spend."""
    fixed_channels = []
    low_variation_channels = []
    moderate_channels = []
    cv_by_channel = spend_cv_by_channel or {}

    for contribution in channel_contributions:
        cv = cv_by_channel.get(contribution.channel)
        if contribution.spend_invariant:
            fixed_channels.append(contribution.channel)
        elif cv is not None and cv < SPEND_CV_THRESHOLD:
            low_variation_channels.append(contribution.channel)
        elif cv is None:
            moderate_channels.append(contribution.channel)

    weak_channels = fixed_channels + low_variation_channels
    if weak_channels:
        names = ", ".join(sorted(weak_channels))
        details = []
        if fixed_channels:
            details.append(
                f"Spend was nearly constant for {', '.join(sorted(fixed_channels))}, so the "
                "curve was not estimated; it is fixed at the prior."
            )
        if low_variation_channels:
            details.append(
                f"Spend varied little for {', '.join(sorted(low_variation_channels))} "
                f"(coefficient of variation below {SPEND_CV_THRESHOLD:.2f}), so the curve "
                "was estimated but rests mostly on the prior."
            )
        return TrustDimension(
            name="saturation_identifiability",
            status=TrustStatus.WEAK,
            explanation=(
                f"Saturation is weakly identified for: {names}. "
                "Spend variation is too limited to estimate curve shape from data. "
                + " ".join(details)
            ),
        )

    if moderate_channels:
        return TrustDimension(
            name="saturation_identifiability",
            status=TrustStatus.MODERATE,
            explanation=(
                "Spend variation diagnostics were unavailable for "
                f"{len(moderate_channels)} channel(s); identifiability is only partially assessed."
            ),
        )

    return TrustDimension(
        name="saturation_identifiability",
        status=TrustStatus.PASS,
        explanation="All channel spend series have enough variation for saturation checks.",
    )


def _lift_agreement(
    roi_mean: float,
    roi_low: float,
    roi_high: float,
    lift_mean: float,
    lift_sd: float,
) -> str:
    """Classify a posterior ROI against a lift test's 95% interval.

    Returns ``"conflict"`` when the intervals don't overlap, ``"lower"`` or
    ``"higher"`` when they overlap but the posterior mean is outside the
    test's interval, and ``"consistent"`` otherwise.
    """
    lift_low = lift_mean - NORMAL_95_Z * lift_sd
    lift_high = lift_mean + NORMAL_95_Z * lift_sd
    if not (roi_low <= lift_high and lift_low <= roi_high):
        return "conflict"
    if roi_mean < lift_low:
        return "lower"
    if roi_mean > lift_high:
        return "higher"
    return "consistent"


def _conflicts_without_tests(
    channel: str, prior: LiftPrior, comparison: FitWithoutLiftTests
) -> list[str] | None:
    """Describe each of a channel's tests that the fit without tests contradicts.

    A test is contradicted when its 95% interval and that fit's 95% ROI
    interval don't overlap. When the two are similarly wide this asks for
    more than a 5% test would: about 2.8 standard errors apart.

    Returns ``None`` when the comparison fit has no ROI for the channel.
    """
    ranges: list[tuple[float, float, float, float, float]]
    if prior.windows:
        ranges = [
            (row.roi_mean, row.roi_hdi_low, row.roi_hdi_high, row.lift_roi_mean, row.lift_roi_sd)
            for row in comparison.lift_test_windows or ()
            if row.channel == channel
        ]
    else:
        ranges = [
            (row.roi_mean, row.roi_hdi_low, row.roi_hdi_high, prior.mean_roi, prior.sd_roi)
            for row in comparison.channel_contributions
            if row.channel == channel
        ]
    if not ranges:
        return None
    return [
        f"ROI {low:.2f} to {high:.2f} against the test's "
        f"{lift_mean - NORMAL_95_Z * lift_sd:.2f} to {lift_mean + NORMAL_95_Z * lift_sd:.2f}"
        for mean, low, high, lift_mean, lift_sd in ranges
        if _lift_agreement(mean, low, high, lift_mean, lift_sd) == "conflict"
    ]


def _comparison_fit_reliable(comparison: FitWithoutLiftTests) -> bool:
    """Whether the fit without tests is sound enough to compare against."""
    convergence = comparison.convergence
    if convergence is None:
        return False
    return (
        _divergence_rate(convergence) <= COMPARISON_MAX_DIVERGENCE_RATE
        and convergence.max_r_hat is not None
        and convergence.min_ess_bulk is not None
        and convergence.max_r_hat <= CONVERGENCE_RHAT_MODERATE
        and convergence.min_ess_bulk >= CONVERGENCE_ESS_MODERATE
    )


def _has_overlapping_tests(prior: LiftPrior) -> bool:
    """Whether any two of a channel's dated tests share at least one day."""
    windows = sorted(prior.windows, key=lambda window: window.test_start)
    latest_end = ""
    for window in windows:
        if latest_end and window.test_start <= latest_end:
            return True
        latest_end = max(latest_end, window.test_end)
    return False


def lift_test_consistency_dimension(
    channel_contributions: Sequence[ChannelContributionSummary],
    lift_test_priors: Mapping[str, LiftPrior],
    spend_by_channel: Mapping[str, float] | None = None,
    *,
    lift_test_windows: Sequence[LiftTestWindowSummary] | None = None,
    without_lift_tests: FitWithoutLiftTests | None = None,
) -> TrustDimension:
    """Compare posterior ROI intervals to supplied lift-test estimates.

    A dated lift test is compared with the model's return on spend during
    the test (``lift_test_windows``), the same quantity the fit was calibrated
    to. That comparison is in-sample: it shows whether the model settled on the
    test, not whether the test fits the rest of the evidence. For that, each
    test is also compared with a fit that never saw any lift test
    (``without_lift_tests``); intervals that don't overlap make the dimension
    weak, however closely the calibrated model follows the test. If that fit
    isn't reliable, it can't show a conflict or rule one out, and the
    dimension is at best moderate. Runs from before this
    check have no such fit, and the explanation says so. A channel with
    several tests takes its worst result: any conflict, then any pull lower
    or higher. A prior without dates, or a summary
    written before window calibration (``lift_test_windows`` is ``None``),
    is compared with the channel's ROI over the full input window, which is
    what those fits were calibrated to.
    """
    contributions = {contribution.channel: contribution for contribution in channel_contributions}
    windows_by_channel: dict[str, list[LiftTestWindowSummary]] = {}
    for row in lift_test_windows or ():
        windows_by_channel.setdefault(row.channel, []).append(row)
    missing = []
    consistent = []
    pulled_lower = []
    pulled_higher = []
    split = []
    conflicts = []
    contradicted = []
    clear = []
    # A comparison fit that isn't reliable can neither show a conflict nor
    # rule one out, so its intervals aren't read at all.
    comparison = (
        without_lift_tests
        if without_lift_tests is not None and _comparison_fit_reliable(without_lift_tests)
        else None
    )
    unchecked = without_lift_tests is not None and comparison is None

    total_spend = sum(spend_by_channel.values()) if spend_by_channel else None
    calibrated_spend = 0.0

    for channel, prior in lift_test_priors.items():
        if spend_by_channel and channel in spend_by_channel:
            calibrated_spend += spend_by_channel[channel]

        if prior.windows and lift_test_windows is not None:
            # Dated tests: compare each with the quantity it calibrated.
            # Runs fit before window calibration have no window rows; they
            # were calibrated over the full window and are compared there.
            rows = windows_by_channel.get(channel, [])
            if not rows:
                missing.append(channel)
                continue
            results = {
                _lift_agreement(
                    row.roi_mean,
                    row.roi_hdi_low,
                    row.roi_hdi_high,
                    row.lift_roi_mean,
                    row.lift_roi_sd,
                )
                for row in rows
            }
        else:
            contribution = contributions.get(channel)
            if contribution is None:
                missing.append(channel)
                continue
            results = {
                _lift_agreement(
                    contribution.roi_mean,
                    contribution.roi_hdi_low,
                    contribution.roi_hdi_high,
                    prior.mean_roi,
                    prior.sd_roi,
                )
            }

        if comparison is not None:
            found = _conflicts_without_tests(channel, prior, comparison)
            if found:
                contradicted.append(
                    f"{channel} conflicts with what the model finds without the tests "
                    f"({'; '.join(found)})"
                )
                continue
            if found is None:
                unchecked = True
            else:
                clear.append(channel)

        if "conflict" in results:
            conflicts.append(channel)
        elif {"lower", "higher"} <= results:
            split.append(channel)
        elif "lower" in results:
            pulled_lower.append(channel)
        elif "higher" in results:
            pulled_higher.append(channel)
        else:
            consistent.append(channel)

    # ``n_tests`` is the number of underlying lift-test rows that
    # contributed to each prior — typically 1, but >1 when multiple
    # tests for the same channel were pooled (#78). Summing across
    # priors gives the right total for the "Calibrated with N lift tests"
    # message regardless of how many channels were calibrated.
    num_tests = sum(prior.n_tests for prior in lift_test_priors.values())
    coverage_str = ""
    if total_spend and total_spend > 0:
        coverage_pct = calibrated_spend / total_spend
        coverage_str = (
            f", on channels that make up {coverage_pct:.0%} of media spend "
            "(all weeks, not just the test weeks)"
        )

    base_explanation = (
        f"Calibrated with {num_tests} lift test{'s' if num_tests != 1 else ''}{coverage_str}."
    )

    parts = []
    if consistent:
        num_consistent = len(consistent)
        verb = "agrees" if num_consistent == 1 else "agree"
        parts.append(
            f"{num_consistent} channel{'s' if num_consistent != 1 else ''} "
            f"{verb} with experiment evidence"
        )
    if pulled_lower:
        names = ", ".join(sorted(pulled_lower))
        parts.append(
            f"{names} {'was' if len(pulled_lower) == 1 else 'were'} pulled lower "
            "and should be treated as experiment-led"
        )
    if pulled_higher:
        names = ", ".join(sorted(pulled_higher))
        parts.append(
            f"{names} {'was' if len(pulled_higher) == 1 else 'were'} pulled higher "
            "and should be treated as experiment-led"
        )
    if split:
        names = ", ".join(sorted(split))
        parts.append(
            f"{names} {'sits' if len(split) == 1 else 'sit'} below one test and above another, "
            "so the tests pull in different directions"
        )
    if conflicts:
        names = ", ".join(sorted(conflicts))
        parts.append(f"{names} conflict{'s' if len(conflicts) == 1 else ''} with test")
    parts.extend(sorted(contradicted))
    if missing:
        names = ", ".join(sorted(missing))
        parts.append(f"{names} missing posterior summary")

    notes = []
    if consistent:
        # The tests are part of the likelihood, so this check can't validate
        # the model independently: a precise test largely sets its own result.
        notes.append(
            "The model was fitted to these tests, so agreement is expected and is not "
            "independent confirmation."
        )
    if contradicted:
        notes.append(
            "The model without the tests rests on the sales history and its default "
            "assumptions, so the conflict could come from either of those or from the test. The "
            "reported ROI follows the test more closely the more precise the test is."
        )
    if without_lift_tests is None:
        notes.append(
            "This run was not checked against a fit without the tests, so a conflict could be "
            "hidden. Refit to run that check."
        )
    elif unchecked:
        notes.append(
            "The fit without the tests was not reliable enough to check for a conflict. A longer "
            "runtime mode may help."
        )
    elif clear:
        tests = f"the test for {', '.join(sorted(clear))}" if contradicted else "them"
        notes.append(
            f"A second fit without the tests shows no clear conflict with {tests}. A wide ROI "
            "range makes that easy to satisfy."
        )
    if any(prior.windows for prior in lift_test_priors.values()) and lift_test_windows is not None:
        notes.append(
            "Each test is compared with the average return on the channel's spend during the "
            "test, not the return on the extra spend alone."
        )
    overlapping = sorted(
        channel for channel, prior in lift_test_priors.items() if _has_overlapping_tests(prior)
    )
    if overlapping:
        notes.append(
            f"{', '.join(overlapping)} {'has' if len(overlapping) == 1 else 'have'} tests with "
            "overlapping dates. They are treated as independent, so the ROI range may be too "
            "narrow."
        )

    explanation = " ".join([f"{base_explanation} {'; '.join(parts)}.", *notes])

    if conflicts or contradicted:
        status = TrustStatus.WEAK
    elif pulled_lower or pulled_higher or split or missing or unchecked:
        status = TrustStatus.MODERATE
    else:
        status = TrustStatus.PASS

    incomplete_check = None
    if without_lift_tests is None:
        incomplete_check = "not_run"
    elif unchecked:
        incomplete_check = "inconclusive"

    return TrustDimension(
        name="lift_test_consistency",
        status=status,
        explanation=explanation,
        incomplete_check=incomplete_check,
    )
