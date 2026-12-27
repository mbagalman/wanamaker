"""Jinja2 rendering for the executive summary and trust card.

Two layers:

- ``build_executive_summary_context`` / ``build_trust_card_context`` turn
  domain objects (``PosteriorSummary``, ``TrustCard``, ``RefreshDiff``)
  into plain dicts suitable for the templates. Per-channel confidence
  tagging, weak-dimension extraction, period range derivation, and
  refresh-diff narrative bullets all live here so the templates stay
  declarative.
- ``render_executive_summary`` / ``render_trust_card`` apply the Jinja2
  templates to a ready-made context dict.

Per AGENTS.md Hard Rule 2: **no LLM calls for output generation**, ever.
If a template feels limiting, expand the template logic. Do not reach
for an LLM.

Templates are loaded from ``wanamaker.reports.templates`` via the
package loader so they ship with installed wheels.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined

from wanamaker.engine.summary import (
    ChannelContributionSummary,
    PosteriorSummary,
)
from wanamaker.refresh.classify import (
    MovementClass,
    unexplained_fraction,
    weakly_identified_count,
)
from wanamaker.refresh.diff import RefreshDiff
from wanamaker.trust_card.card import TrustCard, TrustStatus

# A channel is shown as "high confidence" only when its ROI HDI width is
# at most this fraction of |roi_mean|. Above the moderate threshold it
# becomes "weak" and the template hedges. Tuned to match the trust card's
# WEAKLY_IDENTIFIED rule (CI width / mean > 1.0) so the two surfaces
# agree on "we can't tell from the data".
_HIGH_CONFIDENCE_RATIO = 0.5
_MODERATE_CONFIDENCE_RATIO = 1.0


def _autoescape_for(template_name: str | None) -> bool:
    """Autoescape HTML templates only.

    ``select_autoescape(["html"])`` strips the last extension and matches
    against it; that breaks for our convention of double-suffix names
    like ``showcase.html.j2``. This predicate matches both single
    (``.html``) and Jinja-suffixed (``.html.j2``) names so the showcase
    is autoescaped while the Markdown ``.md.j2`` templates are not.
    """
    if template_name is None:
        return False
    return template_name.endswith((".html", ".html.j2", ".htm", ".htm.j2"))


_env = Environment(
    loader=PackageLoader("wanamaker.reports", "templates"),
    autoescape=_autoescape_for,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _render(template_name: str, context: dict[str, Any]) -> str:
    return _env.get_template(template_name).render(**context)


def render_executive_summary(context: dict[str, Any]) -> str:
    """Render the plain-English executive summary (FR-5.3).

    The template adjusts language based on per-channel confidence and
    trust-card weakness (both pre-computed in the context). No LLM
    involvement; the templates are code.
    """
    return _render("executive_summary.md.j2", context)


def render_trust_card(context: dict[str, Any]) -> str:
    """Render the model Trust Card (FR-5.4)."""
    return _render("trust_card.md.j2", context)


SPEND_DIFFERENCE_TOLERANCE = 0.001
"""Relative difference in total spend below which two plans count as equal.

Small enough to catch any deliberate change to the budget, large enough to
ignore rounding in hand-edited plan CSVs (#166).
"""


def spend_difference_note(
    plan_name: str,
    baseline_total: float,
    plan_total: float,
) -> str | None:
    """Say when a plan spends a different total from its baseline (#166).

    Rankings, deltas and ramp verdicts compare modelled outcomes only. When
    the plans spend different totals, a higher outcome has not been shown to
    pay for the extra spend, and a lower one may still be worth the saving.
    Wanamaker has no profitability model, so it says so instead of netting
    spend out.

    Args:
        plan_name: Name of the plan being compared with the baseline.
        baseline_total: Baseline total spend over the plan periods.
        plan_total: The plan's total spend over the same periods.

    Returns:
        One sentence, or ``None`` when the totals agree within
        ``SPEND_DIFFERENCE_TOLERANCE``.

    Examples:
        >>> spend_difference_note("plan_b", 100_000.0, 100_000.0) is None
        True
        >>> note = spend_difference_note("plan_b", 100_000.0, 110_000.0)
        >>> note.startswith("`plan_b` spends 10,000 more in total than the baseline (+10%).")
        True
    """
    difference = plan_total - baseline_total
    scale = max(abs(baseline_total), abs(plan_total))
    if scale == 0.0 or abs(difference) <= SPEND_DIFFERENCE_TOLERANCE * scale:
        return None
    share = f" ({difference / baseline_total:+.0%})" if baseline_total != 0.0 else ""
    if difference > 0:
        return (
            f"`{plan_name}` spends {difference:,.0f} more in total than the "
            f"baseline{share}. The comparison covers modelled outcome only: a "
            "higher outcome here has not been shown to cover the extra spend."
        )
    return (
        f"`{plan_name}` spends {-difference:,.0f} less in total than the "
        f"baseline{share}. The comparison covers modelled outcome only: it "
        "does not count the money saved."
    )


def render_ramp_recommendation(context: dict[str, Any]) -> str:
    """Render a risk-adjusted allocation ramp recommendation (FR-5.6)."""
    return _render("ramp_recommendation.md.j2", context)


def render_plan_suggestion(context: dict[str, Any]) -> str:
    """Render a suggested plan for a budget or a target (#112, #124)."""
    return _render("plan_suggestion.md.j2", context)


# ---------------------------------------------------------------------------
# Context shaping
# ---------------------------------------------------------------------------


def _marginal_coverage(summary: PosteriorSummary) -> dict[str, Any] | None:
    """What the combined marginal ROI leaves out, or ``None`` if it covers all spend.

    The combined average ROI covers every channel with spend; the combined
    marginal ROI covers only the channels that have one. Reports say so when
    the two differ.
    """
    overall = summary.overall_roi
    if overall is None or overall.mroi_mean is None or overall.mroi_evaluation_spend is None:
        return None
    covered = set(overall.mroi_channels)
    left_out = [c.channel for c in summary.channel_contributions if c.channel not in covered]
    share = overall.mroi_evaluation_spend / overall.total_spend
    if not left_out or share >= 1.0 - 1e-9:
        return None
    # Never round partial coverage up to 100 %.
    return {"left_out": left_out, "share": min(share, 0.99)}


def build_executive_summary_context(
    summary: PosteriorSummary,
    trust_card: TrustCard,
    *,
    period_labels: Sequence[str] | None = None,
    refresh_diff: RefreshDiff | None = None,
    advisor_recommendations: Iterable[str] | None = None,
    trust_card_link: str | None = None,
) -> dict[str, Any]:
    """Shape the inputs the executive-summary template expects.

    Args:
        summary: Engine-neutral posterior summary from the completed fit.
        trust_card: ``TrustCard`` for the same run.
        period_labels: Ordered period labels (typically ISO date strings)
            covering the training window. Used to set the headline date
            range. ``None`` falls back to the summary's periods
            (``summary_periods``), then to a generic placeholder.
        refresh_diff: Optional diff against a prior run. When present, the
            summary includes a brief refresh narrative.
        advisor_recommendations: Optional plain-English bullets from the
            Experiment Advisor. Defaults to an empty list when absent.
        trust_card_link: Optional anchor / filename for the linked Trust
            Card section in the report. Defaults to ``"trust_card.md"``.

    Returns:
        Plain dict ready to feed into ``render_executive_summary``.
    """
    contributions = list(summary.channel_contributions)
    total_media = sum(c.mean_contribution for c in contributions) or 0.0

    channels = [_channel_view(c, total_media) for c in contributions]
    channels_ranked = sorted(channels, key=lambda c: c["contribution_mean"], reverse=True)

    period_start, period_end = _period_range(summary, period_labels)

    weak_dimensions = [
        {"name": d.name, "explanation": d.explanation}
        for d in trust_card.dimensions
        if d.status == TrustStatus.WEAK
    ]
    # A check that did not run keeps a precautionary moderate status (so ramp
    # sizing stays conservative) but is listed apart from evaluated results.
    moderate_dimensions = [
        {"name": d.name, "explanation": d.explanation}
        for d in trust_card.dimensions
        if d.status == TrustStatus.MODERATE and not d.not_evaluated
    ]
    not_evaluated_dimensions = [
        {"name": d.name, "explanation": d.explanation}
        for d in trust_card.dimensions
        if d.not_evaluated
    ]

    refresh_narrative = _refresh_narrative(refresh_diff) if refresh_diff is not None else None

    return {
        "period_start": period_start,
        "period_end": period_end,
        "n_periods": len(period_labels)
        if period_labels is not None
        else len(summary_periods(summary)),
        "holdout_window": holdout_window(summary),
        "total_media_contribution": float(total_media),
        "channels": channels_ranked,
        "overall_roi": summary.overall_roi,
        "marginal_coverage": _marginal_coverage(summary),
        "has_marginal_roi": any(c["mroi_mean"] is not None for c in channels),
        "trust_card": trust_card,
        "trust_card_link": trust_card_link or "trust_card.md",
        "weak_dimensions": weak_dimensions,
        "moderate_dimensions": moderate_dimensions,
        "not_evaluated_dimensions": not_evaluated_dimensions,
        "has_weak_trust": bool(weak_dimensions),
        "advisor_recommendations": list(advisor_recommendations or []),
        "refresh_narrative": refresh_narrative,
    }


def build_trust_card_context(
    summary: PosteriorSummary,
    trust_card: TrustCard,
) -> dict[str, Any]:
    """Shape the inputs the trust-card template expects.

    The template needs both the dimension list and the per-channel
    saturation breakdown (FR-5.4: "Spend-invariant channels shown with
    'saturation cannot be estimated from observed data'"). The latter is
    derived from ``summary.channel_contributions`` here so the template
    stays declarative.
    """
    saturation_channels = [
        {
            "name": c.channel,
            "spend_invariant": bool(c.spend_invariant),
            "observed_spend_min": float(c.observed_spend_min),
            "observed_spend_max": float(c.observed_spend_max),
        }
        for c in summary.channel_contributions
    ]
    has_invariant = any(c["spend_invariant"] for c in saturation_channels)

    return {
        "dimensions": [
            {
                "name": d.name,
                "status": d.status.value,
                "status_label": d.status_label,
                "not_evaluated": d.not_evaluated,
                "explanation": d.explanation,
            }
            for d in trust_card.dimensions
        ],
        "saturation_channels": saturation_channels,
        "has_invariant_channels": has_invariant,
    }


def build_ramp_recommendation_context(
    recommendation: Any,
    *,
    run_id: str,
    baseline_path: Any,
    target_path: Any,
    advisor_handoff: str | None = None,
) -> dict[str, Any]:
    """Shape the inputs the ramp-recommendation template expects.

    Args:
        recommendation: ``RampRecommendation`` returned by
            ``wanamaker.forecast.ramp.recommend_ramp``.
        run_id: Run ID used to reconstruct the posterior.
        baseline_path: User-supplied baseline plan path.
        target_path: User-supplied target plan path.
        advisor_handoff: Optional Experiment Advisor sentence for
            evidence-bound recommendations.

    Returns:
        Plain dict ready to feed into ``render_ramp_recommendation``.
    """
    status_labels = {
        "proceed": "Proceed",
        "stage": "Stage",
        "test_first": "Test first",
        "do_not_recommend": "Do not recommend",
    }
    candidates = []
    recommended_fraction = float(recommendation.recommended_fraction)
    for candidate in recommendation.candidates:
        failed = list(candidate.failed_gates)
        extrap_count = len(candidate.extrapolation_flags)
        is_selected = abs(float(candidate.fraction) - recommended_fraction) < 1e-9
        candidates.append(
            {
                "fraction": float(candidate.fraction),
                "fraction_label": f"{candidate.fraction:.0%}",
                "expected_increment": float(candidate.expected_increment),
                "expected_lift_label": _signed_int(candidate.expected_increment),
                "probability_positive": float(candidate.probability_positive),
                "probability_material_loss": float(candidate.probability_material_loss),
                "downside_risk_label": f"{candidate.probability_material_loss:.0%}",
                "q05_increment": float(candidate.q05_increment),
                "cvar_5": float(candidate.cvar_5),
                "largest_move_share": float(candidate.largest_move_share),
                "fractional_kelly": float(candidate.fractional_kelly),
                "passes": bool(candidate.passes),
                "failed_gates": failed,
                "failed_gates_label": (", ".join(failed) if failed else "none"),
                "extrapolation_count": extrap_count,
                "historical_support_label": _historical_support_label(failed, extrap_count),
                "trust_card_gate_label": "fail" if "trust_card" in failed else "pass",
                "verdict_label": "pass" if candidate.passes else "fail",
                "is_selected": is_selected,
                "failure_reasons": _failure_reasons(failed, candidate),
            }
        )

    return {
        "run_id": run_id,
        "baseline_path": str(baseline_path),
        "target_path": str(target_path),
        "baseline_plan_name": recommendation.baseline_plan_name,
        "target_plan_name": recommendation.target_plan_name,
        "recommended_fraction": float(recommendation.recommended_fraction),
        "recommended_fraction_label": f"{recommendation.recommended_fraction:.0%}",
        "status": recommendation.status,
        "status_label": status_labels.get(recommendation.status, recommendation.status),
        "explanation": recommendation.explanation,
        "blocking_reason": recommendation.blocking_reason,
        "candidates": candidates,
        "advisor_handoff": advisor_handoff,
        "spend_note": _ramp_spend_note(recommendation),
    }


def _ramp_spend_note(recommendation: Any) -> str | None:
    """``spend_difference_note`` for the ramp's target, when totals are known."""
    baseline_total = getattr(recommendation, "baseline_total_spend", None)
    target_total = getattr(recommendation, "target_total_spend", None)
    if baseline_total is None or target_total is None:
        return None
    return spend_difference_note(
        recommendation.target_plan_name, float(baseline_total), float(target_total)
    )


_HELD_LABELS = {
    "locked": "locked in the config",
    "excluded": "excluded in the config",
    "spend_invariant": "its spend didn't vary, so its response wasn't estimated",
    "zero_baseline": "no spend in the baseline plan",
}


def build_plan_suggestion_context(
    suggestion: Any,
    *,
    run_id: str,
    max_channel_change: float,
    require_historical_support: bool,
) -> dict[str, Any]:
    """Shape a ``PlanSuggestion`` for ``plan_suggestion.md.j2``.

    Args:
        suggestion: Result of ``wanamaker.forecast.suggest_plan``.
        run_id: The run the suggestion was made from.
        max_channel_change: The per-channel change limit that was applied.
        require_historical_support: Whether plans were kept inside the spend
            seen in the fitted data.

    Returns:
        Plain dict ready to feed into ``render_plan_suggestion``.
    """
    plans = list(suggestion.plans)
    limits = []
    for limit in suggestion.limits:
        changes = []
        for plan in plans:
            spend = plan.spend_by_channel[limit.channel]
            if limit.baseline_spend > 0:
                changes.append(f"{spend / limit.baseline_spend - 1.0:+.0%}")
            else:
                changes.append("—")
        limits.append(
            {
                "channel": limit.channel,
                "baseline_spend": limit.baseline_spend,
                "low": limit.low,
                "high": limit.high,
                "held_label": _HELD_LABELS.get(limit.held_reason) if limit.held_reason else None,
                "changes": changes,
            }
        )
    target_only = suggestion.target is not None and suggestion.budget is None
    return {
        "run_id": run_id,
        "mode": "target" if target_only else "budget",
        "budget": suggestion.budget,
        "target": suggestion.target,
        "baseline": suggestion.baseline,
        "plans": plans,
        "limits": limits,
        "held": [limit for limit in limits if limit["held_label"]],
        "unreached": list(suggestion.unreached),
        "extrapolating": [
            {"label": plan.label, "n_flags": len(plan.extrapolation_flags)}
            for plan in plans
            if plan.extrapolation_flags
        ],
        "spend_differs": any(
            spend_difference_note(plan.label, suggestion.baseline.total_spend, plan.total_spend)
            is not None
            for plan in plans
        ),
        "spend_low": suggestion.spend_range[0],
        "spend_high": suggestion.spend_range[1],
        "max_channel_change": max_channel_change,
        "require_historical_support": require_historical_support,
    }


# ---------------------------------------------------------------------------
# Internal helpers — keep templates declarative
# ---------------------------------------------------------------------------


def _channel_view(
    contribution: ChannelContributionSummary,
    total_media: float,
) -> dict[str, Any]:
    """Per-channel context entry, with confidence pre-computed."""
    confidence = _channel_confidence(contribution)
    share = contribution.mean_contribution / total_media if total_media > 0 else 0.0
    return {
        "name": contribution.channel,
        "contribution_mean": float(contribution.mean_contribution),
        "contribution_hdi_low": float(contribution.hdi_low),
        "contribution_hdi_high": float(contribution.hdi_high),
        "share_of_effect": float(share),
        "roi_mean": float(contribution.roi_mean),
        "roi_hdi_low": float(contribution.roi_hdi_low),
        "roi_hdi_high": float(contribution.roi_hdi_high),
        "spend_invariant": bool(contribution.spend_invariant),
        "observed_spend_min": float(contribution.observed_spend_min),
        "observed_spend_max": float(contribution.observed_spend_max),
        "confidence": confidence,
        # None when the run didn't record a marginal ROI for this channel.
        "mroi_mean": contribution.mroi_mean,
        "mroi_hdi_low": contribution.mroi_hdi_low,
        "mroi_hdi_high": contribution.mroi_hdi_high,
        "response_curve": [
            dataclasses.asdict(point) for point in (contribution.response_curve or [])
        ],
    }


def _channel_confidence(contribution: ChannelContributionSummary) -> str:
    """Tag a channel as ``high`` / ``moderate`` / ``weak`` for the template.

    Spend-invariant channels are weak by definition (saturation can't be
    learned). Otherwise we use the ROI HDI width relative to ``|roi_mean|``
    so the rule lines up with the trust card's WEAKLY_IDENTIFIED check.
    """
    if contribution.spend_invariant:
        return "weak"
    abs_mean = abs(contribution.roi_mean)
    if abs_mean == 0.0:
        return "weak"
    width = contribution.roi_hdi_high - contribution.roi_hdi_low
    ratio = width / abs_mean
    if ratio <= _HIGH_CONFIDENCE_RATIO:
        return "high"
    if ratio <= _MODERATE_CONFIDENCE_RATIO:
        return "moderate"
    return "weak"


def holdout_window(summary: PosteriorSummary) -> dict[str, Any] | None:
    """Describe the held-out periods for labelling the reporting window.

    Contributions and ROI are summed over the full input window, holdout
    periods included; only the holdout accuracy score is restricted to the
    held-out targets. Reports use this to say so next to the period line.

    Returns:
        ``{"start", "end", "n_periods"}`` for the holdout, or ``None`` when the
        run had no holdout.
    """
    predictive = summary.holdout_predictive
    if predictive is None or not predictive.periods:
        return None
    return {
        "start": str(predictive.periods[0]),
        "end": str(predictive.periods[-1]),
        "n_periods": len(predictive.periods),
    }


def summary_periods(summary: PosteriorSummary) -> list[str]:
    """Labels of the run's reporting window, for report headers.

    Reads ``summary.periods``, which every fit writes. Summaries written
    before that field existed fall back to ``in_sample_predictive.periods``.
    That field alone is not enough: a fit only fills it when a holdout is
    configured, so headers built from it said "unknown" for most runs.

    Returns:
        The period labels in order, or an empty list when neither is present.
    """
    if summary.periods:
        return [str(p) for p in summary.periods]
    predictive = summary.in_sample_predictive
    if predictive and predictive.periods:
        return [str(p) for p in predictive.periods]
    return []


def _period_range(
    summary: PosteriorSummary,
    period_labels: Sequence[str] | None,
) -> tuple[str, str]:
    """Pick the period range string for the headline."""
    labels = list(period_labels) if period_labels else summary_periods(summary)
    if labels:
        return str(labels[0]), str(labels[-1])
    return "unknown", "unknown"


def _refresh_narrative(refresh_diff: RefreshDiff) -> Mapping[str, Any]:
    """Build a brief diff narrative for inclusion in the executive summary."""
    movements = list(refresh_diff.movements)
    fraction = unexplained_fraction(movements)
    classes: dict[str, int] = {}
    for movement in movements:
        if movement.movement_class is None:
            continue
        classes[movement.movement_class.value] = classes.get(movement.movement_class.value, 0) + 1
    unexplained_count = classes.get(MovementClass.UNEXPLAINED.value, 0)
    return {
        "previous_run_id": refresh_diff.previous_run_id,
        "n_movements": len(movements),
        "n_unexplained": unexplained_count,
        "unexplained_fraction": fraction,
        "n_weakly_identified": weakly_identified_count(movements),
        "movements_by_class": classes,
        "comparison_start": refresh_diff.comparison_start,
        "comparison_end": refresh_diff.comparison_end,
        "n_comparison_periods": refresh_diff.n_comparison_periods,
        "contributions_compared": refresh_diff.contributions_compared,
        "new_periods": list(refresh_diff.new_periods),
        "new_period_contributions": list(refresh_diff.new_period_contributions),
    }


# ---------------------------------------------------------------------------
# Ramp ladder helpers — keep the executive output decision-friendly while
# preserving the analyst-detail table at the bottom of the report.
# ---------------------------------------------------------------------------


def _signed_int(value: float) -> str:
    """Format a signed integer with thousands separators (``+1,234`` / ``-1,234``).

    Uses ASCII ``-`` for negatives so the rendered Markdown reads without
    surprises under any platform encoding (the file lands on Windows
    runners that default to cp1252, not UTF-8).
    """
    rounded = int(round(value))
    if rounded == 0:
        return "0"
    sign = "+" if rounded > 0 else "-"
    return f"{sign}{abs(rounded):,}"


def _historical_support_label(failed_gates: list[str], extrap_count: int) -> str:
    """Three-bucket plain-English label for the Historical-support column.

    Uses the existing extrapolation gate as the "severe" boundary so the
    bucket lines up with the gate-failure logic — no new thresholds.
    """
    if "extrapolation" in failed_gates:
        return "severe"
    if extrap_count > 0:
        return "mild"
    return "in range"


# Plain-English explanation for each gate name the engine emits.
_GATE_EXPLANATIONS: dict[str, str] = {
    "p_positive": "low probability of beating baseline",
    "p_material_loss": "downside risk too high",
    "cvar_5": "worst-case tail loss too large",
    "trust_card": "Trust Card caps the move",
    "fractional_kelly": "exceeds the sizing cap",
    "extrapolation": "exceeds historical spend range",
}


def _failure_reasons(failed_gates: list[str], candidate: Any) -> list[str]:
    """Plain-English bullet text for each failed gate, with concrete numbers."""
    if not failed_gates:
        return []
    reasons: list[str] = []
    for gate in failed_gates:
        base = _GATE_EXPLANATIONS.get(gate, gate)
        if gate == "p_material_loss":
            reasons.append(
                f"{base} ({candidate.probability_material_loss:.0%} chance of a material loss)"
            )
        elif gate == "p_positive":
            reasons.append(f"{base} (P(beats baseline) = {candidate.probability_positive:.0%})")
        elif gate == "extrapolation":
            n = len(candidate.extrapolation_flags)
            reasons.append(f"{base} ({n} cell(s) outside training range)")
        elif gate == "fractional_kelly":
            if candidate.fractional_kelly <= 0.0:
                reasons.append(
                    "the full move is not expected to beat the baseline (sizing cap = 0%)"
                )
            else:
                reasons.append(f"{base} (sizing cap = {candidate.fractional_kelly:.0%})")
        else:
            reasons.append(base)
    return reasons
