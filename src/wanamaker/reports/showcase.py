"""HTML "show-to-CMO" showcase rendering.

The showcase exists so a reader can forward a single self-contained file
("show your CMO") and have it render identically in any modern browser,
Outlook preview, or print. No CDN, no JS, no external assets — the
stylesheet is inlined and charts are rendered as inline SVG.

Per AGENTS.md Hard Rule 2: **no LLM calls for output generation**, ever.
The showcase reuses the same context shapers as the Markdown report.

Public surface:

- ``build_showcase_context`` — turn ``PosteriorSummary`` + ``TrustCard``
  (plus optional refresh diff and optional scenario forecast) into the
  flat dict the template consumes.
- ``render_showcase`` — apply the Jinja2 template to a ready-made context.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from importlib.resources import files
from typing import Any

import pandas as pd

from wanamaker.data.dates import average_interval, parse_dates
from wanamaker.engine.summary import PosteriorSummary
from wanamaker.forecast.posterior_predictive import ForecastResult
from wanamaker.forecast.scenarios import total_interval
from wanamaker.model.marginal import RESPONSE_CURVE_MULTIPLIERS
from wanamaker.refresh.classify import (
    MovementClass,
    unexplained_fraction,
    weakly_identified_count,
)
from wanamaker.refresh.diff import RefreshDiff
from wanamaker.reports._charts import (
    contribution_bars_svg,
    contribution_waterfall_svg,
    multi_scenario_overlay_svg,
    response_curves_svg,
    roi_dotplot_svg,
)
from wanamaker.reports.render import (
    build_executive_summary_context,
    build_trust_card_context,
)
from wanamaker.trust_card.card import TrustCard, TrustStatus

_DECISION_NOTES: dict[str, str] = {
    "convergence": (
        "If sampler diagnostics are weak, treat the posterior as approximate "
        "and avoid fine-grained reallocation calls until the fit is rerun."
    ),
    "holdout_accuracy": (
        "If holdout accuracy is weak, the model is not predicting recent "
        "history well — be cautious about forward forecasts."
    ),
    "refresh_stability": (
        "If refresh stability is weak, recent estimates moved enough that "
        "prior decisions made on the old run may no longer hold."
    ),
    "prior_sensitivity": (
        "If prior sensitivity is weak, the data is not pinning down the "
        "answer — priors are doing more work than the evidence."
    ),
    "saturation_identifiability": (
        "If saturation is weakly identifiable, do not make strong "
        "reallocation calls based on response-curve shape."
    ),
    "lift_test_consistency": (
        "If lift-test consistency is weak, the model disagrees with recent "
        "experiments — reconcile before acting on either."
    ),
}


def _trust_pill(trust_card: TrustCard) -> dict[str, str]:
    """Top-of-page verdict pill summarising the Trust Card.

    Worst dimension wins. Empty Trust Card defaults to "moderate". Checks
    that did not run are named in the explanation, and a card whose only
    caveats are unrun checks is labelled "Checks incomplete" rather than
    "Mixed evidence".
    """
    unrun = trust_card.not_evaluated_dimension_names
    unrun_note = (
        (" Not evaluated (counted as moderate): " + ", ".join(unrun) + ".") if unrun else ""
    )
    if not trust_card.dimensions:
        return {
            "status": "moderate",
            "label": "No verdict",
            "explanation": "No Trust Card dimensions were computed for this run.",
        }
    statuses = {d.status for d in trust_card.dimensions}
    if TrustStatus.WEAK in statuses:
        weak_names = [d.name for d in trust_card.dimensions if d.status == TrustStatus.WEAK]
        return {
            "status": "weak",
            "label": "Use with caution",
            "explanation": (
                "The Trust Card flags weakness on "
                + ", ".join(weak_names)
                + ". Outputs touching those dimensions need careful interpretation."
                + unrun_note
            ),
        }
    if trust_card.only_unevaluated_caveats:
        return {
            "status": "moderate",
            "label": "Checks incomplete",
            "explanation": (
                "Every Trust Card check that ran passed, but some checks were not "
                "run. They are counted as moderate as a precaution, not as "
                "findings." + unrun_note
            ),
        }
    if TrustStatus.MODERATE in statuses:
        return {
            "status": "moderate",
            "label": "Mixed evidence",
            "explanation": (
                "The Trust Card is broadly OK, with moderate evidence on "
                "some dimensions. Read each dimension before strong action." + unrun_note
            ),
        }
    return {
        "status": "pass",
        "label": "Trust Card clean",
        "explanation": (
            "The Trust Card passes on every dimension. The fit is well "
            "identified and outputs can be acted on with normal caution."
        ),
    }


def _refresh_narrative(refresh_diff: RefreshDiff) -> Mapping[str, Any]:
    """Mirror of the Markdown report's refresh narrative."""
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
    }


def _scenario_block(
    forecast_result: ForecastResult,
    plan_name: str,
    baseline_total: float | None,
) -> dict[str, Any]:
    """Per-period mean+HDI plus the totals the prose paragraph needs.

    The total's interval comes from the per-draw totals, as in
    ``compare_scenarios``. Both ends are ``None`` when the forecast has no
    draws; the template then says the interval is not available.
    """
    mean_total = float(sum(forecast_result.mean))
    interval = total_interval(forecast_result)
    hdi_low_total = interval[0] if interval is not None else None
    hdi_high_total = interval[1] if interval is not None else None
    extrap = sorted({flag.channel for flag in forecast_result.extrapolation_flags})
    return {
        "plan_name": plan_name,
        "mean_total": mean_total,
        "hdi_low_total": hdi_low_total,
        "hdi_high_total": hdi_high_total,
        "interval_percent": round(float(forecast_result.interval_mass) * 100),
        "baseline_total": baseline_total,
        "delta": (mean_total - baseline_total) if baseline_total is not None else 0.0,
        "extrapolation_warnings": extrap,
        "periods": list(forecast_result.periods),
        "mean": list(forecast_result.mean),
        "hdi_low": list(forecast_result.hdi_low),
        "hdi_high": list(forecast_result.hdi_high),
    }


def _scenarios_block(
    forecasts: list[ForecastResult],
    plan_names: list[str],
) -> dict[str, Any] | None:
    """Build the multi-scenario context: per-scenario series, comparison table.

    The first entry is treated as the baseline for delta computation in the
    table; subsequent rows show ``mean_total − baseline_mean_total``. With
    a single scenario the comparison table just shows that one row and the
    delta column reads zero.
    """
    if not forecasts:
        return None

    rows: list[dict[str, Any]] = []
    series: list[dict[str, Any]] = []
    aggregated_extrap: dict[str, set[str]] = {}
    for name, forecast in zip(plan_names, forecasts, strict=True):
        block = _scenario_block(forecast, plan_name=name, baseline_total=None)
        rows.append(
            {
                "plan_name": block["plan_name"],
                "mean_total": block["mean_total"],
                "hdi_low_total": block["hdi_low_total"],
                "hdi_high_total": block["hdi_high_total"],
                "interval_percent": block["interval_percent"],
                "extrapolation_count": len(block["extrapolation_warnings"]),
            }
        )
        series.append(
            {
                "name": block["plan_name"],
                "periods": block["periods"],
                "mean": block["mean"],
                "hdi_low": block["hdi_low"],
                "hdi_high": block["hdi_high"],
            }
        )
        aggregated_extrap[block["plan_name"]] = set(block["extrapolation_warnings"])

    baseline_mean = rows[0]["mean_total"] if rows else 0.0
    for row in rows:
        row["delta_vs_baseline"] = row["mean_total"] - baseline_mean

    # Sorted alphabetically by channel for stable rendering across runs.
    extrap_summary = sorted({c for cs in aggregated_extrap.values() for c in cs})

    return {
        "rows": rows,
        "series": series,
        "any_extrapolation": bool(extrap_summary),
        "extrapolation_warnings": extrap_summary,
        # Convenience for the single-scenario prose paragraph.
        "single": rows[0] if len(rows) == 1 else None,
    }


def build_showcase_context(
    summary: PosteriorSummary,
    trust_card: TrustCard,
    *,
    title: str,
    run_id: str,
    generated_at: datetime,
    runtime_mode: str,
    package_version: str,
    data_hash: str,
    run_fingerprint: str,
    engine_label: str,
    refresh_diff: RefreshDiff | None = None,
    scenario_forecast: ForecastResult | None = None,
    scenario_plan_name: str | None = None,
    scenarios: Iterable[ForecastResult] | None = None,
    scenario_plan_names: Iterable[str] | None = None,
    advisor_recommendations: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Shape every input the showcase template needs.

    Reuses the Markdown report's context shapers for executive-summary
    fields and trust-card per-channel saturation rendering, then adds the
    showcase-only chrome (verdict pill, decision notes, charts, footer
    metadata).

    Scenario inputs accept either the legacy single-scenario form
    (``scenario_forecast`` + ``scenario_plan_name``) or a list
    (``scenarios`` + ``scenario_plan_names``). The two are concatenated;
    the first entry in the resulting list is treated as the baseline for
    the comparison table's delta column.
    """
    exec_ctx = build_executive_summary_context(
        summary,
        trust_card,
        refresh_diff=refresh_diff,
        advisor_recommendations=advisor_recommendations,
        trust_card_link="#trust-card",
    )
    trust_ctx = build_trust_card_context(summary, trust_card)

    trust_dimensions = [
        {
            "name": d["name"],
            "status": d["status"],
            "status_label": d["status_label"],
            "explanation": d["explanation"],
            "decision_note": (_DECISION_NOTES.get(d["name"]) if d["status"] == "weak" else None),
        }
        for d in trust_ctx["dimensions"]
    ]

    forecasts_list: list[ForecastResult] = []
    names_list: list[str] = []
    if scenario_forecast is not None:
        forecasts_list.append(scenario_forecast)
        names_list.append(scenario_plan_name or "scenario")
    if scenarios is not None:
        extra_forecasts = list(scenarios)
        extra_names = list(scenario_plan_names) if scenario_plan_names else []
        if len(extra_names) < len(extra_forecasts):
            extra_names += [
                f"scenario_{i + 1 + len(forecasts_list)}"
                for i in range(len(extra_names), len(extra_forecasts))
            ]
        forecasts_list.extend(extra_forecasts)
        names_list.extend(extra_names[: len(extra_forecasts)])

    scenario_block = _scenarios_block(forecasts_list, names_list)
    scenario_chart_svg = (
        multi_scenario_overlay_svg(scenario_block["series"]) if scenario_block is not None else ""
    )

    refresh_narrative = _refresh_narrative(refresh_diff) if refresh_diff is not None else None

    response_curve_channels = _response_curve_channels(summary, exec_ctx["channels"])
    response_curves_chart_svg = response_curves_svg(response_curve_channels)

    non_media_baseline = _baseline_total(summary)
    waterfall_chart_svg = contribution_waterfall_svg(non_media_baseline, exec_ctx["channels"])

    return {
        # Header / footer.
        "title": title,
        "run_id": run_id,
        "generated_at": generated_at.strftime("%Y-%m-%d %H:%M UTC"),
        "runtime_mode": runtime_mode,
        "package_version": package_version,
        "data_hash": data_hash[:16] if data_hash else "—",
        "run_fingerprint": run_fingerprint or "—",
        "engine_label": engine_label,
        # Period.
        "period_start": exec_ctx["period_start"],
        "period_end": exec_ctx["period_end"],
        "n_periods": exec_ctx["n_periods"],
        "holdout_window": exec_ctx["holdout_window"],
        # Channels (already ranked + tagged).
        "channels": exec_ctx["channels"],
        "total_media_contribution": exec_ctx["total_media_contribution"],
        "overall_roi": exec_ctx["overall_roi"],
        "marginal_coverage": exec_ctx["marginal_coverage"],
        "has_marginal_roi": exec_ctx["has_marginal_roi"],
        "marginal_curve_header": RESPONSE_CURVE_MULTIPLIERS,
        # Trust card.
        "trust_card_pill": _trust_pill(trust_card),
        "trust_dimensions": trust_dimensions,
        "has_invariant_channels": trust_ctx["has_invariant_channels"],
        # Charts.
        "contribution_chart_svg": contribution_bars_svg(exec_ctx["channels"]),
        "waterfall_chart_svg": waterfall_chart_svg,
        "roi_chart_svg": roi_dotplot_svg(exec_ctx["channels"]),
        "response_curves_chart_svg": response_curves_chart_svg,
        "scenario_chart_svg": scenario_chart_svg,
        # Optional sections.
        "scenario": scenario_block,
        "refresh_narrative": refresh_narrative,
    }


def _baseline_total(summary: PosteriorSummary) -> float:
    """Modelled non-media baseline contribution over the training period.

    Computed as ``sum(in_sample_predictive.mean) − sum(channel_contributions)``.
    For a well-fitted model the predictive sum is the modelled total target
    over the period; subtracting media yields what the target would have
    been at baseline (intercept + controls). When the predictive summary
    is missing or smaller than total media, returns 0.0 — the waterfall
    chart degrades to a media-only stack.
    """
    predictive = summary.in_sample_predictive
    if predictive is None or not predictive.mean:
        return 0.0
    total_predicted = float(sum(predictive.mean))
    total_media = float(sum(c.mean_contribution for c in summary.channel_contributions))
    return max(total_predicted - total_media, 0.0)


def _response_curve_channels(
    summary: PosteriorSummary,
    channels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join channel summaries with their saturation parameters from ``summary.parameters``.

    The PyMC engine emits parameters with stable names like
    ``channel.<name>.half_life``, ``channel.<name>.ec50``,
    ``channel.<name>.slope``, and ``channel.<name>.coefficient`` (see
    ``ParameterSummary.name`` in ``engine.summary``). Look those up by
    channel name; channels missing any of the four are passed through and
    the chart helper falls back to the spend-invariant rendering for them.
    """
    by_name: dict[str, float] = {}
    for p in summary.parameters:
        by_name[p.name] = float(p.mean)
    # Half-lives are in weeks; the curve needs the decay per row of the data.
    dates = parse_dates(summary.periods) if summary.periods else None
    period = average_interval(dates) if dates is not None else None
    weeks_per_period = 1.0 if period is None else float(period / pd.Timedelta(days=7))

    enriched: list[dict[str, Any]] = []
    for ch in channels:
        name = ch["name"]
        enriched.append(
            {
                **ch,
                "half_life": by_name.get(f"channel.{name}.half_life"),
                "weeks_per_period": weeks_per_period,
                "ec50": by_name.get(f"channel.{name}.ec50"),
                "slope": by_name.get(f"channel.{name}.slope"),
                "coefficient": by_name.get(f"channel.{name}.coefficient"),
            }
        )
    return enriched


def _read_stylesheet() -> str:
    """Read the bundled ``showcase.css`` so it can be inlined into ``<style>``.

    Reading at render time (not import time) keeps the package import
    lazy and avoids any I/O on bare ``import wanamaker``.
    """
    return files("wanamaker.reports.templates").joinpath("showcase.css").read_text(encoding="utf-8")


def render_showcase(context: dict[str, Any]) -> str:
    """Render the showcase HTML from a ready-made context.

    The stylesheet is read from package resources at call time and
    injected so the output is a single self-contained file. The Jinja2
    environment is the one configured in ``reports.render`` and uses
    ``select_autoescape(["html"])``; SVG payloads are explicitly
    ``| safe`` in the template.
    """
    from wanamaker.reports.render import _env  # local import to avoid a cycle

    template = _env.get_template("showcase.html.j2")
    enriched = {**context, "stylesheet": _read_stylesheet()}
    return template.render(**enriched)
