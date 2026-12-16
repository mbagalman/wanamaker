"""Unevaluated Trust Card checks are never presented as evaluated results (#148).

Prior sensitivity is not yet computed by any command, and holdout accuracy is
only computed when the config sets a holdout window. Both dimensions keep a
precautionary ``moderate`` status so ramp sizing stays conservative, but every
user-facing report must say the check was not run rather than present the
``moderate`` as a finding. These tests pin that for each report and pin the
unchanged ramp-sizing behaviour.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

import pytest

from wanamaker.artifacts import deserialize_trust_card, serialize_trust_card
from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ConvergenceSummary,
    PosteriorSummary,
    PredictiveSummary,
)
from wanamaker.forecast.ramp import (
    RampCandidate,
    _explain_no_recommendation,
    _explain_recommendation,
    _kelly_multiplier,
    _trust_card_ramp_cap,
)
from wanamaker.reports import (
    WorkbookMetadata,
    build_excel_workbook,
    build_executive_summary_context,
    build_trust_card_context,
    render_executive_summary,
    render_trust_card,
)
from wanamaker.reports._trust_card_translations import JARGON_BLACKLIST
from wanamaker.reports.showcase import build_showcase_context, render_showcase
from wanamaker.reports.trust_card_one_pager import (
    build_trust_card_one_pager_context,
    render_trust_card_one_pager,
)
from wanamaker.trust_card.card import NOT_EVALUATED, TrustCard, TrustDimension, TrustStatus
from wanamaker.trust_card.compute import (
    build_trust_card,
    holdout_accuracy_dimension,
    prior_sensitivity_dimension,
)

UNEVALUATED = ("holdout_accuracy", "prior_sensitivity")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _summary() -> PosteriorSummary:
    periods = ["2024-01-01", "2024-01-08", "2024-01-15"]
    return PosteriorSummary(
        channel_contributions=[
            ChannelContributionSummary(
                channel="paid_search",
                mean_contribution=5000.0,
                hdi_low=4500.0,
                hdi_high=5500.0,
                roi_mean=2.0,
                roi_hdi_low=1.8,
                roi_hdi_high=2.2,
                observed_spend_min=10.0,
                observed_spend_max=50.0,
                spend_invariant=False,
            )
        ],
        convergence=ConvergenceSummary(
            max_r_hat=1.005, min_ess_bulk=500.0, n_divergences=0, n_chains=4, n_draws=1000
        ),
        in_sample_predictive=PredictiveSummary(
            periods=periods,
            mean=[100.0] * 3,
            hdi_low=[90.0] * 3,
            hdi_high=[110.0] * 3,
        ),
    )


def _unevaluated_dims() -> list[TrustDimension]:
    """The two dimensions exactly as a CLI run without a holdout produces them."""
    summary = PosteriorSummary()
    return [
        holdout_accuracy_dimension(summary, actuals=None),
        prior_sensitivity_dimension(None),
    ]


def _clean_but_unchecked_card() -> TrustCard:
    """Every check that ran passed; the only caveats are unrun checks."""
    return TrustCard(
        dimensions=[
            TrustDimension("convergence", TrustStatus.PASS, "Sampler diagnostics passed."),
            *_unevaluated_dims(),
        ]
    )


def _mixed_card() -> TrustCard:
    """An evaluated moderate result alongside unrun checks."""
    return TrustCard(
        dimensions=[
            TrustDimension("convergence", TrustStatus.MODERATE, "Sampler diagnostics are mixed."),
            *_unevaluated_dims(),
        ]
    )


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------


class TestComputeMarksUnrunChecks:
    def test_holdout_without_a_holdout_is_not_evaluated(self) -> None:
        dim = holdout_accuracy_dimension(PosteriorSummary(), actuals=None)
        assert dim.status == TrustStatus.MODERATE
        assert dim.incomplete_check == NOT_EVALUATED
        assert dim.not_evaluated
        assert dim.status_label == "not evaluated"
        assert dim.explanation.startswith("Not evaluated:")
        assert "not as a finding" in dim.explanation

    def test_prior_sensitivity_without_a_result_is_not_evaluated(self) -> None:
        dim = prior_sensitivity_dimension(None)
        assert dim.status == TrustStatus.MODERATE
        assert dim.incomplete_check == NOT_EVALUATED
        assert dim.status_label == "not evaluated"
        assert dim.explanation.startswith("Not evaluated:")

    def test_zero_holdout_actuals_are_inconclusive_not_unevaluated(self) -> None:
        summary = PosteriorSummary(
            holdout_predictive=PredictiveSummary(
                periods=["a", "b"], mean=[1.0, 1.0], hdi_low=[0.0, 0.0], hdi_high=[2.0, 2.0]
            )
        )
        dim = holdout_accuracy_dimension(summary, actuals=[0.0, 0.0])
        assert dim.status == TrustStatus.MODERATE
        assert dim.incomplete_check == "inconclusive"
        assert not dim.not_evaluated
        assert dim.explanation.startswith("Inconclusive:")

    def test_holdout_forecast_without_actuals_says_why(self) -> None:
        # #161: the run did hold weeks back; only the actuals were unreadable.
        summary = PosteriorSummary(
            holdout_predictive=PredictiveSummary(
                periods=["a"], mean=[100.0], hdi_low=[90.0], hdi_high=[110.0]
            )
        )
        dim = holdout_accuracy_dimension(summary, actuals=None)
        assert dim.not_evaluated
        assert "could not be read from the input data" in dim.explanation
        assert "no holdout period" not in dim.explanation

    def test_refreshed_run_without_a_diff_keeps_refresh_stability(self) -> None:
        card = build_trust_card(_summary(), refreshed_from="prev_run")
        dim = next(d for d in card.dimensions if d.name == "refresh_stability")
        assert dim.status == TrustStatus.MODERATE
        assert dim.not_evaluated
        assert "refresh_stability" in card.not_evaluated_dimension_names
        # A run that is not a refresh still omits the dimension.
        names = [d.name for d in build_trust_card(_summary()).dimensions]
        assert "refresh_stability" not in names

    def test_evaluated_results_carry_no_marker(self) -> None:
        assert prior_sensitivity_dimension(0.30).incomplete_check is None
        summary = PosteriorSummary(
            holdout_predictive=PredictiveSummary(
                periods=["a"], mean=[100.0], hdi_low=[90.0], hdi_high=[110.0]
            )
        )
        assert holdout_accuracy_dimension(summary, actuals=[100.0]).incomplete_check is None

    def test_card_helpers(self) -> None:
        assert _clean_but_unchecked_card().only_unevaluated_caveats
        assert not _mixed_card().only_unevaluated_caveats
        assert _clean_but_unchecked_card().not_evaluated_dimension_names == list(UNEVALUATED)

    def test_marker_round_trips_through_saved_runs(self) -> None:
        card = deserialize_trust_card(serialize_trust_card(_clean_but_unchecked_card()))
        assert card.not_evaluated_dimension_names == list(UNEVALUATED)

    def test_runs_saved_before_the_marker_are_upgraded_on_load(self) -> None:
        payload = json.loads(serialize_trust_card(_clean_but_unchecked_card()))
        legacy = {
            "holdout_accuracy": "Holdout accuracy was not evaluated for this run.",
            "prior_sensitivity": "Prior sensitivity was not evaluated for this run.",
        }
        body = payload["payload"]
        for dim in body["dimensions"]:
            dim.pop("incomplete_check", None)
            if dim["name"] in legacy:
                dim["explanation"] = legacy[dim["name"]]
        card = deserialize_trust_card(json.dumps(payload))
        assert card.not_evaluated_dimension_names == list(UNEVALUATED)
        assert card.dimension("convergence").incomplete_check is None  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Executive Trust Card one-pager
# ---------------------------------------------------------------------------


def _one_pager(card: TrustCard) -> str:
    context = build_trust_card_one_pager_context(
        _summary(),
        card,
        title="Test",
        run_id="abc123de_20260101T000000Z",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        package_version="0.1.0",
        run_fingerprint="abc123de4567890f",
    )
    return render_trust_card_one_pager(context)


def _one_pager_dims(card: TrustCard) -> dict[str, dict[str, str]]:
    context = build_trust_card_one_pager_context(
        _summary(),
        card,
        title="Test",
        run_id="r",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        package_version="0.1.0",
        run_fingerprint="f",
    )
    return {d["name_label"]: d for d in context["dimensions"]}


class TestOnePager:
    @pytest.mark.parametrize("label", ["Recent-week accuracy", "Data-driven vs. assumption-driven"])
    def test_unrun_dimension_is_labelled_not_evaluated(self, label: str) -> None:
        dim = _one_pager_dims(_clean_but_unchecked_card())[label]
        assert dim["status_label"] == "not evaluated"
        assert dim["status"] == "moderate"  # keeps the amber colour
        assert dim["sentence"].startswith("Not checked.")
        assert "not because a problem was found" in dim["sentence"]

    def test_pill_text_says_not_evaluated(self) -> None:
        html = _one_pager(_clean_but_unchecked_card())
        pills = re.findall(r'class="wmk-dim__pill wmk-pill--moderate">([^<]*)<', html)
        assert pills == ["not evaluated", "not evaluated"]

    def test_clean_but_unchecked_card_is_not_called_mixed_evidence(self) -> None:
        html = _one_pager(_clean_but_unchecked_card())
        assert "Checks incomplete" in html
        assert "Mixed evidence" not in html
        assert "Every check that ran passed" in html
        assert "Not checked: Recent-week accuracy, Data-driven vs. assumption-driven." in html

    def test_mixed_card_keeps_mixed_verdict_and_names_unrun_checks(self) -> None:
        html = _one_pager(_mixed_card())
        assert "Mixed evidence" in html
        assert "Not checked: Recent-week accuracy" in html
        pills = re.findall(r'class="wmk-dim__pill wmk-pill--moderate">([^<]*)<', html)
        assert pills == ["moderate", "not evaluated", "not evaluated"]

    def test_decisions_name_each_unrun_check(self) -> None:
        html = _one_pager(_clean_but_unchecked_card())
        decisions = html.split('id="decisions"', 1)[1].split("</section>", 1)[0]
        assert "Recent-week accuracy:" in decisions
        assert "Data-driven vs. assumption-driven:" in decisions
        assert "normal caution" not in decisions

    @pytest.mark.parametrize("card_fn", [_clean_but_unchecked_card, _mixed_card])
    def test_no_jargon(self, card_fn) -> None:  # type: ignore[no-untyped-def]
        html = _one_pager(card_fn())
        for term in JARGON_BLACKLIST:
            assert re.search(r"\b" + re.escape(term) + r"\b", html) is None, term


# ---------------------------------------------------------------------------
# Markdown Trust Card and executive summary
# ---------------------------------------------------------------------------


class TestMarkdownReports:
    def test_trust_card_table_and_headings(self) -> None:
        md = render_trust_card(build_trust_card_context(_summary(), _mixed_card()))
        for name in UNEVALUATED:
            assert f"| {name} | **not evaluated** (counted as moderate) |" in md
            assert f"### {name} — not evaluated (counted as moderate)" in md
        assert "| convergence | **moderate** |" in md
        assert "### convergence — moderate\n" in md

    def test_executive_summary_lists_unrun_checks_apart(self) -> None:
        context = build_executive_summary_context(_summary(), _mixed_card())
        md = render_executive_summary(context)
        uncertainties = md.split("## Key uncertainties", 1)[1].split("\n## ", 1)[0]
        for name in UNEVALUATED:
            assert f"- **{name} (not evaluated):**" in uncertainties
            assert f"**{name} (moderate)" not in uncertainties
        assert "- **convergence (moderate):**" in uncertainties


# ---------------------------------------------------------------------------
# Showcase HTML and Excel
# ---------------------------------------------------------------------------


def _showcase(card: TrustCard) -> str:
    context = build_showcase_context(
        _summary(),
        card,
        title="Test",
        run_id="abc123de_20260101T000000Z",
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
        runtime_mode="quick",
        package_version="0.1.0",
        data_hash="deadbeef",
        run_fingerprint="abc123de4567890f",
        engine_label="pymc",
    )
    return render_showcase(context)


class TestShowcaseAndExcel:
    def test_showcase_pills_and_verdict(self) -> None:
        html = _showcase(_clean_but_unchecked_card())
        pills = re.findall(r'class="wmk-trust-card__pill wmk-pill--moderate">([^<]*)<', html)
        assert pills == ["not evaluated", "not evaluated"]
        assert "Checks incomplete" in html
        assert "Mixed evidence" not in html
        assert "holdout_accuracy, prior_sensitivity" in html

    def test_showcase_mixed_verdict_names_unrun_checks(self) -> None:
        html = _showcase(_mixed_card())
        assert "Mixed evidence" in html
        assert "Not evaluated (counted as moderate): holdout_accuracy, prior_sensitivity." in html

    def _workbook(self, card: TrustCard):  # type: ignore[no-untyped-def]
        metadata = WorkbookMetadata(
            run_id="r",
            period_start="2024-01-01",
            period_end="2024-01-15",
            n_periods=3,
            generated_at=datetime(2026, 1, 1, tzinfo=UTC),
            package_version="0.1.0",
            runtime_mode="quick",
            engine_label="pymc",
            run_fingerprint="f",
        )
        return build_excel_workbook(_summary(), card, metadata=metadata)

    def test_excel_trust_card_sheet_has_evaluated_column(self) -> None:
        rows = list(self._workbook(_mixed_card())["Trust Card"].iter_rows(values_only=True))
        assert rows[0] == ("Dimension", "Status", "Explanation", "Evaluated")
        by_name = {row[0]: row for row in rows[1:]}
        assert by_name["convergence"][3] == "yes"
        for name in UNEVALUATED:
            assert by_name[name][1] == "moderate"
            assert by_name[name][3] == "no"

    def test_excel_verdict_names_unrun_checks(self) -> None:
        def verdict(card: TrustCard) -> str:
            ws = self._workbook(card)["Summary"]
            return {r[0]: r[1] for r in ws.iter_rows(values_only=True) if r[0]}[
                "Trust Card verdict"
            ]

        assert verdict(_clean_but_unchecked_card()) == (
            "moderate (checks not run: holdout_accuracy, prior_sensitivity)"
        )
        assert verdict(_mixed_card()) == (
            "moderate (also not run: holdout_accuracy, prior_sensitivity)"
        )


# ---------------------------------------------------------------------------
# Ramp sizing is unchanged; its explanation says why
# ---------------------------------------------------------------------------


def _candidate(fraction: float, *, passes: bool, failed: list[str] | None = None) -> RampCandidate:
    return RampCandidate(
        fraction=fraction,
        total_spend_by_channel={},
        expected_increment=100.0,
        probability_positive=0.9,
        probability_material_loss=0.01,
        q05_increment=10.0,
        cvar_5=5.0,
        largest_move_share=0.5,
        fractional_kelly=0.25,
        passes=passes,
        failed_gates=failed or [],
    )


class TestRampSizing:
    def test_unrun_checks_still_size_as_moderate(self) -> None:
        card = _clean_but_unchecked_card()
        assert _kelly_multiplier(card) == 0.25
        assert _trust_card_ramp_cap(card) == 0.50

    def test_explanation_says_the_cap_is_a_precaution(self) -> None:
        card = _clean_but_unchecked_card()
        chosen = _candidate(0.5, passes=True)
        text = _explain_recommendation(chosen, [chosen], "stage", card)
        assert "Trust Card checks not run: holdout_accuracy, prior_sensitivity." in text
        assert "precaution, not a finding" in text

    def test_no_recommendation_explanation_names_unrun_checks(self) -> None:
        smallest = _candidate(0.1, passes=False, failed=["p_positive"])
        text = _explain_no_recommendation(smallest, "do_not_recommend", _mixed_card())
        assert "Trust Card checks not run (counted as moderate): holdout_accuracy" in text

    def test_no_note_when_every_check_ran(self) -> None:
        card = TrustCard(dimensions=[TrustDimension("convergence", TrustStatus.PASS, "OK.")])
        chosen = _candidate(0.5, passes=True)
        assert "not run" not in _explain_recommendation(chosen, [chosen], "stage", card)
