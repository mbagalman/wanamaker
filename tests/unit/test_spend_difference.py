"""Comparisons of plans with different total spend say so (#166).

Rankings, deltas and ramp verdicts compare modelled outcomes. When a plan
spends a different total from its baseline, the reports add one sentence
saying the comparison does not net out the spend difference. There is no
profitability model behind it; these tests pin the sentence, where it
appears, and that old ramp artifacts still load.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.unit.test_ramp import StubEngine, _plan, _summary
from wanamaker.artifacts import (
    deserialize_ramp_recommendation,
    serialize_ramp_recommendation,
)
from wanamaker.cli import _format_scenario_comparison_markdown, _scenario_spend_notes
from wanamaker.forecast.ramp import recommend_ramp
from wanamaker.reports import (
    build_ramp_recommendation_context,
    render_ramp_recommendation,
    spend_difference_note,
)

# ---------------------------------------------------------------------------
# The sentence
# ---------------------------------------------------------------------------


class TestSpendDifferenceNote:
    def test_equal_totals_give_no_note(self) -> None:
        assert spend_difference_note("b", 100_000.0, 100_000.0) is None

    def test_rounding_sized_difference_gives_no_note(self) -> None:
        # 0.05% is below the 0.1% tolerance.
        assert spend_difference_note("b", 100_000.0, 100_050.0) is None

    def test_higher_spend_says_the_extra_spend_is_not_netted_out(self) -> None:
        note = spend_difference_note("plan_b", 100_000.0, 110_000.0)
        assert note is not None
        assert "`plan_b` spends 10,000 more in total than the baseline (+10%)" in note
        assert "has not been shown to cover the extra spend" in note

    def test_lower_spend_says_the_saving_is_not_counted(self) -> None:
        note = spend_difference_note("plan_c", 100_000.0, 95_000.0)
        assert note is not None
        assert "`plan_c` spends 5,000 less in total than the baseline (-5%)" in note
        assert "does not count the money saved" in note

    def test_zero_baseline_omits_the_percentage(self) -> None:
        note = spend_difference_note("plan_d", 0.0, 5_000.0)
        assert note is not None
        assert "5,000 more" in note
        assert "%" not in note

    def test_both_zero_gives_no_note(self) -> None:
        assert spend_difference_note("plan_e", 0.0, 0.0) is None


# ---------------------------------------------------------------------------
# compare-scenarios report
# ---------------------------------------------------------------------------


def _result(name: str, spend: dict[str, float], *, baseline: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        plan_name=name,
        is_baseline=baseline,
        total_spend_by_channel=spend,
        expected_outcome_mean=1_000.0,
        expected_outcome_hdi_low=900.0,
        expected_outcome_hdi_high=1_100.0,
        delta_vs_baseline_mean=10.0,
        delta_vs_baseline_hdi_low=-5.0,
        delta_vs_baseline_hdi_high=25.0,
        probability_beats_baseline=0.7,
        probability_material_loss=0.05,
        interpretation="Reads as a modest improvement.",
        extrapolation_flags=[],
        spend_invariant_channels=[],
    )


class TestScenarioComparison:
    def test_only_plans_with_a_different_total_get_a_note(self) -> None:
        results = [
            _result("base", {"search": 60.0, "tv": 40.0}, baseline=True),
            _result("shifted", {"search": 70.0, "tv": 30.0}),
            _result("bigger", {"search": 80.0, "tv": 40.0}),
        ]
        notes = _scenario_spend_notes(results)
        assert len(notes) == 1
        assert notes[0].startswith("`bigger` spends 20 more")

    def test_report_lists_the_note_under_caveats(self) -> None:
        results = [
            _result("base", {"search": 60.0, "tv": 40.0}, baseline=True),
            _result("bigger", {"search": 80.0, "tv": 40.0}),
        ]
        report = _format_scenario_comparison_markdown(results, "run1")
        caveats = report.split("## Caveats", 1)[1]
        assert "`bigger` spends 20 more in total than the baseline (+20%)" in caveats

    def test_equal_totals_add_no_caveats_section(self) -> None:
        results = [
            _result("base", {"search": 60.0, "tv": 40.0}, baseline=True),
            _result("shifted", {"search": 70.0, "tv": 30.0}),
        ]
        assert "## Caveats" not in _format_scenario_comparison_markdown(results, "run1")


# ---------------------------------------------------------------------------
# recommend-ramp
# ---------------------------------------------------------------------------


def _render(rec: object) -> str:
    context = build_ramp_recommendation_context(
        rec, run_id="run1", baseline_path="base.csv", target_path="alt.csv"
    )
    return render_ramp_recommendation(context)


class TestRamp:
    def test_recommendation_records_both_totals(self) -> None:
        baseline = _plan([10.0, 10.0], [100.0, 100.0])
        target = _plan([20.0, 20.0], [100.0, 100.0])
        rec = recommend_ramp(_summary(), baseline, target, seed=0, engine=StubEngine())
        assert rec.baseline_total_spend == pytest.approx(220.0)
        assert rec.target_total_spend == pytest.approx(240.0)

    def test_up_front_block_also_records_totals(self) -> None:
        baseline = _plan([10.0], [100.0])
        target = _plan([10.0], [120.0])
        rec = recommend_ramp(
            _summary(spend_invariant_tv=True), baseline, target, seed=0, engine=StubEngine()
        )
        assert rec.blocking_reason == "spend_invariant_reallocation"
        assert rec.target_total_spend == pytest.approx(130.0)

    def test_report_carries_the_note_when_totals_differ(self) -> None:
        baseline = _plan([10.0, 10.0], [100.0, 100.0])
        target = _plan([20.0, 20.0], [100.0, 100.0])
        rec = recommend_ramp(_summary(), baseline, target, seed=0, engine=StubEngine())
        report = _render(rec)
        assert "spends 20 more in total than the baseline (+9%)" in report
        assert "has not been shown to cover the extra spend" in report

    def test_report_has_no_note_for_a_budget_neutral_move(self) -> None:
        baseline = _plan([10.0, 10.0], [100.0, 100.0])
        target = _plan([20.0, 20.0], [90.0, 90.0])
        rec = recommend_ramp(_summary(), baseline, target, seed=0, engine=StubEngine())
        assert "in total than the baseline" not in _render(rec)

    def test_totals_round_trip_and_old_artifacts_still_load(self) -> None:
        baseline = _plan([10.0, 10.0], [100.0, 100.0])
        target = _plan([20.0, 20.0], [100.0, 100.0])
        rec = recommend_ramp(_summary(), baseline, target, seed=0, engine=StubEngine())

        payload = serialize_ramp_recommendation(rec)
        restored = deserialize_ramp_recommendation(payload)
        assert restored.baseline_total_spend == pytest.approx(220.0)
        assert restored.target_total_spend == pytest.approx(240.0)

        old = json.loads(payload)
        body = old["payload"]
        body.pop("baseline_total_spend")
        body.pop("target_total_spend")
        restored_old = deserialize_ramp_recommendation(json.dumps(old))
        assert restored_old.baseline_total_spend is None
        assert restored_old.target_total_spend is None
        assert "in total than the baseline" not in _render(restored_old)
