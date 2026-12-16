"""Tests for ``wanamaker.load_run`` and ``SavedRun`` (FR-6.4).

The engine is stubbed exactly as in ``test_cli_forecast.py``: the loader's
job is orchestration (find the run, check its data, rebuild, bind), so these
tests run without PyMC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import wanamaker
from tests.unit.test_cli_forecast import (
    _write_data_csv,
    _write_plan_csv,
    _write_run,
    stub_engine,  # noqa: F401 — pytest fixture
)
from wanamaker.artifacts import hash_file
from wanamaker.saved_run import SavedRun, SavedRunError, lift_test_csv_path, load_run

RUN_ID = "00000000_20260101T000000Z"


def _run(tmp_path: Path) -> tuple[Path, Path]:
    artifact_dir = tmp_path / ".wanamaker"
    csv = _write_data_csv(tmp_path)
    _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir)
    return artifact_dir, csv


def test_load_run_is_exported_at_package_level() -> None:
    assert wanamaker.load_run is load_run
    assert wanamaker.SavedRun is SavedRun
    assert wanamaker.SavedRunError is SavedRunError


def test_load_run_returns_summary_config_and_seed(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, csv = _run(tmp_path)

    run = load_run(RUN_ID, artifact_dir)

    assert run.run_id == RUN_ID
    assert run.seed == 7
    assert run.paths.root == artifact_dir / "runs" / RUN_ID
    assert run.config.data.csv_path == csv
    assert [c.channel for c in run.summary.channel_contributions] == ["search", "tv"]
    assert stub_engine["data_rows"] == 4


def test_forecast_accepts_a_dataframe_and_uses_the_run_seed(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, _ = _run(tmp_path)
    run = load_run(RUN_ID, str(artifact_dir))
    plan = pd.DataFrame(
        {"period": ["2024-02-05", "2024-02-12"], "search": [20.0, 25.0], "tv": [60.0, 65.0]}
    )

    result = run.forecast(plan)

    # Stub engine: mean = 2 * search + 0.5 * tv.
    assert result.mean == pytest.approx([70.0, 82.5])
    assert result.periods == ["2024-02-05", "2024-02-12"]
    assert stub_engine["predictive_calls"] == [7]

    run.forecast(plan, seed=99)
    assert stub_engine["predictive_calls"] == [7, 99]


def test_forecast_matches_the_cli_for_the_same_plan(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    from wanamaker.cli import app

    artifact_dir, _ = _run(tmp_path)
    plan = _write_plan_csv(tmp_path)

    result = load_run(RUN_ID, artifact_dir).forecast(plan)
    cli = CliRunner().invoke(
        app,
        ["forecast", "--run-id", RUN_ID, "--plan", str(plan), "--artifact-dir", str(artifact_dir)],
    )

    assert cli.exit_code == 0, cli.output
    for value in result.mean:
        assert f"{value:,.2f}" in cli.output


def test_compare_ranks_plans(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, _ = _run(tmp_path)
    low = _write_plan_csv(tmp_path, name="low.csv", search=[10.0, 10.0], tv=[50.0, 50.0])
    high = _write_plan_csv(tmp_path, name="high.csv", search=[15.0, 15.0], tv=[60.0, 60.0])

    results = load_run(RUN_ID, artifact_dir).compare([low, high])

    assert len(results) == 2
    assert stub_engine["predictive_calls"] == [7, 7]


def test_data_csv_points_at_a_moved_copy_of_the_training_data(
    tmp_path: Path,
    stub_engine,  # noqa: F811
) -> None:
    artifact_dir, csv = _run(tmp_path)
    moved = tmp_path / "elsewhere" / "training.csv"
    moved.parent.mkdir()
    csv.rename(moved)

    with pytest.raises(SavedRunError, match="is missing"):
        load_run(RUN_ID, artifact_dir)

    run = load_run(RUN_ID, artifact_dir, data_csv=moved)
    assert run.config.data.csv_path == moved


def test_data_csv_with_different_contents_is_refused(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, csv = _run(tmp_path)
    other = tmp_path / "other.csv"
    other.write_text(csv.read_text().replace("100,10,50", "999,10,50"))

    with pytest.raises(SavedRunError, match="has changed since run"):
        load_run(RUN_ID, artifact_dir, data_csv=other)
    assert "data_rows" not in stub_engine  # refused before the model is rebuilt


def test_unknown_run_id_says_where_it_looked(tmp_path: Path) -> None:
    with pytest.raises(SavedRunError, match="not found in"):
        load_run("nope", tmp_path / ".wanamaker")


def test_missing_posterior_is_reported(tmp_path: Path) -> None:
    artifact_dir = tmp_path / ".wanamaker"
    csv = _write_data_csv(tmp_path)
    _write_run(tmp_path, csv_path=csv, artifact_dir=artifact_dir, posterior_present=False)

    with pytest.raises(SavedRunError, match="posterior.nc missing"):
        load_run(RUN_ID, artifact_dir)


def test_incompatible_posterior_becomes_saved_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wanamaker.engine.pymc import IncompatiblePosteriorError

    artifact_dir, _ = _run(tmp_path)

    def _raise(self: object, run_dir: object, model_spec: object, data: object) -> None:
        raise IncompatiblePosteriorError("saved draws do not match the rebuilt model")

    monkeypatch.setattr("wanamaker.engine.pymc.PyMCEngine.load_posterior", _raise)

    with pytest.raises(SavedRunError, match="do not match the rebuilt model"):
        load_run(RUN_ID, artifact_dir)


# ---------------------------------------------------------------------------
# Calibrated runs
# ---------------------------------------------------------------------------

_LIFT_CSV = (
    "channel,test_start,test_end,roi_estimate,roi_ci_lower,roi_ci_upper\n"
    "search,2024-01-01,2024-01-14,2.0,1.6,2.4\n"
)


def _calibrated_run(tmp_path: Path, *, legacy_field: bool = False) -> tuple[Path, Path]:
    """A saved run calibrated with one lift test; returns (artifact_dir, lift CSV)."""
    artifact_dir, _ = _run(tmp_path)
    run_dir = artifact_dir / "runs" / RUN_ID
    lift_csv = tmp_path / "lift.csv"
    lift_csv.write_text(_LIFT_CSV, encoding="utf-8")
    (run_dir / "lift_test_hash.txt").write_text(hash_file(lift_csv))
    config = run_dir / "config.yaml"
    text = config.read_text()
    if legacy_field:
        text = text.replace("data:\n", f"data:\n  lift_test_csv: {lift_csv.as_posix()}\n")
    else:
        text += f"calibration:\n  lift_tests:\n    path: {lift_csv.as_posix()}\n"
    config.write_text(text)
    return artifact_dir, lift_csv


@pytest.mark.parametrize("legacy_field", [False, True])
def test_lift_test_csv_points_at_a_moved_copy(
    tmp_path: Path,
    stub_engine,  # noqa: F811
    legacy_field: bool,
) -> None:
    artifact_dir, lift_csv = _calibrated_run(tmp_path, legacy_field=legacy_field)
    moved = tmp_path / "moved_lift.csv"
    lift_csv.rename(moved)

    with pytest.raises(SavedRunError, match="lift-test CSV for run .* is missing"):
        load_run(RUN_ID, artifact_dir)

    run = load_run(RUN_ID, artifact_dir, lift_test_csv=moved)
    assert lift_test_csv_path(run.config) == moved
    assert list(stub_engine["model_spec"].lift_test_priors) == ["search"]


def test_edited_lift_test_csv_is_refused(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, lift_csv = _calibrated_run(tmp_path)
    lift_csv.write_text(_LIFT_CSV.replace("2.0", "3.0"), encoding="utf-8")

    with pytest.raises(SavedRunError, match="lift-test CSV .* has changed since run"):
        load_run(RUN_ID, artifact_dir)
    assert "data_rows" not in stub_engine


def test_lift_test_csv_for_an_uncalibrated_run_is_refused(tmp_path: Path) -> None:
    artifact_dir, _ = _run(tmp_path)
    with pytest.raises(SavedRunError, match="was fit without lift tests"):
        load_run(RUN_ID, artifact_dir, lift_test_csv=tmp_path / "lift.csv")


def test_suggest_plan_works_through_a_loaded_run(
    tmp_path: Path,
    stub_engine,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loaded run's engine adapter carries everything suggest-plan needs.

    Stub response: search pays 2 per unit and tv 0.5, so the suggested split
    moves spend from tv to search. The CLI and the Python API agree.
    """
    from wanamaker.cli import app
    from wanamaker.forecast import resolve_scenario_generation_constraints, suggest_plan

    def _channel_response(self, posterior, new_data, multipliers, seed):
        rates = {"search": 2.0, "tv": 0.5}
        return {
            channel: np.stack(
                [
                    np.array([0.8, 1.0, 1.2]) * rate * m * new_data[channel].sum()
                    for m in multipliers
                ]
            )
            for channel, rate in rates.items()
        }

    monkeypatch.setattr(
        "wanamaker.engine.pymc.PyMCEngine.channel_response", _channel_response, raising=True
    )
    artifact_dir, _ = _run(tmp_path)
    plan = _write_plan_csv(tmp_path, search=[12.0, 12.0], tv=[55.0, 55.0])

    run = load_run(RUN_ID, artifact_dir)
    result = suggest_plan(
        run.summary,
        plan,
        resolve_scenario_generation_constraints(run.config),
        seed=run.seed,
        engine=run.engine,
    )
    [suggested] = result.plans
    assert suggested.total_spend == pytest.approx(134.0)
    assert suggested.spend_by_channel["search"] > 24.0

    cli = CliRunner().invoke(
        app,
        ["suggest-plan", "--run-id", RUN_ID, "--baseline", str(plan)]
        + ["--artifact-dir", str(artifact_dir)],
    )
    assert cli.exit_code == 0, cli.output
    saved = pd.read_csv(artifact_dir / "runs" / RUN_ID / "suggested_plans" / "suggested_plan.csv")
    assert saved["search"].sum() == pytest.approx(suggested.spend_by_channel["search"])


# ---------------------------------------------------------------------------
# Trust Card and ramp from Python (#161)
# ---------------------------------------------------------------------------


def _ramp_plans(tmp_path: Path) -> tuple[Path, Path]:
    baseline = _write_plan_csv(tmp_path, "baseline.csv", search=[12.0, 12.0], tv=[55.0, 55.0])
    target = _write_plan_csv(tmp_path, "target.csv", search=[14.0, 14.0], tv=[58.0, 58.0])
    return baseline, target


def test_trust_card_is_the_card_the_cli_builds(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    from wanamaker.cli import _build_run_trust_card

    artifact_dir, _ = _run(tmp_path)
    run = load_run(RUN_ID, artifact_dir)

    card = run.trust_card()
    cli_card, _ = _build_run_trust_card(run.paths, run.summary, run.config)

    assert card == cli_card
    # Checks that did not run stay marked, never dropped or upgraded.
    assert "prior_sensitivity" in card.not_evaluated_dimension_names
    assert "holdout_accuracy" in card.not_evaluated_dimension_names


def test_recommend_ramp_matches_the_cli(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    from wanamaker.cli import app
    from wanamaker.reports import build_ramp_recommendation_context, render_ramp_recommendation

    artifact_dir, _ = _run(tmp_path)
    baseline, target = _ramp_plans(tmp_path)
    report = tmp_path / "ramp.md"

    rec = load_run(RUN_ID, artifact_dir).recommend_ramp(baseline, target)
    cli = CliRunner().invoke(
        app,
        [
            "recommend-ramp",
            "--run-id",
            RUN_ID,
            "--baseline",
            str(baseline),
            "--target",
            str(target),
            "--artifact-dir",
            str(artifact_dir),
            "--output",
            str(report),
        ],
    )

    assert cli.exit_code == 0, cli.output
    assert f"Verdict: {rec.status}" in cli.output
    assert f"Recommended ramp: {rec.recommended_fraction:.0%}" in cli.output
    for candidate in rec.candidates:
        assert f"{candidate.expected_increment:>14,.0f}" in cli.output
    # Same candidates, gates and extrapolation warnings: the CLI's saved report
    # renders identically from the Python result.
    context = build_ramp_recommendation_context(
        rec, run_id=RUN_ID, baseline_path=baseline, target_path=target
    )
    assert render_ramp_recommendation(context) == report.read_text(encoding="utf-8")
    # Both calls used the run's seed.
    assert set(stub_engine["predictive_calls"]) == {7}


def test_the_trust_card_limits_the_ramp(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    # The stub run's posterior favours the target in every draw, so only the
    # Trust Card holds it back. Four weeks of nearly flat spend make
    # saturation identifiability weak, so the move is capped at 10 %.
    artifact_dir, _ = _run(tmp_path)
    baseline, target = _ramp_plans(tmp_path)
    run = load_run(RUN_ID, artifact_dir)

    rec = run.recommend_ramp(baseline, target)

    weak = [d.name for d in run.trust_card().dimensions if d.status.value == "weak"]
    assert weak == ["saturation_identifiability"]
    assert rec.recommended_fraction == pytest.approx(0.10)
    assert rec.status == "stage"
    above = [c for c in rec.candidates if c.fraction > 0.10]
    assert above and all("trust_card" in c.failed_gates for c in above)
    assert all(c.probability_positive == 1.0 for c in rec.candidates)


def test_trust_card_refuses_a_changed_input_file(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, csv = _run(tmp_path)
    run = load_run(RUN_ID, artifact_dir)
    csv.write_text(csv.read_text() + "2024-01-29,130,16,61\n")

    with pytest.raises(SavedRunError, match="has changed since run"):
        run.trust_card()
    baseline, target = _ramp_plans(tmp_path)
    with pytest.raises(SavedRunError, match="has changed since run"):
        run.recommend_ramp(baseline, target)


def test_refreshed_run_without_its_diff_keeps_refresh_stability_unevaluated(
    tmp_path: Path,
    stub_engine,  # noqa: F811
) -> None:
    import json

    artifact_dir, _ = _run(tmp_path)
    manifest = artifact_dir / "runs" / RUN_ID / "manifest.json"
    from wanamaker.artifacts import MANIFEST_SCHEMA_VERSION

    manifest.write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "anchoring": {"previous_run_id": "prev_run", "weight": 0.3},
            }
        )
    )

    card = load_run(RUN_ID, artifact_dir).trust_card()

    refresh = next(d for d in card.dimensions if d.name == "refresh_stability")
    assert refresh.not_evaluated
    assert "refreshed from run prev_run" in refresh.explanation
    assert "refresh_diff.json" in refresh.explanation


def test_unreadable_manifest_is_reported_not_ignored(
    tmp_path: Path,
    stub_engine,  # noqa: F811
) -> None:
    # The manifest records skip_validation; ignoring it would hide that flag.
    artifact_dir, _ = _run(tmp_path)
    (artifact_dir / "runs" / RUN_ID / "manifest.json").write_text('{"skip_validation": true}')

    with pytest.raises(SavedRunError, match="manifest .* can't be read"):
        load_run(RUN_ID, artifact_dir).trust_card()


def test_unreadable_refresh_diff_is_reported(tmp_path: Path, stub_engine) -> None:  # noqa: F811
    artifact_dir, _ = _run(tmp_path)
    (artifact_dir / "runs" / RUN_ID / "refresh_diff.json").write_text("{not json")

    with pytest.raises(SavedRunError, match="refresh diff .* can't be read"):
        load_run(RUN_ID, artifact_dir).trust_card()


_NEW_PROCESS_SCRIPT = """
import sys
from pathlib import Path

from wanamaker.engine.base import Posterior
from wanamaker.engine.summary import PredictiveSummary
import wanamaker.engine.pymc as pymc_engine


def _load_posterior(self, run_dir, model_spec, data):
    return Posterior(raw=object())


def _posterior_predictive(self, posterior, new_data, seed):
    mean = new_data["search"].astype(float) * 2.0 + new_data["tv"].astype(float) * 0.5
    return PredictiveSummary(
        periods=new_data["period"].astype(str).tolist(),
        mean=mean.tolist(),
        hdi_low=(mean * 0.8).tolist(),
        hdi_high=(mean * 1.2).tolist(),
        draws=[(mean * f).tolist() for f in (0.8, 1.0, 1.2)],
    )


pymc_engine.PyMCEngine.load_posterior = _load_posterior
pymc_engine.PyMCEngine.posterior_predictive = _posterior_predictive

import wanamaker

artifact_dir, data_csv, baseline, target = sys.argv[1:5]
run = wanamaker.load_run("{run_id}", artifact_dir, data_csv=data_csv)
rec = run.recommend_ramp(baseline, target)
card = run.trust_card()
print(rec.status, rec.recommended_fraction, ",".join(card.not_evaluated_dimension_names))
"""


def test_relocated_run_loads_in_a_new_process(tmp_path: Path) -> None:
    """Copy the run and its data elsewhere, then load it from a fresh interpreter."""
    import shutil
    import subprocess
    import sys

    original = tmp_path / "original"
    original.mkdir()
    artifact_dir, csv = _run(original)
    moved = tmp_path / "moved"
    shutil.copytree(artifact_dir, moved / ".wanamaker")
    moved_csv = moved / "data.csv"
    shutil.copy2(csv, moved_csv)
    shutil.rmtree(original)  # the config's paths no longer resolve
    baseline, target = _ramp_plans(moved)
    script = moved / "load.py"
    script.write_text(_NEW_PROCESS_SCRIPT.replace("{run_id}", RUN_ID))

    src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(moved / ".wanamaker"),
            str(moved_csv),
            str(baseline),
            str(target),
        ],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(src)},
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    status, fraction, unevaluated = result.stdout.strip().splitlines()[-1].split(" ")
    assert (status, float(fraction)) == ("stage", 0.10)
    assert "prior_sensitivity" in unevaluated.split(",")
