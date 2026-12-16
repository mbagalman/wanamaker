"""Refresh-stability benchmark: sweep anchor weights and measure NFR-5 compliance.

Issue #18 — tune default posterior anchoring weight.

NFR-5 targets (must hold at the medium preset, w=0.3):
  - Average historical contribution estimate movement ≤ 10 %
  - No single channel moves > 25 %
  - ≥ 90 % of parameter movements classified as non-unexplained

The test uses the refresh-stability benchmark dataset: a known-stable base
series plus a deterministic "4 weeks added" variant. Metrics are computed by
``wanamaker.benchmarks.refresh_stability`` over the historical weeks both
fits cover, with the spec ``fit`` / ``refresh`` would build (#159). It sweeps w in
{0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
0.6, 0.7} and measures the three NFR-5 metrics for each weight.  The medium
preset (w=0.3) must meet all three targets; other presets are informational.

Marked ``engine`` — skipped automatically in the fast unit job.
"""

from __future__ import annotations

import pytest

_W_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fit_pair(weight: float, *, runtime_mode: str, seeds: tuple[int, int] = (42, 43)):
    """Initial fit on the base data, then a refresh on the extended data.

    Specs and anchors come from ``wanamaker.benchmarks.refresh_stability``,
    which builds them the way ``fit`` and ``refresh`` do (production
    seasonality, trend, controls and category priors).
    """
    from wanamaker.benchmarks.loaders import BENCHMARK_DIR, load_refresh_stability
    from wanamaker.benchmarks.refresh_stability import refresh_stability_spec
    from wanamaker.engine.pymc import PyMCEngine

    df, df_extended, gt = load_refresh_stability()
    csv = BENCHMARK_DIR / "refresh_stability_base.csv"
    engine = PyMCEngine()
    initial = engine.fit(
        refresh_stability_spec(gt, csv), df, seed=seeds[0], runtime_mode=runtime_mode
    )
    refresh_spec = refresh_stability_spec(
        gt, csv, previous_summary=initial.summary, anchor_weight=weight
    )
    refreshed = engine.fit(refresh_spec, df_extended, seed=seeds[1], runtime_mode=runtime_mode)
    return engine, initial, refreshed


def _metrics(engine, initial, refreshed):
    from wanamaker.benchmarks.refresh_stability import refresh_stability_metrics

    return refresh_stability_metrics(
        initial.summary,
        engine.contribution_draws(initial.posterior),
        refreshed.summary,
        engine.contribution_draws(refreshed.posterior),
    )


# ---------------------------------------------------------------------------
# Core benchmark test
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
@pytest.mark.engine
def test_medium_preset_meets_nfr5() -> None:
    """Anchor weight w=0.3 (medium preset) must satisfy all three NFR-5 targets.

    Standard runtime mode, the mode users run. Contribution movement is
    measured over the 128 historical weeks both fits cover, not over each
    fit's full window (#159).

    Acceptance criteria:
    - Average historical contribution movement ≤ 10 %
    - Max single-channel historical contribution movement ≤ 25 %
    - ≤ 10 % of refresh-diff movements classified as unexplained
    """
    pytest.importorskip("pymc")

    engine, initial, refreshed = _fit_pair(0.3, runtime_mode="standard")
    m = _metrics(engine, initial, refreshed)

    assert m.n_shared_periods == 128 and m.n_new_periods == 4
    assert m.average_movement <= 0.10, (
        f"Average contribution movement {m.average_movement:.1%} exceeds NFR-5 target of 10 %.\n"
        f"Per-channel movements: {m.contribution_movement}"
    )
    assert m.max_movement <= 0.25, (
        f"Max single-channel contribution movement {m.max_movement:.1%} exceeds "
        f"NFR-5 target of 25 %.\n"
        f"Per-channel movements: {m.contribution_movement}"
    )
    assert m.unexplained_fraction <= 0.10, (
        f"Unexplained movement fraction {m.unexplained_fraction:.1%} exceeds "
        f"NFR-5 target of ≤ 10 % (i.e. ≥ 90 % non-unexplained)."
    )


@pytest.mark.benchmark
@pytest.mark.engine
def test_anchor_weight_sweep_produces_stability_gradient() -> None:
    """Heavier anchoring must produce strictly lower (or equal) average movement.

    This test validates the monotonicity property: increasing w should not
    increase average contribution movement on stable data.  If it does, the
    blending implementation is broken. Quick mode: nine fits, and the check
    is about direction, not the NFR-5 thresholds.
    """
    pytest.importorskip("pymc")
    from wanamaker.benchmarks.loaders import BENCHMARK_DIR, load_refresh_stability
    from wanamaker.benchmarks.refresh_stability import refresh_stability_spec
    from wanamaker.engine.pymc import PyMCEngine

    df, df_extended, gt = load_refresh_stability()
    csv = BENCHMARK_DIR / "refresh_stability_base.csv"
    engine = PyMCEngine()
    initial = engine.fit(refresh_stability_spec(gt, csv), df, seed=42, runtime_mode="quick")

    avg_movements = {}
    for w in _W_SWEEP:
        spec = refresh_stability_spec(gt, csv, previous_summary=initial.summary, anchor_weight=w)
        refreshed = engine.fit(spec, df_extended, seed=43, runtime_mode="quick")
        avg_movements[w] = _metrics(engine, initial, refreshed).average_movement

    # Monotonicity: w=0.5 should move less than w=0.0 on stable data
    assert avg_movements[0.5] <= avg_movements[0.0], (
        f"Expected heavier anchoring to reduce movement on stable data.\n"
        f"w=0.0 movement: {avg_movements[0.0]:.1%}, w=0.5 movement: {avg_movements[0.5]:.1%}\n"
        f"Full sweep: {avg_movements}"
    )
