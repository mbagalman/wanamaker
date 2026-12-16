"""NFR-5 metrics compare the historical window both runs cover (#159).

The benchmark used to compare each fit's ``mean_contribution``, which sums
over every row the fit saw, so appending four weeks registered as movement
in the history. These tests pin the corrected measurement without the
engine: per-period draws go through the refresh diff's own window code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wanamaker.benchmarks.loaders import BENCHMARK_DIR, load_refresh_stability
from wanamaker.benchmarks.refresh_stability import (
    refresh_stability_metrics,
    refresh_stability_spec,
)
from wanamaker.config import SeasonalityConfig
from wanamaker.engine.summary import ParameterSummary, PosteriorSummary

N_HISTORY = 128
N_ADDED = 4


def _periods(n: int) -> list[str]:
    return pd.date_range("2023-01-02", periods=n, freq="7D").strftime("%Y-%m-%d").tolist()


def _draws(rng: np.random.Generator, n_periods: int, level: float) -> np.ndarray:
    return level + rng.normal(0.0, level * 0.05, size=(200, n_periods))


def _history_and_extension() -> tuple[dict, dict]:
    """Historical draws, and the same draws with four new weeks appended."""
    rng = np.random.default_rng(7)
    history = {"tv": _draws(rng, N_HISTORY, 1_000.0), "search": _draws(rng, N_HISTORY, 400.0)}
    added = {ch: _draws(rng, N_ADDED, 900.0) for ch in history}
    extended = {ch: np.hstack([history[ch], added[ch]]) for ch in history}
    return history, extended


def _summary(n: int) -> PosteriorSummary:
    return PosteriorSummary(periods=_periods(n))


class TestHistoricalWindow:
    def test_unchanged_history_shows_zero_movement_when_four_weeks_are_appended(self) -> None:
        history, extended = _history_and_extension()

        m = refresh_stability_metrics(
            _summary(N_HISTORY), history, _summary(N_HISTORY + N_ADDED), extended
        )

        assert m.n_shared_periods == N_HISTORY
        assert m.n_new_periods == N_ADDED
        assert m.contribution_movement == {"tv": 0.0, "search": 0.0}
        assert m.average_movement == 0.0
        assert m.max_movement == 0.0
        assert m.unexplained_fraction == 0.0

    def test_full_window_totals_would_have_reported_movement(self) -> None:
        """What the old benchmark measured: the appended weeks look like a revision."""
        history, extended = _history_and_extension()
        full_window = {
            ch: abs(extended[ch].sum(axis=1).mean() - history[ch].sum(axis=1).mean())
            / history[ch].sum(axis=1).mean()
            for ch in history
        }
        # tv: 4 weeks at 900 added to 128 weeks at 1,000; search: 4 at 900 on 128 at 400.
        assert full_window["tv"] == pytest.approx(4 * 900 / (128 * 1_000), rel=0.02)
        assert full_window["search"] > 0.06

    def test_a_real_revision_to_history_is_measured(self) -> None:
        history, extended = _history_and_extension()
        revised = {**extended, "tv": extended["tv"] * 1.10}

        m = refresh_stability_metrics(
            _summary(N_HISTORY), history, _summary(N_HISTORY + N_ADDED), revised
        )

        assert m.contribution_movement["tv"] == pytest.approx(0.10)
        assert m.contribution_movement["search"] == 0.0
        assert m.average_movement == pytest.approx(0.05)
        assert m.max_movement == pytest.approx(0.10)

    def test_unexplained_fraction_counts_scalar_parameters_too(self) -> None:
        history, extended = _history_and_extension()
        before = PosteriorSummary(
            periods=_periods(N_HISTORY),
            parameters=[ParameterSummary("channel.tv.half_life", 2.0, 0.1, 1.8, 2.2)],
        )
        after = PosteriorSummary(
            periods=_periods(N_HISTORY + N_ADDED),
            parameters=[ParameterSummary("channel.tv.half_life", 4.0, 0.1, 3.8, 4.2)],
        )

        m = refresh_stability_metrics(before, history, after, extended)

        # One unexplained scalar move out of three movements (one parameter,
        # two contributions).
        assert m.unexplained_fraction == pytest.approx(1 / 3)

    def test_missing_period_labels_are_refused(self) -> None:
        history, extended = _history_and_extension()
        with pytest.raises(ValueError, match="period labels"):
            refresh_stability_metrics(PosteriorSummary(), history, _summary(132), extended)


class TestBenchmarkSpec:
    """The benchmark fits the spec ``fit`` / ``refresh`` would build."""

    def test_initial_spec_uses_production_defaults(self) -> None:
        _, _, gt = load_refresh_stability()
        spec = refresh_stability_spec(gt, BENCHMARK_DIR / "refresh_stability_base.csv")

        defaults = SeasonalityConfig()
        assert spec.seasonality is not None
        assert spec.seasonality.fourier_order == defaults.fourier_order == 2
        assert spec.seasonality.include_trend is defaults.trend is True
        assert list(spec.control_columns) == gt["control_columns"]
        assert [c.name for c in spec.channels] == [c["name"] for c in gt["channels"]]
        assert spec.channel_priors  # category defaults, as build_model_spec sets them
        assert not spec.anchor_priors

    def test_refresh_spec_anchors_every_parameter_at_the_medium_preset(self) -> None:
        _, _, gt = load_refresh_stability()
        previous = PosteriorSummary(
            parameters=[
                ParameterSummary("channel.tv.half_life", 2.0, 0.3, 1.5, 2.5),
                ParameterSummary("baseline.intercept", 10.0, 1.0, 8.0, 12.0),
            ]
        )

        spec = refresh_stability_spec(
            gt, BENCHMARK_DIR / "refresh_stability_base.csv", previous_summary=previous
        )

        assert spec.anchor_priors is not None
        assert set(spec.anchor_priors) == {"channel.tv.half_life", "baseline.intercept"}
        assert all(a.weight == 0.3 for a in spec.anchor_priors.values())
        assert spec.seasonality is not None and spec.seasonality.include_trend
