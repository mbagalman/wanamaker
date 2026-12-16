"""NFR-5 refresh-stability metrics, measured the way ``wanamaker refresh`` reports them.

NFR-5 is about revisions to *historical* estimates: when four weeks are
appended and the model is refreshed, how much do the estimates for the
weeks both runs cover move? Each run's ``ChannelContributionSummary`` sums a
channel's contribution over every row it was fitted on, so comparing those
totals directly would count the new weeks' contribution as movement (#159).
These helpers therefore go through the same code as the refresh diff:
``contribution_windows`` sums each run's per-period draws over the shared
periods, and ``compute_diff`` classifies every movement.

The benchmark spec is built through ``build_model_spec`` from a config with
production defaults (yearly cycle, trend, controls, category priors), and the
refresh anchors come from ``anchor_priors_from_summary``, as in ``refresh``.

The three NFR-5 targets (PRD NFR-5; ``tests/benchmarks/test_refresh_stability.py``):

- average historical contribution movement at most 10%;
- no single channel's historical contribution moving more than 25%;
- at most 10% of movements in the refresh diff classified as unexplained.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from wanamaker.engine.summary import PosteriorSummary
from wanamaker.model.spec import ModelSpec


@dataclass(frozen=True)
class RefreshStabilityMetrics:
    """NFR-5 metrics for one initial fit and its refresh."""

    contribution_movement: dict[str, float]
    """Per channel: ``|current - previous| / |previous|`` of the mean
    contribution summed over the periods both runs cover."""
    average_movement: float
    max_movement: float
    unexplained_fraction: float
    """Share of the refresh diff's movements (scalar parameters and
    contributions) classified ``UNEXPLAINED``; the FR-4.5 headline metric."""
    n_shared_periods: int
    n_new_periods: int


def refresh_stability_metrics(
    previous_summary: PosteriorSummary,
    previous_draws: Mapping[str, NDArray[np.float64]],
    current_summary: PosteriorSummary,
    current_draws: Mapping[str, NDArray[np.float64]],
) -> RefreshStabilityMetrics:
    """Compute the three NFR-5 metrics over the historical window both runs cover.

    Args:
        previous_summary: Summary of the initial fit; must list its periods.
        previous_draws: Channel to ``(n_draws, n_periods)`` contribution draws
            of the initial fit, columns in ``previous_summary.periods`` order
            (``PyMCEngine.contribution_draws``).
        current_summary: Summary of the refresh; must list its periods.
        current_draws: The refresh's contribution draws, likewise.

    Returns:
        The metrics. Channels whose previous contribution is exactly zero are
        left out of the movement ratios.

    Raises:
        ValueError: If either summary has no period labels, the runs share
            no periods, or a draws array does not match its periods.

    Examples:
        >>> import numpy as np
        >>> from wanamaker.engine.summary import PosteriorSummary
        >>> history = np.full((4, 3), 10.0)
        >>> extended = np.hstack([history, np.full((4, 1), 50.0)])
        >>> before = PosteriorSummary(periods=["w1", "w2", "w3"])
        >>> after = PosteriorSummary(periods=["w1", "w2", "w3", "w4"])
        >>> m = refresh_stability_metrics(before, {"tv": history}, after, {"tv": extended})
        >>> m.contribution_movement, m.n_shared_periods, m.n_new_periods
        ({'tv': 0.0}, 3, 1)
    """
    from wanamaker.refresh.classify import unexplained_fraction
    from wanamaker.refresh.diff import compute_diff, contribution_windows

    if not previous_summary.periods or not current_summary.periods:
        raise ValueError("Both summaries must list their period labels.")
    windows = contribution_windows(
        previous_draws, previous_summary.periods, current_draws, current_summary.periods
    )
    if not windows.shared_periods:
        raise ValueError("The two runs share no periods; there is no history to compare.")
    diff = compute_diff(previous_summary, current_summary, "initial", "refresh", windows=windows)
    movement = {
        channel: abs(windows.current[channel].mean - previous.mean) / abs(previous.mean)
        for channel, previous in windows.previous.items()
        if channel in windows.current and previous.mean != 0.0
    }
    values = list(movement.values())
    return RefreshStabilityMetrics(
        contribution_movement=movement,
        average_movement=float(np.mean(values)) if values else 0.0,
        max_movement=float(max(values)) if values else 0.0,
        unexplained_fraction=unexplained_fraction(diff.movements),
        n_shared_periods=len(windows.shared_periods),
        n_new_periods=len(windows.new_periods),
    )


def refresh_stability_spec(
    metadata: Mapping[str, Any],
    csv_path: Path,
    *,
    previous_summary: PosteriorSummary | None = None,
    anchor_weight: float | None = None,
) -> ModelSpec:
    """The ``ModelSpec`` ``fit`` / ``refresh`` would build for the benchmark data.

    Uses a ``WanamakerConfig`` with every analytical setting at its default,
    so the yearly cycle, trend, control columns and category priors match a
    user's run. With ``previous_summary``, adds refresh anchors at
    ``anchor_weight`` (the ``medium`` preset when omitted).

    Args:
        metadata: The benchmark's metadata (``load_refresh_stability``).
        csv_path: Path recorded in the config; it is not read.
        previous_summary: Initial fit to anchor to, for the refresh spec.
        anchor_weight: Mixture weight on the previous posterior.

    Returns:
        The model spec.
    """
    from wanamaker.config import ChannelConfig, DataConfig, WanamakerConfig
    from wanamaker.model.builder import build_model_spec
    from wanamaker.refresh.anchor import (
        ANCHOR_PRESETS,
        DEFAULT_ANCHOR_STRENGTH,
        anchor_priors_from_summary,
    )

    cfg = WanamakerConfig(
        data=DataConfig(
            csv_path=csv_path,
            date_column=metadata["date_column"],
            target_column=metadata["target_column"],
            spend_columns=[ch["name"] for ch in metadata["channels"]],
            control_columns=list(metadata.get("control_columns", [])),
        ),
        channels=[
            ChannelConfig(name=ch["name"], category=ch["category"]) for ch in metadata["channels"]
        ],
    )
    spec = build_model_spec(cfg)
    if previous_summary is None:
        return spec
    weight = ANCHOR_PRESETS[DEFAULT_ANCHOR_STRENGTH] if anchor_weight is None else anchor_weight
    return dataclasses.replace(
        spec, anchor_priors=anchor_priors_from_summary(previous_summary, weight)
    )
