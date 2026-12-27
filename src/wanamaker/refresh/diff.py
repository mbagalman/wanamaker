"""Refresh diff report (FR-4.2).

Compares a current run's marginal posterior summaries to a previous run's,
emitting a structured per-parameter movement record. The classification of
each movement lives in ``classify.py``.

Two kinds of estimates are diffed:

- **Scalar parameters** (``PosteriorSummary.parameters``): adstock half-life,
  saturation EC50, saturation slope, ROI coefficients, intercept, controls.
  Identified by their dot-separated ``ParameterSummary.name``.

- **Channel contributions**: absolute contribution in target units, summed
  over the periods *both* runs cover. Named
  ``"channel.<channel>.contribution"`` in the diff output so they share the
  same namespace as scalar parameters. A refresh usually appends new weeks;
  comparing full-window totals would count the new weeks' contribution as
  movement in the historical estimate. New periods are reported separately
  (``RefreshDiff.new_periods`` / ``new_period_contributions``) and are not
  classified.

Parameters that appear in one summary but not the other (e.g. new channels
added on refresh) are silently skipped — the diff only covers the
intersection of both run's parameter sets.

A quantity that the summary holds twice is compared once, so it counts once
in the unexplained fraction (issue #155):

- ``channel.<channel>.decay`` is ``0.5 ** (1 / half_life)``; the diff keeps
  the half-life.
- A Weibull channel's ``half_life`` is
  ``weibull_scale * ln(2) ** (1 / weibull_shape)``; the diff keeps the two
  sampled parameters, shape and scale.
- ``baseline.level`` is the intercept plus the mean media contribution over
  the training rows. It is the coordinate the sampler works in, and that
  mean shifts when a refresh changes the training window; the diff keeps
  the intercept.

Each is left out only when its counterpart is present in both runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from wanamaker.intervals import hdi_interval

if TYPE_CHECKING:
    from wanamaker.engine.summary import PosteriorSummary
    from wanamaker.refresh.classify import MovementClass

INTERVAL_MASS = 0.95


@dataclass(frozen=True)
class ParameterMovement:
    """A single parameter's movement between two runs."""

    name: str
    previous_mean: float
    current_mean: float
    previous_ci: tuple[float, float]
    current_ci: tuple[float, float]
    movement_class: MovementClass | None = field(default=None)
    """Classification of the movement. ``None`` for diffs produced before
    classification was implemented (schema v1 artifacts)."""
    weakly_identified: bool | None = field(default=None)
    """Whether the current 95% interval is wider than the estimate's own
    magnitude (``classify.is_weakly_identified``). Reported beside the
    class and never changes it. ``None`` when the test does not apply (a
    parameter that can take either sign) or the diff predates the flag."""


@dataclass(frozen=True)
class ContributionInterval:
    """A channel's summed contribution over a set of periods, with its interval."""

    channel: str
    mean: float
    hdi_low: float
    hdi_high: float


@dataclass(frozen=True)
class ContributionWindows:
    """Two runs' channel contributions over the periods both runs cover.

    Built by ``contribution_windows`` from per-period posterior draws.
    """

    shared_periods: list[str]
    previous: dict[str, ContributionInterval]
    current: dict[str, ContributionInterval]
    new_periods: list[str]
    """Periods in the current run that the previous run did not cover."""
    new_period_contributions: list[ContributionInterval]
    """The current run's contribution over ``new_periods``, per channel."""


@dataclass(frozen=True)
class RefreshDiff:
    """The full diff between two runs."""

    previous_run_id: str
    current_run_id: str
    movements: list[ParameterMovement]
    comparison_start: str | None = None
    """First period of the window the contribution movements were summed
    over (the periods both runs cover). ``None`` when no window was used."""
    comparison_end: str | None = None
    n_comparison_periods: int | None = None
    new_periods: list[str] = field(default_factory=list)
    """Periods in the current run that the previous run did not cover."""
    new_period_contributions: list[ContributionInterval] = field(default_factory=list)
    """The current run's contribution over ``new_periods``. Reported, not
    classified: there is no earlier estimate to compare against."""
    contributions_compared: bool = True
    """``False`` when contribution movements were left out because the two
    runs' windows could not be aligned (e.g. a previous run saved before
    period labels were recorded)."""


def _interval(channel: str, draws: NDArray[np.float64]) -> ContributionInterval:
    low, high = hdi_interval(draws, INTERVAL_MASS)
    return ContributionInterval(
        channel=channel, mean=float(np.mean(draws)), hdi_low=low, hdi_high=high
    )


def contribution_windows(
    previous_draws: Mapping[str, NDArray[np.float64]],
    previous_periods: Sequence[str],
    current_draws: Mapping[str, NDArray[np.float64]],
    current_periods: Sequence[str],
) -> ContributionWindows:
    """Sum each run's contribution draws over the periods both runs cover.

    Each draw is summed over the shared periods first and the interval is
    taken over those per-draw totals, so it is a credible interval for the
    window total, not a sum of per-period interval endpoints.

    Args:
        previous_draws: Channel name to ``(n_draws, n_periods)`` draws for the
            previous run, columns ordered as ``previous_periods``.
        previous_periods: Period labels of the previous run's window.
        current_draws: Same for the current run.
        current_periods: Period labels of the current run's window.

    Returns:
        A ``ContributionWindows`` covering the channels present in both runs.
        New-period contributions cover every channel of the current run.

    Raises:
        ValueError: If a draws array does not have one column per period.
    """
    _check_columns(previous_draws, previous_periods, "previous")
    _check_columns(current_draws, current_periods, "current")
    previous_set = set(previous_periods)
    shared_set = previous_set.intersection(current_periods)
    shared = [p for p in current_periods if p in shared_set]
    prev_cols = [i for i, p in enumerate(previous_periods) if p in shared_set]
    curr_cols = [i for i, p in enumerate(current_periods) if p in shared_set]
    new_cols = [i for i, p in enumerate(current_periods) if p not in previous_set]

    previous: dict[str, ContributionInterval] = {}
    current: dict[str, ContributionInterval] = {}
    if shared:
        for channel, curr in current_draws.items():
            prev = previous_draws.get(channel)
            if prev is None:
                continue
            previous[channel] = _interval(channel, prev[:, prev_cols].sum(axis=1))
            current[channel] = _interval(channel, curr[:, curr_cols].sum(axis=1))
    new_period_contributions = (
        [_interval(c, d[:, new_cols].sum(axis=1)) for c, d in current_draws.items()]
        if new_cols
        else []
    )
    return ContributionWindows(
        shared_periods=shared,
        previous=previous,
        current=current,
        new_periods=[current_periods[i] for i in new_cols],
        new_period_contributions=new_period_contributions,
    )


def _check_columns(
    draws: Mapping[str, NDArray[np.float64]], periods: Sequence[str], which: str
) -> None:
    for channel, values in draws.items():
        if values.ndim != 2 or values.shape[1] != len(periods):
            raise ValueError(
                f"{which} run: contribution draws for {channel!r} have shape {values.shape}, "
                f"expected (n_draws, {len(periods)}) to match its period labels."
            )


def compute_diff(
    previous_summary: PosteriorSummary,
    current_summary: PosteriorSummary,
    previous_run_id: str,
    current_run_id: str,
    *,
    config_changed: bool = False,
    windows: ContributionWindows | None = None,
) -> RefreshDiff:
    """Compute the movement of every shared parameter between two model fits.

    Iterates over the intersection of parameters present in both summaries,
    builds a ``ParameterMovement`` for each, and classifies the movement
    using ``classify.classify_movement``.

    When ``config_changed`` is ``True``, movements that would otherwise be
    classified as ``UNEXPLAINED`` are promoted to ``USER_INDUCED`` per FR-4.3
    (the user intentionally altered configuration or priors between runs).

    Channel contributions are included under the name
    ``"channel.<channel>.contribution"`` so they appear alongside scalar
    parameters in the diff output. With ``windows`` they are compared over
    the periods both runs cover, and the current run's new periods are
    reported separately. Without ``windows``, the summaries' full-window
    totals are compared only when both summaries list the same periods
    (or neither lists any); otherwise contribution movements are left out
    and ``contributions_compared`` is ``False``.

    Args:
        previous_summary: ``PosteriorSummary`` from the earlier run.
        current_summary: ``PosteriorSummary`` from the later run.
        previous_run_id: Storage key for the earlier run.
        current_run_id: Storage key for the later run.
        config_changed: Whether the analytical configuration changed between
            the two runs (triggers ``USER_INDUCED`` for out-of-CI shifts).
        windows: Contributions over the shared periods, from
            ``contribution_windows``.

    Returns:
        A frozen ``RefreshDiff`` with one ``ParameterMovement`` per shared
        parameter, each carrying its ``MovementClass``.
    """
    from wanamaker.refresh.classify import (
        MovementClass,
        classify_movement,
        is_weakly_identified,
    )

    # --- scalar parameters ---
    prev_params = {p.name: p for p in previous_summary.parameters}
    curr_params = {p.name: p for p in current_summary.parameters}
    shared_names = prev_params.keys() & curr_params.keys()

    movements: list[ParameterMovement] = []

    for name, curr in curr_params.items():
        prev = prev_params.get(name)
        if prev is None or _duplicates_another_parameter(name, shared_names):
            continue
        cls = classify_movement((prev.hdi_low, prev.hdi_high), curr.mean)
        if config_changed and cls == MovementClass.UNEXPLAINED:
            cls = MovementClass.USER_INDUCED
        movements.append(
            ParameterMovement(
                name=name,
                previous_mean=prev.mean,
                current_mean=curr.mean,
                previous_ci=(prev.hdi_low, prev.hdi_high),
                current_ci=(curr.hdi_low, curr.hdi_high),
                movement_class=cls,
                weakly_identified=is_weakly_identified(
                    name, curr.mean, (curr.hdi_low, curr.hdi_high)
                ),
            )
        )

    # --- channel contributions ---
    prev_contribs: dict[str, ContributionInterval]
    curr_contribs: dict[str, ContributionInterval]
    contributions_compared = True
    if windows is not None:
        prev_contribs = windows.previous
        curr_contribs = windows.current
    elif previous_summary.periods == current_summary.periods:
        prev_contribs = _summary_contributions(previous_summary)
        curr_contribs = _summary_contributions(current_summary)
    else:
        prev_contribs, curr_contribs = {}, {}
        contributions_compared = False

    for channel, curr_contrib in curr_contribs.items():
        prev_contrib = prev_contribs.get(channel)
        if prev_contrib is None:
            continue
        cls = classify_movement((prev_contrib.hdi_low, prev_contrib.hdi_high), curr_contrib.mean)
        if config_changed and cls == MovementClass.UNEXPLAINED:
            cls = MovementClass.USER_INDUCED
        name = f"channel.{channel}.contribution"
        movements.append(
            ParameterMovement(
                name=name,
                previous_mean=prev_contrib.mean,
                current_mean=curr_contrib.mean,
                previous_ci=(prev_contrib.hdi_low, prev_contrib.hdi_high),
                current_ci=(curr_contrib.hdi_low, curr_contrib.hdi_high),
                movement_class=cls,
                weakly_identified=is_weakly_identified(
                    name, curr_contrib.mean, (curr_contrib.hdi_low, curr_contrib.hdi_high)
                ),
            )
        )

    shared = windows.shared_periods if windows is not None else []
    return RefreshDiff(
        previous_run_id=previous_run_id,
        current_run_id=current_run_id,
        movements=movements,
        comparison_start=shared[0] if shared else None,
        comparison_end=shared[-1] if shared else None,
        n_comparison_periods=len(shared) if windows is not None else None,
        new_periods=list(windows.new_periods) if windows is not None else [],
        new_period_contributions=(
            list(windows.new_period_contributions) if windows is not None else []
        ),
        contributions_compared=contributions_compared,
    )


def _duplicates_another_parameter(name: str, shared_names: AbstractSet[str]) -> bool:
    """Whether ``name`` restates a parameter that both runs also report.

    Args:
        name: Dot-separated parameter name.
        shared_names: Names present in both summaries.

    Returns:
        ``True`` for an adstock ``decay`` whose ``half_life`` is shared, for
        a ``half_life`` whose ``weibull_shape`` and ``weibull_scale`` are both
        shared, and for ``baseline.level`` when ``intercept`` is shared.
    """
    if name == "baseline.level":
        return "intercept" in shared_names
    prefix, _, leaf = name.rpartition(".")
    if leaf == "decay":
        return f"{prefix}.half_life" in shared_names
    if leaf == "half_life":
        return {f"{prefix}.weibull_shape", f"{prefix}.weibull_scale"} <= shared_names
    return False


def _summary_contributions(summary: PosteriorSummary) -> dict[str, ContributionInterval]:
    return {
        c.channel: ContributionInterval(
            channel=c.channel, mean=c.mean_contribution, hdi_low=c.hdi_low, hdi_high=c.hdi_high
        )
        for c in summary.channel_contributions
    }
