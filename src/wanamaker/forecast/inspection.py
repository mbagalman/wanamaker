"""Inspect a plan's assumptions before forecasting it (#162).

A forecast fills in some things silently: whole periods between the end of
the fitted data and a plan's first period are forecast with zero spend, a
dated plan that starts inside the fitted data replaces the fitted spend from
its start onward, and a control the plan leaves out is held at a default.
``inspect_plan`` reports all of that before any sampling, from the same code
the forecast runs, so the preview and the forecast cannot disagree.

Everything here runs locally and draws no samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import pandas as pd

from wanamaker.engine.summary import ForecastLayout, PosteriorSummary
from wanamaker.forecast.posterior_predictive import (
    ExtrapolationFlag,
    _channel_ranges,
    _control_columns_from_summary,
    _extrapolation_flags,
    load_plan,
)

ControlSource = Literal["supplied", "fitted_mean", "zero_fallback"]


@dataclass(frozen=True)
class ControlAssumption:
    """The values a control takes in a forecast, and where they come from."""

    column: str
    source: ControlSource
    """``"supplied"`` (from the plan), ``"fitted_mean"`` (the plan leaves it
    out; held at its average over the fitted data) or ``"zero_fallback"``
    (left out, and the run has no fitted average for it)."""
    values: list[float]
    """One value per plan period, as passed to the model."""


@dataclass(frozen=True)
class PlanInspection:
    """What a forecast of a plan will assume, computed without sampling."""

    periods: list[str]
    """The plan's periods, in order."""
    layout: ForecastLayout
    """How the plan lines up with the fitted data."""
    controls: list[ControlAssumption] = field(default_factory=list)
    """Each control's values and source; empty for a model without controls."""
    extrapolation_flags: list[ExtrapolationFlag] = field(default_factory=list)
    """Plan cells with spend outside the range the model saw."""
    notes: list[str] = field(default_factory=list)
    """Plain-English sentences for every assumption the forecast will make."""


class InspectableEngine(Protocol):
    """An engine adapter that can report a plan's layout and control fills."""

    def forecast_layout(self, new_data: pd.DataFrame) -> ForecastLayout:
        """Where the forecast would place ``new_data``."""
        ...

    def control_assumptions(self, new_data: pd.DataFrame) -> list[ControlAssumption]:
        """The control values the forecast would use for ``new_data``."""
        ...


def inspect_plan(
    posterior_summary: PosteriorSummary,
    plan: str | Path | pd.DataFrame,
    engine: InspectableEngine,
) -> PlanInspection:
    """Report what forecasting ``plan`` will assume, without sampling.

    The plan is loaded with ``load_plan`` exactly as ``forecast`` loads it;
    the layout and control values come from the engine adapter's own
    forecast-preparation code (``SavedRun.engine``).

    Args:
        posterior_summary: The run's posterior summary.
        plan: A plan CSV path or ``DataFrame``, in any layout ``forecast``
            accepts.
        engine: The loaded run's engine adapter (``SavedRun.engine``).

    Returns:
        A ``PlanInspection``.

    Raises:
        ValueError: If the plan is malformed, as ``forecast`` would.
    """
    channel_ranges = _channel_ranges(posterior_summary)
    loaded = load_plan(
        plan,
        list(channel_ranges),
        control_columns=_control_columns_from_summary(posterior_summary),
    )
    layout = engine.forecast_layout(loaded.data)
    controls = engine.control_assumptions(loaded.data)
    flags = _extrapolation_flags(loaded, channel_ranges)
    return PlanInspection(
        periods=list(loaded.periods),
        layout=layout,
        controls=controls,
        extrapolation_flags=flags,
        notes=_notes(layout, controls, flags),
    )


def _notes(
    layout: ForecastLayout,
    controls: list[ControlAssumption],
    flags: list[ExtrapolationFlag],
) -> list[str]:
    notes: list[str] = []
    if not layout.placed_by_date:
        after = f" ({layout.fitted_end})" if layout.fitted_end else ""
        notes.append(
            f"The plan has no usable dates, so it is placed directly after the last "
            f"fitted period{after}."
        )
    elif layout.gap_periods:
        notes.append(
            f"{layout.gap_periods} period(s) between the end of the fitted data "
            f"({layout.fitted_end}) and the plan's first period ({layout.plan_start}) are "
            "not in the plan. They are forecast with zero spend, so less carryover "
            "reaches the plan than if they had spend. Add them to the plan if spend is "
            "planned."
        )
    if layout.overlapping_fitted_periods:
        notes.append(
            f"The plan starts on {layout.plan_start}, inside the fitted data (which runs "
            f"to {layout.fitted_end}). The {layout.overlapping_fitted_periods} fitted "
            "period(s) from that date on are replaced by the plan."
        )
    for control in controls:
        if control.source == "fitted_mean":
            value = control.values[0] if control.values else 0.0
            notes.append(
                f"Control {control.column!r} is not in the plan, so it is held at its "
                f"average over the fitted data ({value:,.4g})."
            )
        elif control.source == "zero_fallback":
            notes.append(
                f"Control {control.column!r} is not in the plan and the run has no "
                "fitted average for it, so it is set to 0. Add it to the plan."
            )
    if flags:
        cells = len(flags)
        channels = sorted({flag.channel for flag in flags})
        notes.append(
            f"{cells} plan cell(s) have spend outside the range the model saw "
            f"({', '.join(channels)}); forecasts there extrapolate."
        )
    return notes


def control_assumptions_for(
    new_data: pd.DataFrame,
    control_columns: list[str],
    control_means: dict[str, Any],
) -> tuple[pd.DataFrame, list[ControlAssumption]]:
    """Fill the controls a plan leaves out, and say where every value came from.

    The one implementation behind both the forecast (``PosteriorBoundEngine``)
    and ``inspect_plan``: a missing control takes its fitted mean, or 0 when
    the run has none.

    Args:
        new_data: The loaded plan.
        control_columns: The model's control columns.
        control_means: Each control's mean over the fitted data.

    Returns:
        ``(data_for_engine, assumptions)``. ``data_for_engine`` is
        ``new_data`` itself when no control is missing.
    """
    data_for_engine = new_data
    assumptions: list[ControlAssumption] = []
    n_rows = len(new_data)
    for column in control_columns:
        if column in new_data.columns:
            values = [float(v) for v in pd.to_numeric(new_data[column])]
            assumptions.append(ControlAssumption(column, "supplied", values))
            continue
        if data_for_engine is new_data:
            data_for_engine = new_data.copy()
        if column in control_means:
            value = float(control_means[column])
            source: ControlSource = "fitted_mean"
        else:
            value = 0.0
            source = "zero_fallback"
        data_for_engine[column] = value
        assumptions.append(ControlAssumption(column, source, [value] * n_rows))
    return data_for_engine, assumptions
