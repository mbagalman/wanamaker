"""Plan inspection agrees with the forecast's own data preparation (#162).

No sampling: a stand-in ``PyMCRawPosterior`` carries the fitted history, and
the test runs the engine's real ``_forecast_data_updates`` on the data the
forecast adapter would send, then checks the inspection described exactly
that.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wanamaker.engine.base import Posterior
from wanamaker.engine.pymc import PyMCEngine, PyMCRawPosterior
from wanamaker.engine.summary import (
    ChannelContributionSummary,
    ParameterSummary,
    PosteriorSummary,
)
from wanamaker.forecast import inspect_plan
from wanamaker.forecast.posterior_predictive import load_plan
from wanamaker.saved_run import PosteriorBoundEngine

FITTED = pd.date_range("2024-01-01", periods=6, freq="W-MON")  # last fitted: 2024-02-05
TV_HISTORY = np.array([10.0, 12.0, 11.0, 13.0, 12.0, 14.0])
PROMO_HISTORY = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])


def _summary() -> PosteriorSummary:
    return PosteriorSummary(
        parameters=[
            ParameterSummary(
                name="control.promo.coefficient", mean=1.0, sd=0.1, hdi_low=0.8, hdi_high=1.2
            )
        ],
        channel_contributions=[
            ChannelContributionSummary(
                channel="tv",
                mean_contribution=100.0,
                hdi_low=80.0,
                hdi_high=120.0,
                observed_spend_min=10.0,
                observed_spend_max=14.0,
            )
        ],
    )


def _engine(*, control_means: dict[str, float] | None = None) -> PosteriorBoundEngine:
    raw = PyMCRawPosterior(
        idata=SimpleNamespace(
            constant_data={
                "data__channel__tv": SimpleNamespace(values=TV_HISTORY),
                "data__control__promo": SimpleNamespace(values=(PROMO_HISTORY - 0.3) / 0.5),
            }
        ),
        model=None,
        model_spec=SimpleNamespace(
            channels=[SimpleNamespace(name="tv")],
            control_columns=["promo"],
            seasonality=None,
        ),
        date_column="week",
        target_column="revenue",
        period_labels=[str(d.date()) for d in FITTED],
        control_means={"promo": 0.3} if control_means is None else control_means,
        control_stds={"promo": 0.5},
        train_start_timestamp=FITTED[0],
        n_train_periods=len(FITTED),
    )
    return PosteriorBoundEngine(PyMCEngine(), Posterior(raw=raw))


def _plan(start: str, tv: list[float], promo: list[float] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "period": [str(d.date()) for d in pd.date_range(start, periods=len(tv), freq="W-MON")],
            "tv": tv,
        }
    )
    if promo is not None:
        frame["promo"] = promo
    return frame


def _what_the_forecast_does(
    engine: PosteriorBoundEngine, plan: pd.DataFrame
) -> tuple[dict[str, np.ndarray], int]:
    """The model data ``posterior_predictive`` builds for ``plan``, without sampling."""
    loaded = load_plan(plan, ["tv"], control_columns=["promo"])
    data = engine._with_controls(loaded.data)
    raw = engine._posterior.raw
    updates, _, n_lead = engine._engine._forecast_data_updates(raw, data)
    return updates, n_lead


def test_gap_week_and_missing_control_match_the_forecast() -> None:
    engine = _engine()
    # Last fitted week is 5 Feb; the plan starts 26 Feb, so 12 and 19 Feb are a gap.
    plan = _plan("2024-02-26", [15.0, 16.0])

    inspection = inspect_plan(_summary(), plan, engine)
    updates, n_lead = _what_the_forecast_does(engine, plan)

    layout = inspection.layout
    assert (layout.history_periods, layout.gap_periods) == (6, 2)
    assert layout.placed_by_date and layout.plan_start == "2024-02-26"
    assert layout.overlapping_fitted_periods == 0
    assert n_lead == layout.history_periods + layout.gap_periods
    tv = updates["data__channel__tv"]
    np.testing.assert_array_equal(tv[:6], TV_HISTORY)
    np.testing.assert_array_equal(tv[6:8], [0.0, 0.0])  # the gap is zero spend
    np.testing.assert_array_equal(tv[8:], [15.0, 16.0])

    [promo] = inspection.controls
    assert (promo.column, promo.source, promo.values) == ("promo", "fitted_mean", [0.3, 0.3])
    # The forecast centres the same values: (0.3 - 0.3) / 0.5 = 0.
    np.testing.assert_allclose(
        updates["data__control__promo"][n_lead:], (np.array(promo.values) - 0.3) / 0.5
    )
    assert any("2 period(s) between the end of the fitted data" in n for n in inspection.notes)
    assert any("held at its average over the fitted data (0.3)" in n for n in inspection.notes)


def test_supplied_control_and_overlap_match_the_forecast() -> None:
    engine = _engine()
    # Starts on the fitted week of 29 Jan, so it replaces 29 Jan and 5 Feb.
    plan = _plan("2024-01-29", [15.0, 16.0, 17.0], promo=[1.0, 0.0, 1.0])

    inspection = inspect_plan(_summary(), plan, engine)
    updates, n_lead = _what_the_forecast_does(engine, plan)

    layout = inspection.layout
    assert (layout.history_periods, layout.gap_periods) == (4, 0)
    assert layout.overlapping_fitted_periods == 2
    assert n_lead == 4
    [promo] = inspection.controls
    assert (promo.source, promo.values) == ("supplied", [1.0, 0.0, 1.0])
    np.testing.assert_allclose(
        updates["data__control__promo"][n_lead:], (np.array([1.0, 0.0, 1.0]) - 0.3) / 0.5
    )
    assert any("The 2 fitted period(s) from that date on" in n for n in inspection.notes)
    assert not any("Control" in n for n in inspection.notes)


def test_control_without_a_fitted_mean_is_zero_and_says_so() -> None:
    engine = _engine(control_means={})
    plan = _plan("2024-02-12", [15.0])

    inspection = inspect_plan(_summary(), plan, engine)
    updates, n_lead = _what_the_forecast_does(engine, plan)

    [promo] = inspection.controls
    assert (promo.source, promo.values) == ("zero_fallback", [0.0])
    np.testing.assert_allclose(updates["data__control__promo"][n_lead:], [0.0])
    assert any("no fitted average" in n for n in inspection.notes)
    assert inspection.layout.gap_periods == 0  # 12 Feb follows 5 Feb directly


def test_inspection_rejects_what_the_forecast_rejects() -> None:
    engine = _engine()
    skipping = pd.DataFrame({"period": ["2024-02-12", "2024-02-26"], "tv": [1.0, 1.0]})
    with pytest.raises(ValueError, match="skips periods"):
        inspect_plan(_summary(), skipping, engine)


def test_saved_run_exposes_inspect_plan() -> None:
    from wanamaker.saved_run import SavedRun

    assert callable(SavedRun.inspect_plan)
