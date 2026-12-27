"""Unit tests for spend-aware diagnostic checks from issue #13."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wanamaker.diagnose.checks import (
    check_collinearity,
    check_spend_variation,
    check_target_leakage,
    check_variable_count,
)
from wanamaker.diagnose.readiness import CheckSeverity


def test_spend_variation_flags_constant_channel() -> None:
    df = pd.DataFrame({"tv": [100.0] * 12, "search": np.linspace(10.0, 100.0, 12)})

    results = check_spend_variation(df, ["tv", "search"])

    assert len(results) == 1
    assert results[0].name == "spend_variation"
    assert results[0].severity == CheckSeverity.WARNING
    assert "'tv'" in results[0].message


def test_spend_variation_flags_low_cv_channel() -> None:
    df = pd.DataFrame({"display": [100.0, 101.0, 99.0, 100.5, 99.5]})

    results = check_spend_variation(df, ["display"], threshold=0.10)

    assert len(results) == 1
    assert "coefficient of variation" in results[0].message


def test_spend_variation_ignores_variable_channel() -> None:
    df = pd.DataFrame({"search": [10.0, 50.0, 90.0, 130.0, 170.0]})

    results = check_spend_variation(df, ["search"])

    assert results == []


def test_collinearity_flags_paid_channel_pair() -> None:
    df = pd.DataFrame(
        {
            "tv": [10.0, 20.0, 30.0, 40.0, 50.0],
            "ctv": [11.0, 21.0, 31.0, 41.0, 51.0],
            "search": [5.0, 30.0, 15.0, 45.0, 25.0],
        }
    )

    results = check_collinearity(df, ["tv", "ctv", "search"], [])

    assert len(results) == 1
    assert results[0].name == "collinearity"
    assert results[0].severity == CheckSeverity.WARNING
    assert "'tv'" in results[0].message
    assert "'ctv'" in results[0].message
    assert "channel 'tv' from that of channel 'ctv'" in results[0].message


def test_collinearity_flags_paid_control_pair() -> None:
    df = pd.DataFrame(
        {
            "social": [10.0, 20.0, 30.0, 40.0, 50.0],
            "promo_index": [50.0, 40.0, 30.0, 20.0, 10.0],
        }
    )

    results = check_collinearity(df, ["social"], ["promo_index"])

    assert len(results) == 1
    assert "'promo_index'" in results[0].message
    assert "channel 'social' from that of control 'promo_index'" in results[0].message


def test_collinearity_ignores_uncorrelated_pairs() -> None:
    df = pd.DataFrame(
        {
            "tv": [10.0, 20.0, 10.0, 20.0, 10.0, 20.0],
            "search": [5.0, 5.0, 30.0, 30.0, 55.0, 55.0],
        }
    )

    results = check_collinearity(df, ["tv", "search"], [])

    assert results == []


def test_variable_count_ready_when_observations_cover_predictors() -> None:
    df = pd.DataFrame({"target": range(40)})

    result = check_variable_count(df, ["tv", "search"], ["promo"], observations_per_variable=10)

    assert result.name == "variable_count"
    assert result.severity == CheckSeverity.INFO


def test_variable_count_warns_when_predictor_count_is_too_high() -> None:
    df = pd.DataFrame({"target": range(20)})

    result = check_variable_count(df, ["tv", "search"], ["promo"], observations_per_variable=10)

    assert result.severity == CheckSeverity.WARNING
    assert "at least 30" in result.message


def test_target_leakage_flags_control_correlated_with_target() -> None:
    df = pd.DataFrame(
        {
            "revenue": [100.0, 200.0, 300.0, 400.0, 500.0],
            "conversion_rate": [10.0, 20.0, 30.0, 40.0, 50.0],
            "holiday": [0.0, 1.0, 0.0, 1.0, 0.0],
        }
    )

    results = check_target_leakage(df, "revenue", ["conversion_rate", "holiday"])

    assert len(results) == 1
    assert results[0].name == "target_leakage"
    assert results[0].severity == CheckSeverity.WARNING
    assert "'conversion_rate'" in results[0].message


def test_target_leakage_ignores_normal_controls() -> None:
    df = pd.DataFrame(
        {
            "revenue": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            "holiday": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        }
    )

    results = check_target_leakage(df, "revenue", ["holiday"])

    assert results == []


def test_invalid_threshold_raises() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]})

    with pytest.raises(ValueError, match="threshold"):
        check_collinearity(df, ["x"], ["y"], threshold=1.5)


# ---------------------------------------------------------------------------
# Two spend-variation levels and the collinearity threshold (issue #157)
# ---------------------------------------------------------------------------


def test_spend_variation_levels_are_shared_across_modules() -> None:
    from wanamaker.engine.pymc import SPEND_INVARIANT_CV_THRESHOLD
    from wanamaker.spend_variation import SPEND_FIXED_CV, SPEND_LOW_VARIATION_CV
    from wanamaker.trust_card.compute import SPEND_CV_THRESHOLD

    assert SPEND_INVARIANT_CV_THRESHOLD == SPEND_FIXED_CV == 0.05
    assert SPEND_CV_THRESHOLD == SPEND_LOW_VARIATION_CV == 0.10


def test_spend_variation_message_says_the_curve_is_fixed_below_the_lower_level() -> None:
    # CV = 0.02: below 0.05, so the engine fixes the curve.
    df = pd.DataFrame({"display": [98.0, 102.0] * 10})
    (result,) = check_spend_variation(df, ["display"])
    assert "nearly constant" in result.message
    assert "fixes them at the prior" in result.message


def test_spend_variation_message_says_the_curve_is_estimated_between_the_levels() -> None:
    # CV = 0.08: between 0.05 and 0.10, so the engine still estimates the curve.
    df = pd.DataFrame({"display": [92.0, 108.0] * 10})
    (result,) = check_spend_variation(df, ["display"])
    assert "low variation" in result.message
    assert "still estimates" in result.message


def test_collinearity_default_threshold_is_the_reference_docs() -> None:
    from wanamaker.diagnose.checks import COLLINEARITY_THRESHOLD

    assert COLLINEARITY_THRESHOLD == 0.85
    # Correlation of these two columns is 0.866 (= sqrt(3) / 2).
    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    z = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    df = pd.DataFrame({"tv": x, "ctv": np.sqrt(3.0) / 2.0 * x + 0.5 * z})
    (result,) = check_collinearity(df, ["tv", "ctv"], [])
    assert "0.866" in result.message
    assert check_collinearity(df, ["tv", "ctv"], [], threshold=0.90) == []


# ---------------------------------------------------------------------------
# Cadence and carryover-start notes (issue #153)
# ---------------------------------------------------------------------------


def _dated(periods: int, freq: str, **columns: float) -> pd.DataFrame:
    frame = pd.DataFrame({"date": pd.date_range("2022-01-03", periods=periods, freq=freq)})
    for name, value in columns.items():
        frame[name] = value
    return frame


def test_cadence_is_quiet_for_weekly_data() -> None:
    from wanamaker.diagnose.checks import check_cadence

    assert check_cadence(_dated(60, "7D"), "date") == []


def test_cadence_notes_monthly_data_and_the_half_life_conversion() -> None:
    from wanamaker.diagnose.checks import check_cadence

    (note,) = check_cadence(_dated(36, "MS"), "date")
    assert note.severity == CheckSeverity.INFO
    assert "30.4 days" in note.message
    # 6 weeks = 42 days = 1.4 monthly rows.
    assert "1.4 rows" in note.message


def test_carryover_start_worked_example() -> None:
    """Half-life 6 weeks: d = 0.5 ** (1/6); d ** (t + 1) >= 0.1 for t = 0..18, 19 rows."""
    from wanamaker.diagnose.checks import check_carryover_start

    (note,) = check_carryover_start(_dated(100, "7D", tv=50.0), "date", {"tv": 6.0})
    assert note.severity == CheckSeverity.INFO
    assert "first 19 rows (19% of the data)" in note.message


def test_carryover_start_is_quiet_for_short_carryover_and_long_history() -> None:
    from wanamaker.diagnose.checks import check_carryover_start

    # Half-life 1 week: 3 rows of 100. Half-life 6 weeks over 200 rows: 19 rows, 9.5%.
    assert check_carryover_start(_dated(100, "7D", search=50.0), "date", {"search": 1.0}) == []
    assert check_carryover_start(_dated(200, "7D", tv=50.0), "date", {"tv": 6.0}) == []


def test_carryover_start_is_quiet_when_the_channel_starts_inside_the_data() -> None:
    from wanamaker.diagnose.checks import check_carryover_start

    df = _dated(100, "7D", tv=50.0)
    df.loc[0, "tv"] = 0.0
    assert check_carryover_start(df, "date", {"tv": 6.0}) == []


def test_carryover_start_counts_rows_at_the_data_cadence() -> None:
    """Monthly rows: d = 0.5 ** (4.345 / 6) = 0.605, so 4 rows stay above 10%."""
    from wanamaker.diagnose.checks import check_carryover_start

    (note,) = check_carryover_start(_dated(36, "MS", tv=50.0), "date", {"tv": 6.0})
    assert "first 4 rows (11% of the data)" in note.message


def test_carryover_start_handles_extreme_half_lives_without_warnings() -> None:
    """A decay that would round to 0 or 1 must not warn or overflow."""
    import warnings

    from wanamaker.diagnose.checks import check_carryover_start

    df = _dated(100, "7D", tv=50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_carryover_start(df, "date", {"tv": 1e-6}) == []
        (note,) = check_carryover_start(df, "date", {"tv": 1e18})
    assert "first 100 rows (100% of the data)" in note.message


def test_carryover_start_rejects_bad_arguments() -> None:
    from wanamaker.diagnose.checks import check_carryover_start

    df = _dated(100, "7D", tv=50.0)
    with pytest.raises(ValueError, match="missing_share"):
        check_carryover_start(df, "date", {"tv": 6.0}, missing_share=1.5)
    with pytest.raises(ValueError, match="must be positive"):
        check_carryover_start(df, "date", {"tv": 0.0})
