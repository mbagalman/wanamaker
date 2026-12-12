"""Tests for the shared date-cadence helpers in ``wanamaker.data.dates``."""

from __future__ import annotations

import pandas as pd
import pytest

from wanamaker.data.dates import (
    DateGap,
    average_interval,
    describe_gaps,
    expected_interval,
    find_close_dates,
    find_date_gaps,
)


def _dates(*values: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values)))


def test_expected_interval_is_most_common_step() -> None:
    dates = _dates("2024-01-01", "2024-01-08", "2024-01-15", "2024-02-05")
    assert expected_interval(dates) == pd.Timedelta(days=7)


def test_expected_interval_needs_two_dates() -> None:
    assert expected_interval(_dates("2024-01-01")) is None


def test_finds_a_three_week_gap_in_weekly_data() -> None:
    dates = _dates("2024-01-01", "2024-01-08", "2024-01-15", "2024-02-05", "2024-02-12")
    assert find_date_gaps(dates) == [
        DateGap(pd.Timestamp("2024-01-15"), pd.Timestamp("2024-02-05"))
    ]


def test_unsorted_and_duplicate_dates_are_normalised() -> None:
    dates = _dates("2024-01-15", "2024-01-01", "2024-01-08", "2024-01-08")
    assert find_date_gaps(dates) == []


def test_explicit_interval_catches_a_two_row_plan_that_skips_weeks() -> None:
    # Two rows alone look regular; against a weekly cadence they skip a week.
    dates = _dates("2024-01-01", "2024-01-15")
    assert find_date_gaps(dates) == []
    assert len(find_date_gaps(dates, pd.Timedelta(days=7))) == 1


def test_monthly_data_is_regular() -> None:
    dates = pd.Series(pd.date_range("2023-01-01", periods=24, freq="MS"))
    assert find_date_gaps(dates) == []


def test_daily_dates_are_too_close_for_a_weekly_cadence() -> None:
    dates = pd.Series(pd.date_range("2024-01-01", periods=7, freq="D"))
    assert find_date_gaps(dates, pd.Timedelta(days=7)) == []
    close = find_close_dates(dates, pd.Timedelta(days=7))
    assert len(close) == 6
    assert close[0] == DateGap(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"))


def test_close_dates_accept_matching_cadence_and_month_lengths() -> None:
    weeks = pd.Series(pd.date_range("2024-01-01", periods=8, freq="7D"))
    assert find_close_dates(weeks, pd.Timedelta(days=7)) == []
    months = pd.Series(pd.date_range("2023-01-01", periods=12, freq="MS"))
    assert find_close_dates(months, pd.Timedelta(days=31)) == []


def test_average_interval_is_exact_for_weeks_and_averages_months() -> None:
    weeks = pd.Series(pd.date_range("2024-01-01", periods=30, freq="7D"))
    assert average_interval(weeks) == pd.Timedelta(days=7)
    months = pd.Series(pd.date_range("2023-01-01", periods=13, freq="MS"))
    assert average_interval(months) / pd.Timedelta(days=1) == pytest.approx(365 / 12)
    assert average_interval(pd.Series(pd.to_datetime(["2024-01-01"]))) is None


def test_average_interval_ignores_skipped_periods() -> None:
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15", "2024-03-04"]))
    assert average_interval(dates) == pd.Timedelta(days=7)


def test_describe_gaps_truncates() -> None:
    gaps = [
        DateGap(pd.Timestamp(f"2024-0{m}-01"), pd.Timestamp(f"2024-0{m}-22")) for m in range(1, 6)
    ]
    text = describe_gaps(gaps)
    assert text.startswith("2024-01-01 -> 2024-01-22")
    assert text.endswith("(and 2 more)")
