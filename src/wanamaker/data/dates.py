"""Date cadence checks shared by the diagnostic, plan loading and the engine.

Adstock carries spend forward one row at a time, so it treats consecutive rows
as consecutive periods. A missing week therefore shortens the decay across the
gap: with a weekly decay of 0.5, a pulse three weeks back should carry
``0.5 ** 3 = 12.5%`` but carries ``50%`` if the two weeks in between are
missing. Trend and seasonality use elapsed calendar time, so the model's
dynamics also disagree with each other. Wanamaker refuses irregular dates
rather than guess what happened in the missing periods
(docs/references/adstock_and_saturation.md; BRD/PRD Section 5.1).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

#: An interval longer than this multiple of the expected one counts as a gap,
#: and one shorter than the expected interval divided by it counts as too close.
#: 1.5 tolerates month-length variation (28-31 days) in monthly data.
GAP_TOLERANCE = 1.5


@dataclass(frozen=True)
class DateGap:
    """Two consecutive dates whose interval does not fit the cadence.

    Attributes:
        before: The earlier date.
        after: The later date.
    """

    before: pd.Timestamp
    after: pd.Timestamp

    def describe(self) -> str:
        """Return ``"YYYY-MM-DD -> YYYY-MM-DD"`` for use in error messages."""
        return f"{self.before.date()} -> {self.after.date()}"


def parse_dates(values: Iterable[object]) -> pd.Series | None:
    """Parse period labels as dates, or return ``None`` if any label isn't one.

    Labels are parsed as strings, so integer labels (``1, 2, 3``) are not
    read as nanosecond timestamps. pandas' "could not infer format" warning
    is silenced: labels like ``"Q1"`` are expected and simply return ``None``.

    Examples:
        >>> parse_dates(["2024-01-01", "2024-01-08"]).dt.day.tolist()
        [1, 8]
        >>> parse_dates(["Q1", "Q2"]) is None
        True
    """
    labels = pd.Series([str(value) for value in values])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dates = pd.to_datetime(labels, errors="coerce")
    if dates.isna().any():
        return None
    return dates


def expected_interval(dates: pd.Series) -> pd.Timedelta | None:
    """Return the data's cadence: the most common positive interval.

    Ties go to the smallest interval so the result is deterministic.

    Args:
        dates: Parsed dates, in any order; duplicates and NaT are ignored.

    Returns:
        The expected interval, or ``None`` with fewer than two distinct dates.

    Examples:
        >>> weeks = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-22"]))
        >>> expected_interval(weeks)
        Timedelta('7 days 00:00:00')
    """
    unique = pd.Series(dates.dropna().drop_duplicates()).sort_values()
    intervals = unique.diff().dropna()
    positive = intervals[intervals > pd.Timedelta(0)]
    if positive.empty:
        return None
    cadence: pd.Timedelta = positive.mode().min()
    return cadence


def average_interval(dates: pd.Series) -> pd.Timedelta | None:
    """Return the average length of a regular period, for counting periods.

    The most common interval suits gap checks, but months vary: 36 months
    divided by 31 days is 35.4, one month short after rounding. This averages
    the intervals that fit the cadence (within ``GAP_TOLERANCE`` of the most
    common one), so skipped periods don't stretch it. Regular weekly data
    gives exactly seven days.

    Args:
        dates: Parsed dates, in any order; duplicates and NaT are ignored.

    Returns:
        The average interval, or ``None`` with fewer than two distinct dates.

    Examples:
        >>> months = pd.Series(pd.date_range("2023-01-01", periods=13, freq="MS"))
        >>> round(average_interval(months) / pd.Timedelta(days=1), 2)
        30.42
    """
    expected = expected_interval(dates)
    if expected is None:
        return None
    intervals = pd.Series(dates.dropna().drop_duplicates()).sort_values().diff().dropna()
    regular = intervals[
        (intervals >= expected / GAP_TOLERANCE) & (intervals <= expected * GAP_TOLERANCE)
    ]
    average: pd.Timedelta = pd.Timedelta(regular.mean())
    return average


def find_date_gaps(
    dates: pd.Series,
    interval: pd.Timedelta | None = None,
) -> list[DateGap]:
    """Return every place where consecutive dates are further apart than the cadence.

    Args:
        dates: Parsed dates, in any order; duplicates and NaT are ignored.
        interval: The expected cadence. Defaults to ``expected_interval(dates)``;
            pass the fitted data's cadence when checking a short plan, whose
            own dates can't reveal it.

    Returns:
        The gaps in date order. Empty when the dates are regular or there are
        fewer than two of them.

    Examples:
        >>> weeks = pd.Series(pd.to_datetime(
        ...     ["2024-01-01", "2024-01-08", "2024-01-15", "2024-02-05"]
        ... ))
        >>> [gap.describe() for gap in find_date_gaps(weeks)]
        ['2024-01-15 -> 2024-02-05']
    """
    unique = pd.Series(dates.dropna().drop_duplicates()).sort_values().reset_index(drop=True)
    if len(unique) < 2:
        return []
    if interval is None:
        interval = expected_interval(unique)
        if interval is None:
            return []
    threshold = interval * GAP_TOLERANCE
    gaps: list[DateGap] = []
    for before, after in zip(unique.iloc[:-1], unique.iloc[1:], strict=True):
        if after - before > threshold:
            gaps.append(DateGap(before=pd.Timestamp(before), after=pd.Timestamp(after)))
    return gaps


def find_close_dates(dates: pd.Series, interval: pd.Timedelta) -> list[DateGap]:
    """Return every place where consecutive dates are closer than the cadence allows.

    The mirror image of ``find_date_gaps``. Adstock decays once per row, so a
    daily plan run through a weekly model would decay seven times in a week:
    at a weekly decay of 0.5, ``0.5 ** 7 = 0.8%`` of a pulse would be left
    after a week instead of 50%.

    Args:
        dates: Parsed dates, in any order; duplicates and NaT are ignored.
        interval: The expected cadence, normally the fitted data's.

    Returns:
        The pairs of dates that are too close, in date order.

    Examples:
        >>> days = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]))
        >>> [pair.describe() for pair in find_close_dates(days, pd.Timedelta(days=7))]
        ['2024-01-01 -> 2024-01-02']
    """
    unique = pd.Series(dates.dropna().drop_duplicates()).sort_values().reset_index(drop=True)
    threshold = interval / GAP_TOLERANCE
    return [
        DateGap(before=pd.Timestamp(before), after=pd.Timestamp(after))
        for before, after in zip(unique.iloc[:-1], unique.iloc[1:], strict=True)
        if after - before < threshold
    ]


def describe_gaps(gaps: list[DateGap], limit: int = 3) -> str:
    """Return a short, comma-separated list of gaps for an error message.

    Examples:
        >>> gap = DateGap(pd.Timestamp("2024-01-15"), pd.Timestamp("2024-02-05"))
        >>> describe_gaps([gap])
        '2024-01-15 -> 2024-02-05'
    """
    shown = ", ".join(gap.describe() for gap in gaps[:limit])
    extra = len(gaps) - limit
    return f"{shown} (and {extra} more)" if extra > 0 else shown
