"""Individual diagnostic checks (FR-2.2).

Each check is a pure function from input data to a ``CheckResult``. Keeping
them independent makes them straightforward to unit-test against the named
benchmark datasets in NFR-7.

Checks to implement (FR-2.2):
- history_length      (target: 78+ weeks, warning below 52)
- missing_values
- spend_variation     (low coefficient of variation per channel)
- collinearity        (paid-vs-paid and paid-vs-control)
- variable_count      (1:10 rule vs. observation count)
- date_regularity     (gaps and duplicates)
- target_stability    (outliers, structural breaks)
- target_leakage      (control corr to target above 0.95)
- revenue_scale       (revenue target over 100x media spend; #116)
- cadence             (note when rows are not weekly; #153)
- carryover_start     (note when early rows understate carryover; #153)
- structural_breaks   (change-point detection on residuals)

Acceptance criteria for each check are pinned to the named benchmark
datasets — see FR-2.2 acceptance and NFR-7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wanamaker.data.dates import (
    average_interval,
    describe_gaps,
    expected_interval,
    find_date_gaps,
)
from wanamaker.diagnose.readiness import CheckResult, CheckSeverity
from wanamaker.spend_variation import SPEND_FIXED_CV, SPEND_LOW_VARIATION_CV

# Pairwise correlation at or above which two predictors are flagged
# (docs/references/adstock_and_saturation.md §6.5).
COLLINEARITY_THRESHOLD: float = 0.85

# Carryover-start note (issue #153). A row counts as affected while the
# carryover missing from before the first row is more than this share of the
# channel's steady-state adstocked spend; the note is given when more than
# CARRYOVER_START_ROW_SHARE of the rows are affected.
CARRYOVER_START_MISSING_SHARE: float = 0.10
CARRYOVER_START_ROW_SHARE: float = 0.10

# Rows this far from seven days apart are reported as not weekly.
_WEEKLY_TOLERANCE_DAYS: float = 0.5

# Yearly Fourier pairs removed before the structural-break scan, and the
# history needed to tell a yearly cycle from a level shift.
_BREAK_FOURIER_ORDER = 2
_BREAK_SEASONAL_MIN_DAYS = 2 * 365.25

# ---------------------------------------------------------------------------
# Internal helpers for structural-break detection
# ---------------------------------------------------------------------------

_MIN_SEGMENT = 12  # minimum periods on each side of a candidate break
_F_THRESHOLD = 15.0  # F-statistic threshold to declare a break significant
_MAX_BREAKS = 3  # greedy binary segmentation ceiling


def _seg_ssr(
    cs: np.ndarray,
    cs2: np.ndarray,
    a: int,
    b: int,
) -> float:
    """Sum of squared residuals for the segment [a, b) around its mean.

    Uses pre-built prefix-sum arrays for O(1) evaluation per candidate.
    The formula avoids a full refit:
        SSR = sum(r^2) - (sum(r))^2 / n
    which equals the within-segment sum of squares around the segment mean.

    The ``max(0.0, ...)`` guard prevents floating-point cancellation from
    producing a tiny negative SSR on near-constant or near-linear segments.
    """
    ns = b - a
    if ns <= 1:
        return 0.0
    return max(0.0, float((cs2[b] - cs2[a]) - (cs[b] - cs[a]) ** 2 / ns))


def _find_best_break(
    resid: np.ndarray,
    cs: np.ndarray,
    cs2: np.ndarray,
    lo: int,
    hi: int,
) -> tuple[int, float]:
    """Return the index and F-statistic of the best single break in [lo, hi).

    Scans all candidate break points in [lo+MIN_SEGMENT, hi-MIN_SEGMENT] and
    picks the one that minimises the sum of squared residuals in both halves.
    Returns ``(-1, 0.0)`` if the segment is too short to contain a valid break.
    """
    n = hi - lo
    if n < 2 * _MIN_SEGMENT + 1:
        return -1, 0.0

    ssr_full = _seg_ssr(cs, cs2, lo, hi)
    best_ssr = ssr_full
    best_t = -1

    for t_star in range(lo + _MIN_SEGMENT, hi - _MIN_SEGMENT):
        ssr = _seg_ssr(cs, cs2, lo, t_star) + _seg_ssr(cs, cs2, t_star, hi)
        if ssr < best_ssr:
            best_ssr = ssr
            best_t = t_star

    if best_t == -1:
        return -1, 0.0

    # F-statistic: improvement in fit relative to residual variance
    df_resid = n - 2
    if best_ssr == 0.0 or df_resid <= 0:
        return -1, 0.0
    f_stat = (ssr_full - best_ssr) / (best_ssr / df_resid)
    return best_t, f_stat


def _trend_and_season_fit(dates: pd.Series, y: np.ndarray) -> np.ndarray:
    """Least-squares fit of a linear trend, plus a yearly cycle on long series.

    The design is an intercept and the row index. When the dates span at
    least two years it also has ``sin`` and ``cos`` of
    ``2 * pi * k * days / 365.25`` for ``k = 1, 2``, the Fourier form of the
    model's default baseline (Taylor & Letham, 2018).

    Args:
        dates: Parsed dates, sorted ascending.
        y: Target values in the same order.

    Returns:
        Fitted values, the same length as ``y``.
    """
    n = len(y)
    columns = [np.ones(n, dtype=float), np.arange(n, dtype=float)]
    days = ((dates - dates.iloc[0]) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    if days[-1] >= _BREAK_SEASONAL_MIN_DAYS:
        for k in range(1, _BREAK_FOURIER_ORDER + 1):
            angle = 2.0 * np.pi * k * days / 365.25
            columns.append(np.sin(angle))
            columns.append(np.cos(angle))
    design = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted: np.ndarray = design @ coef
    return fitted


def _absolute_correlation(df: pd.DataFrame, left: str, right: str) -> float | None:
    """Return absolute Pearson correlation, or None for degenerate pairs."""
    pair = pd.DataFrame(
        {
            left: pd.to_numeric(df[left], errors="raise"),
            right: pd.to_numeric(df[right], errors="raise"),
        }
    ).dropna()
    if len(pair) < 2:
        return None

    left_std = float(pair[left].std(ddof=0))
    right_std = float(pair[right].std(ddof=0))
    if left_std == 0.0 or right_std == 0.0:
        return None

    return abs(float(pair[left].corr(pair[right])))


# ---------------------------------------------------------------------------
# Public check functions
# ---------------------------------------------------------------------------


def check_history_length(df: pd.DataFrame, date_column: str) -> CheckResult:
    """Assess whether the CSV has enough weekly history for MMM.

    Per FR-2.2, 78+ weeks is the target, fewer than 52 weeks is a warning, and
    fewer than 26 weeks is a blocker.

    Args:
        df: Input data frame.
        date_column: Name of the date column.

    Returns:
        A ``CheckResult`` with INFO, WARNING, or BLOCKER severity.

    Raises:
        KeyError: If ``date_column`` is absent from ``df``.
        ValueError: If the date column cannot be parsed as datetimes.
    """
    dates = pd.to_datetime(df[date_column])
    n_periods = int(dates.dropna().nunique())

    if n_periods < 26:
        return CheckResult(
            name="history_length",
            severity=CheckSeverity.BLOCKER,
            message=(
                f"Only {n_periods} unique periods were found in '{date_column}'. "
                "MMM is not recommended below 26 weekly observations."
            ),
        )

    if n_periods < 52:
        return CheckResult(
            name="history_length",
            severity=CheckSeverity.WARNING,
            message=(
                f"Only {n_periods} unique periods were found in '{date_column}'. "
                "MMM can fit below 52 weeks, but results should be treated with caution."
            ),
        )

    return CheckResult(
        name="history_length",
        severity=CheckSeverity.INFO,
        message=f"{n_periods} unique periods were found in '{date_column}'.",
    )


def check_date_regularity(df: pd.DataFrame, date_column: str) -> list[CheckResult]:
    """Detect duplicate dates and likely gaps in the date column.

    The expected cadence is inferred from the most common positive interval
    between sorted unique dates, using the smallest interval as a deterministic
    tie-break. Duplicate dates are blockers because they make the row grain
    ambiguous. Gaps are blockers too: adstock advances one row at a time, so a
    missing period would shorten the decay across it (see
    ``wanamaker.data.dates``).

    Args:
        df: Input data frame.
        date_column: Name of the date column.

    Returns:
        List of detected date regularity issues. Empty when none are found.

    Raises:
        KeyError: If ``date_column`` is absent from ``df``.
        ValueError: If the date column cannot be parsed as datetimes.
    """
    dates = pd.to_datetime(df[date_column])
    results: list[CheckResult] = []

    duplicate_mask = dates.duplicated(keep=False)
    if bool(duplicate_mask.any()):
        duplicate_count = int(duplicate_mask.sum())
        unique_duplicate_dates = int(dates[duplicate_mask].nunique())
        results.append(
            CheckResult(
                name="date_regularity",
                severity=CheckSeverity.BLOCKER,
                message=(
                    f"'{date_column}' has {duplicate_count} rows on "
                    f"{unique_duplicate_dates} duplicate date(s). Each period must have one row."
                ),
            )
        )

    unique_dates = pd.Series(dates.dropna().drop_duplicates())
    if len(unique_dates) < 3:
        return results

    interval = expected_interval(unique_dates)
    gaps = find_date_gaps(unique_dates, interval)
    if gaps and interval is not None:
        expected_days = int(interval / pd.Timedelta(days=1))
        results.append(
            CheckResult(
                name="date_regularity",
                severity=CheckSeverity.BLOCKER,
                message=(
                    f"'{date_column}' has {len(gaps)} gap(s) in a series spaced about "
                    f"{expected_days} day(s) apart: {describe_gaps(gaps)}. Carryover is "
                    "computed row by row, so a missing period would make spend before it "
                    "decay too little. Add a row for each missing period (zero spend if "
                    "nothing ran, with the actual outcome), or fit on a stretch without gaps."
                ),
            )
        )

    return results


def check_missing_values(df: pd.DataFrame) -> list[CheckResult]:
    """Report missing values in any CSV column.

    Args:
        df: Input data frame.

    Returns:
        One warning ``CheckResult`` per column containing missing values. Empty
        when the data frame has no missing values.
    """
    results: list[CheckResult] = []
    missing_counts = df.isna().sum()

    for column, count in missing_counts[missing_counts > 0].items():
        results.append(
            CheckResult(
                name="missing_values",
                severity=CheckSeverity.WARNING,
                message=f"Column '{column}' has {int(count)} missing value(s).",
            )
        )

    return results


def check_target_stability(df: pd.DataFrame, target_column: str) -> list[CheckResult]:
    """Flag extreme outliers in the target series.

    Uses a robust modified z-score based on median absolute deviation (MAD).
    When MAD is zero, the check falls back to the interquartile range. This is
    deterministic and intentionally conservative for small CSV-only diagnostics.

    Args:
        df: Input data frame.
        target_column: Name of the numeric target column.

    Returns:
        A single warning when extreme target outliers are detected, otherwise
        an empty list.

    Raises:
        KeyError: If ``target_column`` is absent from ``df``.
        ValueError: If the target column cannot be converted to numeric values.
    """
    target = pd.to_numeric(df[target_column], errors="raise").dropna()
    if len(target) < 4:
        return []

    median = float(target.median())
    deviations = (target - median).abs()
    mad = float(deviations.median())

    if mad > 0.0:
        modified_z = 0.6745 * deviations / mad
        outlier_mask = modified_z > 6.0
    else:
        q1 = float(target.quantile(0.25))
        q3 = float(target.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0.0:
            return []
        lower = q1 - 3.0 * iqr
        upper = q3 + 3.0 * iqr
        outlier_mask = (target < lower) | (target > upper)

    if not bool(outlier_mask.any()):
        return []

    outlier_count = int(outlier_mask.sum())
    return [
        CheckResult(
            name="target_stability",
            severity=CheckSeverity.WARNING,
            message=(
                f"'{target_column}' has {outlier_count} extreme outlier(s). "
                "Inspect these periods before fitting; one-off spikes can distort MMM estimates."
            ),
        )
    ]


def check_spend_variation(
    df: pd.DataFrame,
    spend_columns: list[str],
    threshold: float = SPEND_LOW_VARIATION_CV,
    fixed_threshold: float = SPEND_FIXED_CV,
) -> list[CheckResult]:
    """Flag spend columns with too little observed variation for MMM.

    Uses coefficient of variation, ``std / abs(mean)``, per FR-2.2. Constant
    and all-zero spend columns are flagged because saturation and adstock
    parameters cannot be learned from invariant spend.

    The message says which of the two levels in ``wanamaker.spend_variation``
    the column falls under: below ``fixed_threshold`` the model fixes the
    channel's curve at the prior; between the two it estimates the curve but
    the data say little about it.

    Args:
        df: Input data frame.
        spend_columns: Paid media spend columns to inspect.
        threshold: Minimum acceptable coefficient of variation.
        fixed_threshold: Coefficient of variation below which the model
            treats the channel as spend-invariant.

    Returns:
        One warning ``CheckResult`` per low-variation spend column.

    Raises:
        KeyError: If any spend column is absent from ``df``.
        ValueError: If any spend column cannot be converted to numeric values,
            or if ``threshold`` is negative.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative; got {threshold!r}")

    results: list[CheckResult] = []
    for column in spend_columns:
        values = pd.to_numeric(df[column], errors="raise").dropna()
        if values.empty:
            cv = 0.0
        else:
            mean_abs = abs(float(values.mean()))
            std = float(values.std(ddof=0))
            cv = 0.0 if mean_abs == 0.0 else std / mean_abs

        if cv < threshold:
            results.append(
                CheckResult(
                    name="spend_variation",
                    severity=CheckSeverity.WARNING,
                    message=(
                        f"Spend column '{column}' is nearly constant "
                        f"(coefficient of variation {cv:.3f}, below {fixed_threshold:.3f}). "
                        "The model will not estimate this channel's carryover or "
                        "saturation curve; it fixes them at the prior and estimates only "
                        "the size of the effect."
                        if cv < fixed_threshold
                        else f"Spend column '{column}' has low variation "
                        f"(coefficient of variation {cv:.3f}, threshold {threshold:.3f}). "
                        "The model still estimates this channel's saturation curve, but "
                        "it will rest mostly on the prior, and saturation and ROI may be "
                        "weakly identified."
                    ),
                )
            )

    return results


def check_collinearity(
    df: pd.DataFrame,
    spend_columns: list[str],
    control_columns: list[str],
    threshold: float = COLLINEARITY_THRESHOLD,
) -> list[CheckResult]:
    """Flag highly correlated paid/control predictor pairs.

    The default threshold, 0.85, is the reference doc's (§6.5). The check is
    pairwise: it does not see one channel tracking a combination of others,
    or spend that follows the season.

    Args:
        df: Input data frame.
        spend_columns: Paid media spend columns.
        control_columns: Non-media control columns.
        threshold: Absolute Pearson correlation at or above which to warn.

    Returns:
        One warning ``CheckResult`` per highly correlated predictor pair.

    Raises:
        KeyError: If any predictor column is absent from ``df``.
        ValueError: If any predictor column cannot be converted to numeric
            values, or if ``threshold`` is outside ``[0, 1]``.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be in [0, 1]; got {threshold!r}")

    results: list[CheckResult] = []
    pairs: list[tuple[str, str, str]] = []
    for left_idx, left in enumerate(spend_columns):
        for right in spend_columns[left_idx + 1 :]:
            pairs.append((left, right, "channel"))
    for spend_column in spend_columns:
        for control_column in control_columns:
            pairs.append((spend_column, control_column, "control"))

    for left, right, right_kind in pairs:
        corr = _absolute_correlation(df, left, right)
        if corr is None or corr < threshold:
            continue
        results.append(
            CheckResult(
                name="collinearity",
                severity=CheckSeverity.WARNING,
                message=(
                    f"'{left}' and '{right}' are highly correlated "
                    f"(absolute correlation {corr:.3f}). The model may have trouble "
                    f"separating the effect of channel '{left}' from that of "
                    f"{right_kind} '{right}'."
                ),
            )
        )

    return results


def check_variable_count(
    df: pd.DataFrame,
    spend_columns: list[str],
    control_columns: list[str],
    observations_per_variable: int = 10,
) -> CheckResult:
    """Apply the FR-2.2 1:10 observations-to-predictors rule.

    Args:
        df: Input data frame.
        spend_columns: Paid media spend columns.
        control_columns: Non-media control columns.
        observations_per_variable: Minimum observations expected per predictor.

    Returns:
        ``INFO`` when the rule is satisfied, otherwise ``WARNING``.

    Raises:
        ValueError: If ``observations_per_variable`` is less than 1.
    """
    if observations_per_variable < 1:
        raise ValueError(
            f"observations_per_variable must be at least 1; got {observations_per_variable!r}"
        )

    n_observations = len(df)
    n_predictors = len(spend_columns) + len(control_columns)
    required = n_predictors * observations_per_variable

    if n_predictors == 0 or n_observations >= required:
        return CheckResult(
            name="variable_count",
            severity=CheckSeverity.INFO,
            message=(
                f"{n_observations} observations for {n_predictors} predictor(s); "
                f"minimum recommended is {required}."
            ),
        )

    return CheckResult(
        name="variable_count",
        severity=CheckSeverity.WARNING,
        message=(
            f"{n_observations} observations for {n_predictors} predictor(s). "
            f"The 1:{observations_per_variable} rule recommends at least {required}; "
            "estimates may be unstable."
        ),
    )


def check_target_leakage(
    df: pd.DataFrame,
    target_column: str,
    control_columns: list[str],
    threshold: float = 0.95,
) -> list[CheckResult]:
    """Flag controls that are likely derived from the target.

    Per FR-2.2, any control variable with absolute correlation to the target at
    or above 0.95 is a leakage candidate.

    Args:
        df: Input data frame.
        target_column: Numeric target column.
        control_columns: Non-media control columns to compare against target.
        threshold: Absolute Pearson correlation at or above which to warn.

    Returns:
        One warning ``CheckResult`` per likely leakage control.

    Raises:
        KeyError: If ``target_column`` or any control column is absent from
            ``df``.
        ValueError: If any compared column cannot be converted to numeric
            values, or if ``threshold`` is outside ``[0, 1]``.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be in [0, 1]; got {threshold!r}")

    results: list[CheckResult] = []
    for column in control_columns:
        corr = _absolute_correlation(df, target_column, column)
        if corr is None or corr < threshold:
            continue
        results.append(
            CheckResult(
                name="target_leakage",
                severity=CheckSeverity.WARNING,
                message=(
                    f"Control column '{column}' is highly correlated with "
                    f"'{target_column}' (absolute correlation {corr:.3f}). "
                    "It may be derived from the target and should be inspected before fitting."
                ),
            )
        )

    return results


REVENUE_TO_SPEND_WARNING_RATIO = 100.0
"""Total target over total media spend above which a ``revenue`` target is
questioned (#116).

Media usually runs at about 2-20% of revenue, a ratio of roughly 5 to 50. With
``target_type: revenue`` the coefficient prior assumes the target is money in
the same currency as spend and centres each channel's ROI on 1.0 (break-even,
``model/priors.py``). A much larger ratio usually means the target is in other
units (conversions, units, leads) or spend is recorded at a different scale
(thousands), and then that prior would hold strong channels near break-even.
On the PyMC-Marketing ROAS dataset (ratio about 270) the revenue prior returned
ROI near 1 against true values of 93 and 171; ``target_type: other`` recovered
both inside their intervals.
"""


def check_revenue_scale(
    df: pd.DataFrame,
    target_column: str,
    spend_columns: list[str],
    max_ratio: float = REVENUE_TO_SPEND_WARNING_RATIO,
) -> list[CheckResult]:
    """Warn when a ``revenue`` target is implausibly large next to media spend.

    Run only when the config says the target is revenue. It compares the
    target's total with total media spend over the rows where the target is
    present. It does not change the model; it tells the analyst to check
    ``target_type``.

    Args:
        df: Input data frame.
        target_column: Numeric target column.
        spend_columns: Media spend columns.
        max_ratio: Target-to-spend ratio above which to warn.

    Returns:
        One warning, or an empty list.

    Raises:
        KeyError: If the target or a spend column is absent from ``df``.
        ValueError: If ``max_ratio`` is not positive.

    Examples:
        >>> import pandas as pd
        >>> ok = pd.DataFrame({"revenue": [1000.0, 1100.0], "tv": [50.0, 60.0]})
        >>> check_revenue_scale(ok, "revenue", ["tv"])
        []
        >>> units = pd.DataFrame({"sales": [30000.0, 31000.0], "tv": [50.0, 60.0]})
        >>> check_revenue_scale(units, "sales", ["tv"])[0].severity.value
        'warning'
    """
    if max_ratio <= 0:
        raise ValueError(f"max_ratio must be positive; got {max_ratio!r}")
    missing = [col for col in [target_column, *spend_columns] if col not in df.columns]
    if missing:
        raise KeyError(f"column(s) not found: {missing}")
    target = pd.to_numeric(df[target_column], errors="coerce")
    rows = target.notna()
    spend = df.loc[rows, spend_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    total_spend = float(np.nansum(spend))
    total_target = float(target[rows].sum())
    if total_spend <= 0 or total_target <= 0:
        return []
    ratio = total_target / total_spend
    if ratio <= max_ratio:
        return []
    return [
        CheckResult(
            name="revenue_scale",
            severity=CheckSeverity.WARNING,
            message=(
                f"'{target_column}' totals {ratio:,.0f} times total media spend. "
                "The config treats it as revenue in the same currency as spend, "
                "and with that setting the model expects each channel to return "
                "around 1 per unit spent. Media usually costs 2-20% of revenue, "
                f"a ratio of about 5 to 50. If '{target_column}' is conversions, "
                "units or leads, or spend is recorded in thousands, set "
                "'target_type: other' in the data section; otherwise strong "
                "channels will be estimated near break-even."
            ),
        )
    ]


def check_cadence(df: pd.DataFrame, date_column: str) -> list[CheckResult]:
    """Note when the rows are not a week apart (issue #153).

    Weekly data is the design center. Other regular cadences are accepted:
    carryover half-lives, which the priors and reports state in weeks, are
    converted to the data's row length by the engine. The note says so, and
    that the history-length guidance is written for weekly rows.

    Args:
        df: Input data frame.
        date_column: Name of the date column.

    Returns:
        One ``INFO`` result for non-weekly data, otherwise an empty list.

    Raises:
        KeyError: If ``date_column`` is absent from ``df``.
        ValueError: If the date column cannot be parsed as datetimes.

    Examples:
        >>> import pandas as pd
        >>> weekly = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=6, freq="7D")})
        >>> check_cadence(weekly, "d")
        []
        >>> monthly = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=6, freq="MS")})
        >>> check_cadence(monthly, "d")[0].severity.value
        'info'
    """
    period = average_interval(pd.to_datetime(df[date_column]))
    if period is None:
        return []
    days = period / pd.Timedelta(days=1)
    if abs(days - 7.0) <= _WEEKLY_TOLERANCE_DAYS:
        return []
    return [
        CheckResult(
            name="cadence",
            severity=CheckSeverity.INFO,
            message=(
                f"Rows in '{date_column}' are about {days:.1f} days apart, not weekly. "
                "Wanamaker is designed around weekly data. Carryover half-lives are "
                "stated in weeks and are converted to this row length, so a 6-week "
                f"half-life is {6.0 * 7.0 / days:.1f} rows here. The history-length "
                "guidance (78+ periods) was written for weekly rows."
            ),
        )
    ]


def check_carryover_start(
    df: pd.DataFrame,
    date_column: str,
    half_life_weeks: dict[str, float],
    missing_share: float = CARRYOVER_START_MISSING_SHARE,
    row_share: float = CARRYOVER_START_ROW_SHARE,
) -> list[CheckResult]:
    """Note channels whose early rows understate carryover (issue #153).

    Adstock starts from zero: ``A_t = X_t + d * A_{t-1}`` with nothing before
    the first row (reference doc §2.1). For a channel that was already
    running, the carryover from earlier spend is missing. If spend before the
    data ran at a steady level, the missing part at row ``t`` (counting from
    0) is ``d ** (t + 1)`` of the steady-state adstocked spend ``X / (1 - d)``,
    so it falls below ``missing_share`` after
    ``ceil(ln(missing_share) / ln(d)) - 1`` rows, about 3.3 half-lives at 10%.
    The count assumes geometric decay; for a Weibull channel with shape above
    1 it overstates the rows affected.

    A channel is reported when it has spend in the first row and those rows
    are more than ``row_share`` of the data. ``d`` comes from the channel's
    prior-median half-life, converted from weeks to the data's row length.

    The check changes nothing in the model. It tells the analyst which
    channel's early estimates lean on the baseline, and that more history
    shrinks the share affected.

    Args:
        df: Input data frame.
        date_column: Name of the date column.
        half_life_weeks: Prior-median half-life in weeks, per spend column.
            Columns absent from ``df`` are ignored.
        missing_share: Share of steady-state adstocked spend still missing at
            which a row counts as affected; in ``(0, 1)``.
        row_share: Share of rows affected above which to report; in ``[0, 1)``.

    Returns:
        One ``INFO`` result per reported channel.

    Raises:
        KeyError: If ``date_column`` is absent from ``df``.
        ValueError: If ``missing_share`` or ``row_share`` is out of range, or
            a half-life is not positive.

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "week": pd.date_range("2024-01-01", periods=100, freq="7D"),
        ...     "tv": [50.0] * 100,
        ... })
        >>> (note,) = check_carryover_start(df, "week", {"tv": 6.0})
        >>> "first 19 rows" in note.message
        True
        >>> check_carryover_start(df, "week", {"tv": 1.0})
        []
    """
    if not 0 < missing_share < 1:
        raise ValueError(f"missing_share must be in (0, 1); got {missing_share!r}")
    if not 0 <= row_share < 1:
        raise ValueError(f"row_share must be in [0, 1); got {row_share!r}")
    dates = pd.to_datetime(df[date_column])
    period = average_interval(dates)
    weeks_per_row = 1.0 if period is None else period / pd.Timedelta(days=7)
    n_rows = len(df)
    if n_rows == 0 or not weeks_per_row > 0:
        return []
    # Position of the earliest date; NaT sorts last.
    first_row = int(np.argsort(dates.to_numpy(), kind="stable")[0])

    results: list[CheckResult] = []
    for column, half_life in half_life_weeks.items():
        if column not in df.columns:
            continue
        if half_life <= 0:
            raise ValueError(f"half-life for '{column}' must be positive; got {half_life!r}")
        first_spend = float(pd.to_numeric(df[column], errors="coerce").iloc[first_row])
        if not first_spend > 0:
            continue
        # ln(missing_share) / ln(d) with d = 0.5 ** (weeks_per_row / half_life),
        # written without d so an extreme ratio cannot round d to 0 or 1.
        rows_needed = half_life * -np.log2(missing_share) / weeks_per_row
        affected = n_rows if rows_needed > n_rows else max(int(np.ceil(rows_needed)) - 1, 0)
        if affected / n_rows <= row_share:
            continue
        results.append(
            CheckResult(
                name="carryover_start",
                severity=CheckSeverity.INFO,
                message=(
                    f"'{column}' was already spending in the first row. The model treats "
                    "spend before the data starts as zero, so with this channel's typical "
                    f"carryover (half-life about {half_life:g} weeks) the first {affected} "
                    f"rows ({affected / n_rows:.0%} of the data) are missing more than "
                    f"{missing_share:.0%} of the effect carried over from earlier spend. "
                    "In those rows that effect is credited to the baseline instead. A "
                    "longer history makes the affected share smaller."
                ),
            )
        )
    return results


def check_structural_breaks(
    df: pd.DataFrame,
    target_column: str,
    date_column: str,
) -> list[CheckResult]:
    """Detect structural breaks (level or trend shifts) in the target series.

    Uses a greedy binary segmentation algorithm with an O(n) prefix-sum scan
    so the entire check runs in a few milliseconds even for long series. No
    external dependencies beyond numpy and pandas are required.

    Algorithm:
    1. Parse ``date_column`` as dates, then sort by it and extract the target
       values. Sorting the raw column would order non-ISO date strings
       (``"12/01/2024"``) alphabetically.
    2. Remove a linear trend so the scan detects *level/slope changes*
       rather than a trend itself. With two years of history or more, a
       yearly cycle (two sine/cosine pairs, as in the model's default
       baseline) is removed in the same least-squares fit; otherwise a
       seasonal peak can read as a level shift. Shorter series cannot tell a
       yearly cycle from a shift, so only the trend is removed.
    3. Build prefix-sum arrays for O(1) SSR evaluation.
    4. Iteratively find the best single break in the current set of segments
       (greedy binary segmentation), accepting breaks where the F-statistic
       exceeds ``_F_THRESHOLD`` (default 15.0).
    5. Stop after ``_MAX_BREAKS`` (default 3) breaks or when no remaining
       segment contains a significant break.

    Each accepted break is returned as a separate ``CheckResult`` with
    ``WARNING`` severity. An empty list means no significant breaks were found.

    The check is config-independent and deterministic (issue #14 decision).

    Args:
        df: Input data frame; must contain ``target_column`` and ``date_column``.
        target_column: Name of the numeric target (e.g. revenue) column.
        date_column: Name of the date column (parseable by ``pd.to_datetime``).

    Returns:
        List of ``CheckResult`` objects, one per detected structural break,
        ordered by break date. Empty if no significant breaks are found.

    Raises:
        KeyError: If ``target_column`` or ``date_column`` is absent from ``df``.
        ValueError: If the target column contains non-numeric or all-NaN values.
    """
    dates_all = pd.to_datetime(df[date_column])
    y_series = pd.to_numeric(df[target_column], errors="raise")
    valid_mask = dates_all.notna() & y_series.notna()
    order = dates_all.loc[valid_mask].sort_values(kind="stable").index
    dates = dates_all.loc[order].reset_index(drop=True)
    y = y_series.loc[order].to_numpy(dtype=float)
    n = len(y)

    if n < 2 * _MIN_SEGMENT + 1:
        return []

    # Remove the global linear trend, and the yearly cycle when the history
    # is long enough, so the scan targets *changes in level or slope*.
    resid = y - _trend_and_season_fit(dates, y)

    # Guard against near-constant or near-perfectly-linear series where
    # floating-point residuals are essentially numerical noise. If the
    # residual std is negligible relative to the data scale, there is
    # nothing to detect and the prefix-sum F-statistic is undefined.
    y_std = float(np.std(y))
    resid_std = float(np.std(resid))
    # Skip the scan if:
    #   - the target has no variation (constant series): y_std == 0
    #   - the residuals are exactly zero
    #   - the residual variation is negligible relative to the data scale
    #     (e.g. a near-perfect linear trend where polyfit leaves only
    #     floating-point noise in the residuals)
    if y_std == 0.0 or resid_std == 0.0 or resid_std / y_std < 1e-10:
        return []

    # Prefix-sum arrays for O(1) segment SSR evaluation.
    cs = np.empty(n + 1, dtype=float)
    cs2 = np.empty(n + 1, dtype=float)
    cs[0] = 0.0
    cs2[0] = 0.0
    cs[1:] = np.cumsum(resid)
    cs2[1:] = np.cumsum(resid**2)

    # Greedy binary segmentation: maintain a list of (lo, hi) segments,
    # grow it by splitting the segment with the best significant break.
    segments: list[tuple[int, int]] = [(0, n)]
    break_indices: list[int] = []

    for _ in range(_MAX_BREAKS):
        candidate_t = -1
        candidate_f = 0.0
        candidate_seg_idx = -1

        for seg_idx, (lo, hi) in enumerate(segments):
            t_star, f_stat = _find_best_break(resid, cs, cs2, lo, hi)
            if t_star != -1 and f_stat > candidate_f:
                candidate_f = f_stat
                candidate_t = t_star
                candidate_seg_idx = seg_idx

        if candidate_t == -1 or candidate_f < _F_THRESHOLD:
            break

        lo, hi = segments[candidate_seg_idx]
        segments[candidate_seg_idx] = (lo, candidate_t)
        segments.insert(candidate_seg_idx + 1, (candidate_t, hi))
        break_indices.append(candidate_t)

    if not break_indices:
        return []

    results: list[CheckResult] = []
    for idx in sorted(break_indices):
        break_date = dates.iloc[idx]
        date_str = break_date.strftime("%Y-%m-%d")
        message = (
            f"Structural break detected near {date_str} in '{target_column}'. "
            "The target series shows a significant level or slope shift at this "
            "point. Consider whether an external event (e.g. COVID-19, product "
            "launch, channel mix change) explains it. If so, add a binary control "
            "variable covering the affected period before fitting."
        )
        results.append(
            CheckResult(
                name="structural_breaks",
                severity=CheckSeverity.WARNING,
                message=message,
            )
        )
    return results
