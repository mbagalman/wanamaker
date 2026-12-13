"""Marginal ROI and the scaled-spend response curve.

Average ROI is a channel's total contribution divided by its total spend. It
says what the spend so far returned. It doesn't say what more spend would
return: with diminishing returns (Hill saturation) the next dollar returns
less than the average dollar.

Marginal ROI here is a finite difference. Every period's spend on the channel
is raised by ``SPEND_STEP`` (1 %), the model's contribution is recomputed
through the same adstock and saturation, and the added contribution is divided
by the added spend::

    mROI = (C(1.01 * spend) - C(spend)) / (0.01 * sum(spend))

It is the return on a small increase spread over the periods in proportion to
the spend already there. This is the definition Google's Meridian uses for its
marginal ROI (Meridian documentation, "ROI, mROI, and response curves"), and it
is the derivative of the response curve of Jin et al. (2017), "Bayesian Methods
for Media Mix Modeling with Carryover and Shape Effects", sec. 4, taken along
the observed spend pattern. With no carryover and the same spend ``x`` in every
period it tends to the textbook derivative of the Hill curve as the step
shrinks::

    d/dx [b * x^s / (x^s + k^s)] = b * s * k^s * x^(s-1) / (x^s + k^s)^2

The response curve applies the same idea at larger steps: the contribution
with every period's spend multiplied by each of ``RESPONSE_CURVE_MULTIPLIERS``.

The engine computes the contributions (one value per posterior draw); these
functions turn them into returns, so each carries a credible interval.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SPEND_STEP: float = 0.01
"""Proportional increase in spend used for marginal ROI."""

RESPONSE_CURVE_MULTIPLIERS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)
"""Multiples of observed spend at which the response curve is reported."""


def marginal_roi(
    base_total: NDArray[np.float64],
    stepped_total: NDArray[np.float64],
    total_spend: float,
    step: float = SPEND_STEP,
) -> NDArray[np.float64]:
    """Return on a small proportional increase in spend, per posterior draw.

    Args:
        base_total: Total contribution at observed spend, one value per draw.
        stepped_total: Total contribution with every period's spend multiplied
            by ``1 + step``, one value per draw.
        total_spend: Observed spend summed over the same periods.
        step: The proportional increase behind ``stepped_total``.

    Returns:
        ``(stepped_total - base_total) / (step * total_spend)`` per draw.

    Raises:
        ValueError: If ``total_spend`` or ``step`` is not positive, or the two
            arrays differ in shape.

    Examples:
        Two draws; 1 % more of a 1,000 spend adds 15 and 5:

        >>> import numpy as np
        >>> marginal_roi(np.array([2000.0, 1000.0]), np.array([2015.0, 1005.0]), 1000.0)
        array([1.5, 0.5])
    """
    base = np.asarray(base_total, dtype=np.float64)
    stepped = np.asarray(stepped_total, dtype=np.float64)
    if base.shape != stepped.shape:
        raise ValueError(
            f"base_total and stepped_total must have the same shape; "
            f"got {base.shape} and {stepped.shape}"
        )
    if total_spend <= 0:
        raise ValueError(f"total_spend must be positive to compute a return; got {total_spend}")
    if step <= 0:
        raise ValueError(f"step must be positive; got {step}")
    return (stepped - base) / (step * total_spend)


def step_returns(
    totals: NDArray[np.float64],
    multipliers: tuple[float, ...],
    total_spend: float,
) -> NDArray[np.float64]:
    """Return on the spend added between consecutive points of a response curve.

    The first point is compared with zero spend, where contribution is zero.

    Args:
        totals: Total contribution at each spend multiplier, shape
            ``(n_multipliers, n_draws)``.
        multipliers: Strictly increasing positive multiples of observed spend,
            one per row of ``totals``.
        total_spend: Observed spend (the spend at multiplier 1).

    Returns:
        Array of the same shape as ``totals``. Row ``k`` is the contribution
        added between multiplier ``k - 1`` and ``k``, divided by the spend
        added between them.

    Raises:
        ValueError: If ``total_spend`` is not positive, the multipliers are not
            strictly increasing and positive, or the shapes don't match.

    Examples:
        One draw. Spend of 100 at multiples 0.5 and 1 returns 80 then 120:
        the first 50 returned 1.6 per unit, the next 50 returned 0.8.

        >>> import numpy as np
        >>> step_returns(np.array([[80.0], [120.0]]), (0.5, 1.0), 100.0)
        array([[1.6],
               [0.8]])
    """
    values = np.asarray(totals, dtype=np.float64)
    levels = np.asarray(multipliers, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != levels.size:
        raise ValueError(
            f"totals must have one row per multiplier; got shape {values.shape} "
            f"for {levels.size} multipliers"
        )
    if total_spend <= 0:
        raise ValueError(f"total_spend must be positive to compute a return; got {total_spend}")
    if levels.size == 0 or levels[0] <= 0 or np.any(np.diff(levels) <= 0):
        raise ValueError(f"multipliers must be positive and strictly increasing; got {multipliers}")
    added_contribution = np.diff(values, axis=0, prepend=0.0)
    added_spend = np.diff(levels, prepend=0.0) * total_spend
    return added_contribution / added_spend[:, None]
