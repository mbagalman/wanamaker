"""Movement classification (FR-4.3).

Each historical estimate change gets a movement class:

- WITHIN_PRIOR_CI    — the new mean is inside the previous 95% interval;
                       expected variation
- IMPROVED_HOLDOUT   — large movement but the new model fits historical
                       data better; trustworthy update
- UNEXPLAINED        — the new mean left the previous interval with no
                       diagnostic explanation; trust risk, flagged
- USER_INDUCED       — driven by configuration/prior change by the user;
                       not a model failure
- WEAKLY_IDENTIFIED  — read from refresh diffs saved before issue #155 and
                       no longer assigned (see below)

Weak identification is reported as a flag beside the class
(``ParameterMovement.weakly_identified``), not as a class of its own. Until
issue #155 it was a class, tested before "within the previous interval",
and it counted as explained. A poorly identified model therefore reported
fewer unexplained movements than a well identified one. A wide interval
says how much to read into a movement; it does not say the estimate
stayed put.

The fraction classified as UNEXPLAINED is the headline trust metric on
the refresh stability dimension of the Trust Card (FR-4.5).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any


class MovementClass(StrEnum):
    """Business-facing explanation class for one historical estimate movement."""

    WITHIN_PRIOR_CI = "within_prior_ci"
    IMPROVED_HOLDOUT = "improved_holdout"
    UNEXPLAINED = "unexplained"
    USER_INDUCED = "user_induced"
    WEAKLY_IDENTIFIED = "weakly_identified"
    """Kept so refresh diffs saved before issue #155 still load. New diffs
    never use it; they set ``ParameterMovement.weakly_identified``."""


# A parameter is considered weakly identified when its 95% CI width
# exceeds this multiple of the absolute posterior mean. At 1.0 the CI
# spans more than the full magnitude of the estimate — a sign that the
# data provide little information about that parameter.
WEAKLY_IDENTIFIED_THRESHOLD: float = 1.0

# Parameters that can take either sign. The width-to-mean ratio has no
# meaning for them: a small true effect puts the mean near zero, so the
# ratio is large however tightly the data pin the value down.
_SIGNED_PARAMETER_PREFIXES: tuple[str, ...] = ("control.", "baseline.")
_SIGNED_PARAMETER_NAMES: frozenset[str] = frozenset({"intercept"})


def is_signed_parameter(name: str) -> bool:
    """Return whether a summary parameter can take either sign.

    Control coefficients, the trend, the Fourier coefficients and the
    intercept are sampled on the real line. Channel parameters (half-life,
    EC50, slope, coefficient), ``sigma`` and channel contributions are
    positive by construction.

    Args:
        name: Dot-separated parameter name, as in ``ParameterSummary.name``.

    Returns:
        ``True`` for parameters that are not positive by construction.
    """
    return name in _SIGNED_PARAMETER_NAMES or name.startswith(_SIGNED_PARAMETER_PREFIXES)


def is_weakly_identified(name: str, mean: float, hdi: tuple[float, float]) -> bool | None:
    """Flag an estimate whose 95% interval is wider than its own magnitude.

    The test is ``(hdi_high - hdi_low) / |mean| > WEAKLY_IDENTIFIED_THRESHOLD``
    (project convention, shared with the report's channel-confidence rule;
    FR-4.3). It is applied only to parameters that are positive by
    construction. For signed parameters the ratio depends on how close the
    true value is to zero, not on how much the data say, so no flag is given.

    Args:
        name: Dot-separated parameter name.
        mean: Posterior mean from the current run.
        hdi: ``(hdi_low, hdi_high)`` from the current run.

    Returns:
        ``True`` or ``False`` for positive parameters. ``None`` when the test
        does not apply: a signed parameter, or a mean of exactly zero.

    Examples:
        >>> is_weakly_identified("channel.tv.ec50", 2.0, (0.9, 3.1))
        True
        >>> is_weakly_identified("channel.tv.ec50", 2.0, (1.0, 3.0))
        False
        >>> is_weakly_identified("control.price", 0.01, (-0.5, 0.5)) is None
        True
    """
    if is_signed_parameter(name):
        return None
    abs_mean = abs(mean)
    if abs_mean == 0.0:
        return None
    return (hdi[1] - hdi[0]) / abs_mean > WEAKLY_IDENTIFIED_THRESHOLD


def classify_movement(prev_hdi: tuple[float, float], curr_mean: float) -> MovementClass:
    """Classify a single parameter movement between two model fits.

    1. WITHIN_PRIOR_CI — the new mean falls within the previous 95% HDI
       (bounds included); the change is consistent with normal posterior
       variation.
    2. UNEXPLAINED — the new mean falls outside the previous HDI with no
       other explanation available at this level of the call stack.
       USER_INDUCED and IMPROVED_HOLDOUT require external context (config
       diff, holdout metric comparison) and are resolved by callers that
       have that context; ``compute_diff`` uses this as the fallback.

    How wide the current interval is plays no part: weak identification is
    reported separately by ``is_weakly_identified`` (FR-4.3, issue #155).

    Args:
        prev_hdi: ``(hdi_low, hdi_high)`` from the previous run's summary.
        curr_mean: Posterior mean from the current run.

    Returns:
        ``WITHIN_PRIOR_CI`` or ``UNEXPLAINED``.

    Examples:
        >>> classify_movement((1.5, 2.5), 2.0).value
        'within_prior_ci'
        >>> classify_movement((1.5, 2.5), 5.0).value
        'unexplained'
    """
    if prev_hdi[0] <= curr_mean <= prev_hdi[1]:
        return MovementClass.WITHIN_PRIOR_CI
    return MovementClass.UNEXPLAINED


def unexplained_fraction(movements: Sequence[Any]) -> float:
    """Return the fraction of movements classified as UNEXPLAINED.

    This is the headline refresh-stability metric fed to the Trust Card
    (FR-4.5). A value of 0.0 means every parameter change has a benign
    explanation; a value approaching 1.0 is a strong trust warning.

    Args:
        movements: A list of ``ParameterMovement`` instances.

    Returns:
        Float in ``[0.0, 1.0]``. Returns 0.0 for an empty list.
    """
    if not movements:
        return 0.0
    n_unexplained = sum(
        1 for m in movements if getattr(m, "movement_class", None) == MovementClass.UNEXPLAINED
    )
    return n_unexplained / len(movements)


def weakly_identified_count(movements: Sequence[Any]) -> int:
    """Count the movements flagged as weakly identified.

    Args:
        movements: A list of ``ParameterMovement`` instances.

    Returns:
        Number of movements whose ``weakly_identified`` flag is ``True``.
        Movements from diffs saved before issue #155 carry the old
        ``WEAKLY_IDENTIFIED`` class instead of the flag, and are counted too.
    """
    return sum(
        1
        for m in movements
        if getattr(m, "weakly_identified", None) is True
        or getattr(m, "movement_class", None) == MovementClass.WEAKLY_IDENTIFIED
    )
