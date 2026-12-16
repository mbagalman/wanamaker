"""Highest-density intervals over posterior draws.

One helper so every report computes credible intervals the same way
(#158). It follows ArviZ's ``hdi`` for 1-D samples, so intervals computed
here match the ones the engine reports through ArviZ.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def hdi_interval(samples: ArrayLike, mass: float = 0.95) -> tuple[float, float]:
    """Narrowest interval holding ``mass`` of ``samples`` (highest density interval).

    Same algorithm as ArviZ's ``hdi`` for 1-D samples: sort the draws, then
    take the shortest window spanning ``floor(mass * n)`` steps, that is
    ``floor(mass * n) + 1`` draws (Hyndman 1996, "Computing and graphing
    highest density regions", *The American Statistician* 50(2): 120-126).

    Args:
        samples: Posterior draws. Any shape; flattened.
        mass: Probability mass the interval must hold, in ``(0, 1]``.

    Returns:
        ``(low, high)``. When the window would hold every draw, the full
        range of the draws.

    Raises:
        ValueError: If ``samples`` is empty or ``mass`` is outside ``(0, 1]``.

    Examples:
        >>> hdi_interval([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0], 0.8)
        (0.0, 8.0)
    """
    if not 0.0 < mass <= 1.0:
        raise ValueError(f"mass must be in (0, 1]; got {mass!r}")
    ordered = np.sort(np.asarray(samples, dtype=np.float64).reshape(-1))
    n = ordered.size
    if n == 0:
        raise ValueError("hdi_interval needs at least one sample")
    width = int(np.floor(mass * n))
    n_windows = n - width
    if width == 0 or n_windows <= 0:
        return float(ordered[0]), float(ordered[-1])
    spans = ordered[width:] - ordered[:n_windows]
    start = int(np.argmin(spans))
    return float(ordered[start]), float(ordered[start + width])
