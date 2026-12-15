"""Light posterior anchoring as a mixture prior (FR-4.4).

For each channel-level parameter θ:

    Prior_new(θ) = (1 - w) · Prior_default(θ) + w · Posterior_previous(θ)

with ``w ∈ [0, 1]``. Anchoring is applied to *marginals only* — joint
posterior structure (parameter correlations) is regenerated from new data.

The PyMC engine implements this as an exact two-component ``pm.Mixture``
for every anchored parameter: ``_lognormal_prior`` for the positive
parameters (half-life, Weibull shape and scale, EC50, Hill slope) and
``_coefficient_prior`` for the channel coefficient. In both, the previous
posterior component is a LogNormal with exactly that posterior's mean and
standard deviation from ``ParameterSummary`` (``_lognormal_params_from_moments``).

Anchoring applies to channel-level parameters only:
- channel ROI / coefficient
- adstock half-life
- saturation slope
- saturation EC50

Control coefficients, baseline parameters, and global hyperparameters
re-estimate freely.

**Preset values and analytical basis (issue #18)**

The mixture keeps ``1 - w`` of the prior mass on the wide default, so it
does not narrow the prior the way averaging distribution parameters would.
What it does is add a concentrated bump at the previous estimate: when the
new data are consistent with the previous run, the posterior settles there;
when they clearly disagree, the default component lets the estimate move.
That is the behaviour FR-4.4 asks for.

``none`` (w = 0.0)
    No anchoring; full re-estimation.  Use when the media environment has
    changed substantially between runs, or when auditors require independent
    re-estimation.

``light`` (w = 0.2)
    20 % of prior mass on the previous posterior.  For long, stable series
    (80+ weeks) where data alone provide strong identification.

``medium`` (w = 0.3)  ← **default**
    30 % of prior mass on the previous posterior.  Balances stability and
    responsiveness.

``heavy`` (w = 0.5)
    Equal mass on default and previous posterior.  For short series
    (< 52 weeks), high-noise data, or when stakeholder continuity
    requirements dominate.

The NFR-5 check at ``medium`` and the weight sweep (w = 0.0 → 0.7) live in
``tests/benchmarks/test_refresh_stability.py``.
"""

from __future__ import annotations

from typing import Final

ANCHOR_PRESETS: Final[dict[str, float]] = {
    "none": 0.0,
    "light": 0.2,
    "medium": 0.3,
    "heavy": 0.5,
}
DEFAULT_ANCHOR_STRENGTH: Final[str] = "medium"


def resolve_anchor_weight(value: str | float) -> float:
    """Translate a CLI/YAML ``anchor_strength`` value to a numeric weight.

    Args:
        value: Either a preset name (``"none"``, ``"light"``, ``"medium"``,
            ``"heavy"``) or a float in ``[0, 1]``.

    Returns:
        The numeric anchoring weight ``w``.

    Raises:
        ValueError: If ``value`` is an unknown preset or a float outside
            ``[0, 1]``.
    """
    if isinstance(value, str):
        try:
            return ANCHOR_PRESETS[value]
        except KeyError as exc:
            valid = ", ".join(ANCHOR_PRESETS)
            raise ValueError(
                f"unknown anchor strength preset {value!r}; expected one of: {valid}"
            ) from exc
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"anchor weight must be in [0, 1]; got {value}")
    return float(value)
