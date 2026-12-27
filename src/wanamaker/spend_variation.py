"""The two spend-variation levels, defined once (FR-2.2, FR-3.2; issue #157).

A channel's spend variation is measured by its coefficient of variation
(CV): standard deviation over absolute mean, across the fitted rows. Two
levels matter, and they mean different things:

- Below ``SPEND_FIXED_CV`` the channel is **spend-invariant**. The engine
  does not estimate its carryover or saturation curve; both are fixed at the
  prior median and only the coefficient is estimated (FR-3.2). No curve or
  marginal ROI is shown for it.
- From ``SPEND_FIXED_CV`` up to ``SPEND_LOW_VARIATION_CV`` the channel has
  **low variation**. Its curve is estimated and shown, but the data say
  little about its shape, so the readiness diagnostic warns and the Trust
  Card rates its saturation as weak.

The engine uses the lower level so that a channel whose spend varies a
little, but really does vary, keeps an estimated curve (the refresh
stability benchmark has one at a CV of about 0.09). The diagnostic and the
Trust Card use the higher level because that curve still deserves a warning.

Reference: ``docs/references/adstock_and_saturation.md`` §6.5 and §7.5.
"""

from __future__ import annotations

SPEND_FIXED_CV: float = 0.05
"""Below this CV the engine fixes the channel's curve at the prior median."""

SPEND_LOW_VARIATION_CV: float = 0.10
"""Below this CV the diagnostic warns and the Trust Card rates saturation weak."""
