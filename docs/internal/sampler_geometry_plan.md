# Plan: reparameterizing the model so NUTS takes fewer steps

Status: Stage 1 and Stage 2 approved for scratch testing (2026-12-11). Written after the adstock
speedup (PR #131); this work is based on that branch.

## Problem

After PR #131 a gradient costs about 1.3 ms, but NUTS needs too many of them.
On the synthetic benchmark (12 channels, 150 weeks, 4 controls), quick mode:

- About 380 gradient steps per warmup iteration and 600–730 per draw.
- Step size settles around 0.005–0.007, and one chain hit the maximum tree depth on 184 of 250 draws.
- A longer warmup cuts the cost per draw (341 steps at tune=1000) but raises the total.
  Tuning length is not the lever.
- nutpie's adaptation needed 320 steps per draw with no depth hits. That says the
  geometry is adaptable, but nutpie's numba gradients are about 8× slower here, so it lost overall.

## What the posterior looks like

Measured on the nutpie posterior, in the space the sampler works in (log for positive parameters):

1. **Scale spread of 100,000×.** The intercept's posterior sd is about 7,800, and the four
   control coefficients' are 230–350. The log-scale channel parameters' are 0.07–1.5.
   The intercept, trend, Fourier and control coefficients are sampled in raw target units.
   Channel coefficients and sigma are log-transformed, so their scale only shifts them and doesn't matter.
2. **Within-channel correlations.** The strongest are:
   - `half_life ~ ec50`: +0.94 for affiliate, +0.74 for paid search brand, +0.64 for linear TV
   - `slope ~ coefficient`: −0.84, −0.74 and −0.51 for the same channels

   With scale removed, the correlation matrix still has condition number 160.

The half-life/EC50 link has a mechanical cause. Geometric adstock is unnormalized:
`A_t = Σ d^k X_{t-k}` lifts the adstocked level by `1/(1-d)`, so a longer half-life
requires a proportionally larger EC50 to give the same curve. The EC50 prior is
centered on the median *raw* spend, but saturation is applied to *adstocked* spend.
For a 6-week half-life (d ≈ 0.89) that level is about 9× higher than the prior's center.

## Proposal, in stages

Each stage is measured in a scratch spike before any product code changes, and is
kept only if it pays off.

### Stage 1: unit-scale baseline and control terms (exact; the model is unchanged)

Sample standardized variables and rebuild the current ones as deterministics:

- `intercept = mean(y) + 2·sd(y)·z₀`, `z₀ ~ Normal(0, 1)`
- `baseline__trend = sd(y)·z_t`, `baseline__fourier = sd(y)·z_f`, `control__*__coefficient = sd(y)·z_c`

An affine transform of a Normal is the same Normal, so the priors, likelihood and posterior
are mathematically unchanged; only the sampler's coordinates move.

- **Names.** `ParameterSummary` names stay the same, since the original names become deterministics.
  The new `_z` variables must be left out of `summarize_inference_data`, which today
  summarizes every posterior variable.
- **Anchoring.** Not affected: FR-4.4 anchors channel-level parameters only, read from `summary.json`.
- **Saved runs.** A `posterior.nc` from before the change no longer matches the rebuilt graph.
  `_check_posterior_matches_model` already refuses it with a message to re-fit, so forecasting
  from an old run would need a re-fit. Summaries and reports from old runs stay valid.
- **Expected gain.** Mainly a cheaper early warmup, when the mass matrix is still the identity
  and must stretch across 100,000× scales. How much the total falls is unknown, which is why we measure first.

### Stage 2: EC50 relative to the adstocked level (changes a prior; needs a decision)

Define `ec50 = ec50_rel · g(adstock)`, where `g` is the adstock kernel's total weight:
`1/(1-d)` for geometric, `Σ w_k` for Weibull. Keep the current prior on `ec50_rel`.
This is equivalent to normalizing the adstock kernel to sum to 1, and the saturation curve
reads the same way. PyMC-Marketing's adstock functions offer a `normalize` option for the same purpose.

- It should remove most of the `half_life ~ ec50` correlation.
- It recenters the EC50 prior on the level saturation actually sees. That is arguably a prior fix,
  not only a speed fix, but it changes the prior, so the PRD and
  `docs/references/adstock_and_saturation.md` §2.1 and §4.2 need updating, and statistical review applies.
- **Reporting.** `ec50` stays in adstocked-spend units (decision 3).
- **Anchoring across the upgrade.** A previous run's `ec50` was estimated under a different
  prior meaning, so EC50 anchoring is skipped when the reference run predates Stage 2
  (decision 4).
- Parameter recovery on the ground-truth benchmarks must not get worse.

### Not proposed now: the slope ~ coefficient tradeoff

Parameterizing the coefficient as the contribution at a reference spend would decouple it
from the slope. It changes the coefficient prior, the lift-test calibration and the ROI
anchoring math. Revisit only if stages 1 and 2 leave a large gap.

## How each stage is judged

Run on the synthetic, public-example and lift-test benchmarks, two seeds each, quick and
standard modes. Compare with PR #131 as the baseline:

- Total gradient steps and wall time.
- Max r̂, min and median bulk ESS, and divergences.
- Stage 1: posterior means and sds match the baseline within Monte Carlo error.
- Stage 2: ground-truth ROI recovery (coverage by the 90% HDI) is no worse.
- All engine tests, NFR-2 reproducibility and the fast suite pass.

Adopt a stage only if it cuts total gradient steps by at least about 30% across the
benchmarks without worse convergence or recovery.

## Decisions (2026-12-11)

1. **Stage 1: test now** against the #131 head, with matched seeds and sampler settings in quick
   and standard modes. Adoption bar: total gradient steps fall by about 30% or more, with wall time,
   convergence, and posterior summaries that agree within Monte Carlo error. The standardized
   sampling variables stay out of the public summary.
2. **Stage 1, saved runs:** before requiring a re-fit to forecast, try rebuilding the standardized
   draws from the saved current-unit draws, using the original fit's centering and scaling.
   If that works, verify that forecasts agree with those from the pre-change code.
3. **Stage 2: test the prior change.**
   - Keep reporting `ec50` in adstocked-spend units, so reports and saturation charts keep their meaning.
   - Estimate and anchor EC50 on the normalized-adstock scale internally.
   - Define the normalization for geometric and Weibull adstock.
   - Verify that changing the forecast horizon leaves predictions for overlapping weeks consistent.
     That requires a normalizer that does not depend on series length: the full kernel weight, not
     the weight of the lags a given series happens to cover.
   - Bring back the recovery and calibration results before deciding whether to adopt.
   - If adopted: update the PRD, the adstock reference and `docs/verification.md`, and get a
     human statistical review before merge.
4. **Refresh across Stage 2:**
   - Skip EC50 anchoring when the reference run predates Stage 2. Keep the other anchors and
     record the reason in the refresh diff.
   - Resume EC50 anchoring once the reference run uses the new parameterization.
   - Do not convert old EC50 summaries: they hold marginal statistics only, and dividing by a kernel
     weight at the mean half-life would lose the dependence between the two parameters.
   - Test the upgrade refresh and a subsequent refresh with EC50 anchoring restored.
5. **The slope ~ coefficient tradeoff** stays out of scope.

## Rough effort

- Stage 1 spike: half a day. Implementation with tests and docs: one day.
- Stage 2 spike: about a day. Implementation with docs, migration and review: two to three days.
