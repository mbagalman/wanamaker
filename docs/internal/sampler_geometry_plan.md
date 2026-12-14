# Plan: reparameterizing the model so NUTS takes fewer steps

Status: Stages 1 and 2 were tested and neither was adopted (2026-12-12); see Results. A later,
exact change was adopted with the ROI-scaled coefficient prior (PR #139): see "Stage 3" at the end. Written
after the adstock speedup (PR #131); the work was based on that branch.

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

## Results (2026-12-12)

**Decision: neither stage is adopted.** Stage 1 is exact but misses the 30% bar. Stage 2 is
faster, but its ROI recovery is worse on every benchmark. The code stays unmerged.

Code: Stage 1 is commit `db7cf78` on `perf/sampler-geometry`. Stage 2 is commit `47b1881` on
`perf/normalized-ec50` (a local branch, not pushed), stacked on Stage 1. The baseline is the #131
head, `d0ef29e`. Each pair of figures below is seed 1 / seed 2.

### Total gradient steps

| Benchmark | Baseline | Stage 1 | Stage 2 |
|---|---|---|---|
| synthetic, quick | 440,683 / 451,756 | 348,681 / 366,940 (-21% / -19%) | 250,141 / 265,135 (-43% / -41%) |
| synthetic, standard | 2,981,604 / 3,126,339 | 3,040,799 / 2,896,853 (+2% / -7%) | 2,039,975 / 1,965,012 (-32% / -37%) |
| public example, quick | 388,765 / 402,919 | 274,143 / 244,322 (-29% / -39%) | 226,331 / 241,762 (-42% / -40%) |
| lift test, quick | 89,435 / 92,224 | 73,655 / 80,196 (-18% / -13%) | 61,210 / 67,970 (-32% / -26%) |
| mirror, quick | 657,233 / 594,691 | not run | 257,585 / 261,446 (-61% / -56%) |

Wall time for Stage 1 barely moved: 847 to 793 s and 844 to 831 s on synthetic quick, and 2,522 to
2,528 s on synthetic standard seed 1. Standard seed 2 has no usable baseline or Stage 1 wall time,
because the laptop stalled for hours mid-run. Stage 2 runs shared the machine with a different
mix of jobs, so their wall times are not compared here.

### ROI recovery

Channels whose true ROI falls inside the 95% HDI, then mean absolute error of the posterior mean.
The plan named the 90% HDI; the saved summaries hold the 95% interval, so that is what was scored.

| Benchmark | Baseline | Stage 1 | Stage 2 |
|---|---|---|---|
| synthetic, quick (12) | 10 / 10; 0.45 / 0.43 | 9 / 9; 0.43 / 0.44 | 7 / 7; 0.51 / 0.52 |
| synthetic, standard (12) | 9 / 9; 0.44 / 0.44 | 10 / 10; 0.43 / 0.44 | 6 / 7; 0.52 / 0.50 |
| public example, quick (8) | 6 / 6; 0.28 / 0.29 | 7 / 5; 0.27 / 0.27 | 4 / 4; 0.33 / 0.34 |
| lift test, quick (3) | 3 / 3; 0.08 / 0.10 | 3 / 3; 0.07 / 0.08 | 2 / 2; 0.20 / 0.19 |
| mirror, quick (12) | 12 / 11; 0.31 / 0.28 | not run | 9 / 8; 0.31 / 0.32 |

Stage 2's intervals are 14-30% narrower on average, and they cover the truth less often.

The mirror benchmark checks whether the other benchmarks are unfair to Stage 2. It keeps the
synthetic spend, controls and noise, but scales the true EC50s by the kernel weight so that they
suit Stage 2's prior. Stage 2 still covers fewer channels there.

**Lift calibration.** The calibrated channel, paid search, is recovered by all three versions
(1.78-1.79 against a true 1.8). Under Stage 2 the uncalibrated channels move away from the truth:
linear TV from 0.20 to 0.10-0.11 (true 0.4), and paid social from 0.68-0.79 to 0.41-0.45 (true 0.7).

### Convergence

- **Stuck chains.** Three runs had one chain in a separate mode (max r-hat 1.83-1.85): baseline
  public seed 2, Stage 1 public seed 1, and baseline mirror seed 1. Wider intervals in those runs
  make their coverage less reliable, and neither public pair can be used to check Stage 1 agreement.
- **Stage 2, synthetic standard seed 2** converged poorly: 284 divergences, max r-hat 1.10, min bulk
  ESS 27. The baseline had 21 and 37 divergences with max r-hat at or below 1.01. Its recovery
  figures should be read with that in mind; seed 1 converged and shows the same recovery loss.

### Other checks

- **Stage 1 agreement.** On synthetic, posterior means differ from the baseline by about what Monte
  Carlo error predicts (mean |z| 0.74-0.89; about 0.80 expected), and median sd ratios are about 1.00.
- **Stage 1, old runs.** Standardized draws rebuild from a saved run. Forecasts from a baseline run
  were bit-identical under old and new code, so old runs would not need a re-fit.
- **Stage 2 horizon.** A 3-week and an 8-week plan give the same predictions for the overlapping
  weeks, for geometric and Weibull adstock.
- **Stage 2 refresh.** The upgrade refresh skipped EC50 anchoring for all six channels and recorded
  the reason in the refresh diff and report. The next refresh had no note and anchored EC50 again
  (18 anchored parameters, then 24).

### Not done

- Standard-mode runs on the public, lift-test and mirror benchmarks.
- The NFR-2 reproducibility test on either stage. It passed on the baseline.
- A full rerun of `tests/test_pymc_modeling_features.py` on Stage 2 after its last fixes. It had
  4 failures; a targeted rerun after the fixes passed (13 tests).
- Two seeds per benchmark can show a consistent direction, but not a precise coverage rate.

### If this is picked up again

A wider `ec50_norm` prior might keep Stage 2's speed without the overconfidence. That is untested,
and it is a new prior decision with its own recovery check.

## Stage 3: sample the average level, not the intercept (2026-12-13, adopted in PR #139)

### What was wrong

Controls and trend are centered; media contributions are not. Each channel's contribution is
positive and nearly constant from week to week (a constant explains 99.6 % of a typical column on
the public and synthetic benchmarks), so the data pin down `intercept + M`, where `M` is the mean
weekly media contribution, far better than either term. In saved posteriors the intercept's sd was
7,800-10,400 and the sd of `intercept + M` was 150-180, with a correlation of -1.00 between
intercept and total media: a ridge 50-65 times longer than wide, curved because `M` is a nonlinear
function of every channel parameter. NUTS followed it with step sizes near 0.006 and 500-1,000
steps per draw. The ROI-scaled coefficient prior lengthened the ridge and raised divergences.

### The change

The sampler's coordinate is now `baseline__level = intercept + M`, with `M` taken over the training
rows and

    baseline__level | M ~ Normal(mean(y) + M, 2 sd(y))

`intercept = baseline__level - M` is saved per draw. This is a shift of one coordinate by a
function of the others, so the Jacobian is 1 and the intercept's prior, the likelihood and the
posterior are the same as before. No prior or assumption changed. Forecasts and loaded runs use
the graph in which `intercept` is the free parameter and read each draw's saved value, so a plan's
spend never changes the training reference. Runs saved before the change load as before.

### Checks

- `test_level_parameterization_leaves_the_joint_density_unchanged`: the log density of the two
  graphs agrees to 1e-10 at matched points (worked example with a holdout and a lift test).
- `test_forecast_uses_the_saved_intercept_not_the_level`.
- Two standard-mode fits against the same fits before the change (same data, seed, priors):

| | Public, before | Public, after | Synthetic, before | Synthetic, after |
|---|---:|---:|---:|---:|
| Divergences | 31 | 0 | 25 | 2 |
| Max r-hat | 1.00 | 1.00 | 1.00 | 1.00 |
| Min bulk ESS | 1,767 | 1,442 | 1,811 | 1,796 |
| Mean tree depth | 9.0 | 5.3 | 9.9 | 6.0 |
| Steps per draw | 515 | 42 | 966 | 63 |
| Fit time | 38 min | 16 min | 86 min | 19 min |
| Total media / truth | 0.702 | 0.705 | 0.845 | 0.844 |
| Mean absolute ROI error | 0.12 | 0.12 | 0.13 | 0.13 |
| Mean ROI interval width | 1.20 | 1.20 | 1.42 | 1.42 |

  Posterior means of all scalar parameters and total media differ by about what Monte Carlo error
  predicts (mean |z| 0.86 and 0.67; 0.80 expected; largest 2.8 of 48 and 2.4 of 68), and sd ratios
  on the log scale are 0.93-1.13. Fit times are not like for like: the "after" fits shared the
  machine with a test run.

### What it does not fix

Recovery is unchanged, as it must be: total media is still 15-30 % low on these two datasets, and
the 15 % target in FR-3.1 is still not met. The split between baseline and media is weakly
identified by the data and is set largely by the priors. A variant that also changed the prior
(level independent of media) sampled just as well but put total media 35-42 % too high with a
5-11 % posterior probability of a negative baseline; it was not adopted.
