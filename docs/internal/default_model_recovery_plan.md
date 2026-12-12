# Plan: why default fits miss the true ROI, and how to fix it

Status: proposed 2026-12-12. No model code has changed. Decisions needed are at the end.

## Summary

The default model misses true channel ROIs on our own benchmarks, for two separate reasons:

1. **Missing seasonality and trend.** The engine supports both, but the YAML config has no way to
   turn them on, and nothing warns the user. Media then absorbs the sales cycle.
2. **A coefficient prior that sets ROI by accident.** It is scaled to how much revenue varies. That
   gives small channels a high expected ROI and large channels a low one, before the model sees how
   sales respond to spend.

Fix them in that order. A prior study run on a model that is missing seasonality would mostly
measure the missing seasonality.

## What we know

### The 12-channel synthetic benchmark (true ROIs 0.43 to 0.92)

| Estimate | Mean absolute ROI error | 95% intervals covering the truth | Total media vs. truth |
|---|---|---|---|
| Prior mean, before fitting | 0.25 | – | 0.89 |
| Default fit, no seasonality or trend (quick and standard, 2 seeds each) | 0.43–0.45 | 9–10 of 12 | 0.65–0.66 |
| Same fit with one Fourier pair and a trend (quick, 1 seed) | **0.23** | **12 of 12** | 0.74 |
| Regression given the true curves, no seasonality or trend | 3.40 | – | – |
| Regression given the true curves, with both | 0.40 | – | – |

- **Seasonality explains most of the ROI error.** Revenue here has a yearly cycle of ±8,500 a week,
  and spend follows a yearly cycle too. Without seasonality, fitting moves the ROIs *further* from
  the truth than the priors were.
- **It doesn't explain everything.** With it, total media is still 26% low. FR-3.1 requires 15%.
- **The default fit fails FR-3.1 (a) and (b) here.** It finds at most one of the true top three
  channels. `tests/benchmarks/test_synthetic_recovery.py` covers both, but CI doesn't run it.
- **There is a limit to what this data can show.** Even a regression given the true curves is off by
  0.40 on average, so no prior will recover every channel.

The seasonality result is one fit on one dataset, and that fit was given the right kind of
seasonality. Part A tests whether it holds more widely.

### The coefficient prior

Each channel's coefficient has the prior `HalfNormal(sd(revenue))`. ROI is the coefficient times the
average saturation response, divided by average spend. So the ROI this prior implies:

- **falls as spend rises.** Across channels, its rank correlation with 1/spend is 0.97 to 1.00 on
  the three benchmarks we checked.
- **falls when revenue is stable**, however much of that revenue media drives.
- **rises with noise**, because noise raises `sd(revenue)`.

None of these is a belief about advertising. On the lift-test benchmark:

| Paid search ROI | Mean | Upper end |
|---|---|---|
| Implied by the priors | 0.73 | 2.4 |
| After fitting, without the lift test | 0.85 | 2.0 |
| True value | 1.8 | – |

The fit barely moves off the prior. Because the prior's scale comes from the revenue data, this is
an empirical-Bayes prior: the simulation leaves out the revenue likelihood, not the revenue data.

Neither the PRD nor `docs/references/adstock_and_saturation.md` documents this prior.

## Part A: seasonality and trend

**Question.** Which treatment should YAML users get, and should it be on by default?

**Options compared:** none (today); trend plus 1, 2 or 4 Fourier pairs.

**Simulated datasets,** 10 of each, 5 channels, 104 weeks unless stated:

| Scenario | What it tests |
|---|---|
| Yearly cycle and trend, spend follows the cycle | The problem above |
| No cycle or trend | What an unneeded seasonal term costs |
| Sharp November–December peak, spend follows it | A shape that few Fourier pairs fit badly |
| Yearly cycle, only 60 weeks | Too little history to separate season from media |

**Adopt on by default** the simplest option that, compared with today:

- cuts mean absolute ROI error by at least 20% in the two 104-week seasonal scenarios,
- raises it by no more than 10% in the other two, and
- covers the truth with at least 90% of its 95% intervals in every scenario.

If nothing passes, ship it as an opt-in setting. The history rule may need a minimum length, such as
two full years, below which the default stays off.

**Ship whatever the result:**

- a YAML setting for seasonality and trend;
- a `diagnose` warning when revenue has a yearly pattern or trend and the model has no term for it.

## Part B: the coefficient prior

**Question.** Is there a default that recovers ROI better without favoring channels by size?

### Candidates

`h` is the channel's average saturation response over its own spend history, at the prior medians.

| | Coefficient prior scale | Implied mean ROI | Main weakness |
|---|---|---|---|
| P0 (today) | `sd(revenue)` | Falls with spend | Described above |
| P1 | `2.5 × sd(revenue)` | 2.5 times P0's | Still falls with spend |
| P2 | Set so expected media share of revenue is a fixed `m`, split by spend | Same for every channel: `m × revenue / spend` | High when a company spends little: with `m` = 0.3, 2.9 on the lift benchmark against a true average of about 0.7 |
| P3 | Set so expected ROI is a fixed `r` | `r` for every channel | Only makes sense when the target is money |

For P2 and P3 the scale works out to `target mean ROI × average spend / (0.80 × h)`, where 0.80 is the
mean of a standard half-normal. The prior stays a `HalfNormal`, so anchoring and lift-test code keep
working.

**My expectation is that P3 will do best for revenue targets, with P2 as the fallback for targets such
as conversions.** Screening uses `r` = 1 and `m` = 0.3, fixed in advance. The finalist is then
rerun at half and double those values. If the results depend heavily on the value, that is a reason
not to adopt it.

### Simulated datasets

All have the Part A winner switched on, and 5 channels over 104 weeks unless stated.

| Scenario | What it tests |
|---|---|
| Right model form, equal ROIs | Baseline recovery |
| Large channels have the highest ROI | Whether P0 gets the ranking backwards |
| Small channels have the highest ROI | A case that should favor P0 |
| Immediate, linear effects | The wrong model form, as in the lift-test benchmark |
| One channel does nothing | False credit; likely to punish wider priors |
| Stable revenue, large media share | Whether the link to `sd(revenue)` causes harm |
| Weak signal | Behavior when the prior must decide |

True ROIs are fixed in advance, from 0 to 4, and never drawn from a candidate prior. Drawing them from
a prior would make that prior look well calibrated by construction.

### Stages

1. **Screen:** 10 datasets per scenario, 4 priors, 280 fits.
2. **Confirm:** the best candidate against P0 on 30 new datasets per scenario, 420 fits. Only these
   results decide adoption, so the choice isn't judged on the data that picked it.
3. **Check on existing benchmarks,** then on the public datasets in `benchmark_data/public_mmm`. The
   public data plays no part in choosing. Of the three, only the PyMC-Marketing set has published ROAS
   values to compare with.

Every candidate is fitted to the same datasets with the same seeds, so comparisons are paired.

### Measures

- **ROI:** signed error, absolute error, and how often 95% intervals cover the truth.
- **FR-3.1:** total media within 15%, and the top channels ranked correctly.
- **False credit:** ROI assigned to the channel that does nothing.
- **How much the data decided:** how far the posterior narrowed from the prior.
- **Lift-test check:** how often a *correct* lift test is called a conflict. Intervals come from the same
  fits, so this needs no extra fitting.
- **Cost:** gradient steps, divergences, R-hat and ESS.

An ordinary regression on each dataset shows how much the data could reveal.

### Adoption rule

Replace P0 only if, in the confirm stage, the candidate:

- cuts mean absolute ROI error by at least 20% averaged over scenarios, and makes no scenario more
  than 10% worse;
- covers the truth with at least 90% of 95% intervals in every scenario;
- calls a correct lift test a conflict no more than 5% of the time;
- needs no more than 25% more gradient steps, with no worse convergence.

With 30 datasets and 5 channels, coverage in one scenario is known to within about 4 points (two
standard errors), or somewhat worse because channels in a dataset are related. That separates 95% from
85%, but not from 92%.

**If nothing passes,** keep P0, document it, and tell users when an estimate is mostly prior.

### Also answered by these fits

The lift-test check accepts a comparison fit with up to 2% divergent draws, but the evidence for that
limit stops at about 0.35%. These fits will show whether ROI intervals degrade between the two.

## What adoption would involve

- **Every user's ROIs would move.** Release notes must say so, with before-and-after examples.
- **Refresh.** The first refresh after the change would mix two priors. Skip coefficient anchoring when
  the previous run used the old prior, and record why in the diff.
- **Docs.** PRD FR-3.1, `docs/references/adstock_and_saturation.md`, `model/priors.py` and
  `docs/verification.md`.
- **Human statistical review before merge**, as AGENTS.md requires.

Two statements in the adstock reference are wrong today and should be fixed either way: §4.3 says users
can override priors in the YAML config (they can't), and §7.3 says a lift test changes the coefficient
prior (it adds an observation of ROI).

## Not in scope

- Changing the adstock or saturation priors. If P2 and P3 both fail on the linear scenario, they are
  the next suspects.
- A setting for users to choose their own coefficient prior.
- Priors for specific industries (PRD R-3, v2).

## Time

| Step | Work | Computing |
|---|---|---|
| Simulator, runner and pilot | 1 day | 1 hour |
| Part A, 160 fits | Half a day | Overnight |
| Part A, shipping it | 1 day | – |
| Part B, 700 fits | 1 day | 2 to 4 nights |
| Part B, shipping it if adopted | 2 to 3 days | – |

Computing times are guesses until the pilot: a 5-channel fit is assumed to take 3 to 5 minutes, two at a
time on the laptop. Every fit is saved as it finishes and the runner resumes where it stopped, because
this laptop has restarted mid-run before.

## Decisions needed

1. **Seasonality on by default.** If Part A passes its rule, may existing YAML configs start producing
   different numbers? Recommended: yes, before v1.0, with a release note.
2. **The PRD's 15% target.** Should CI run the FR-3.1 recovery test now and show it failing as a known
   gap? Recommended: yes, as a strict expected failure, as #134 did for the lift-test gap.
3. **Money or not.** P3 needs to know whether the target is revenue. Recommended: decide only if P3 wins.
4. **The adoption rules above.** Please change them now if you disagree. Changing them after seeing
   results would defeat the purpose.
