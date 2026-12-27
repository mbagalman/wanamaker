# Analyst's Guide

This guide is for marketing analysts who know the business, can work with CSVs
and Python tools, and want a useful MMM without becoming Bayesian specialists.

Wanamaker is built around one idea: the model should help you make better
marketing decisions while being honest about what the data can and cannot tell
you.

## What MMM Is

Marketing mix modeling estimates how aggregate marketing activity relates to
aggregate business outcomes over time.

A typical Wanamaker dataset has one row per week and columns like:

- revenue or another target metric
- spend by marketing channel
- controls such as promotions, holidays, price, or macro indicators

The model learns a relationship between those inputs and the target. The useful
outputs are not just fitted lines. The useful outputs are questions like:

- Which channels appear to contribute the most?
- Which channels have uncertain estimates?
- What happens if I compare one future spend plan to another?
- Did the model's historical estimates change after a refresh?
- Is the model trustworthy enough for the decision in front of me?

MMM works best when marketing activity changes over time. If a channel spends
the same amount every week, the model has little evidence about how response
changes with spend. Wanamaker will still fit where possible, but it should not
pretend that flat spend can reveal a full response curve.

## What MMM Is Not

MMM is not a receipt-level attribution system. It does not follow individual
people across channels. It uses aggregate data.

MMM is also not proof that one channel caused every sale assigned to it. It is
a statistical estimate based on historical variation, controls, and assumptions.
Good MMM narrows uncertainty. It does not eliminate it.

Wanamaker intentionally avoids language like "the model knows" or "the model
proved." The right question is usually:

> Is this estimate strong enough to support this decision?

## The Basic Workflow

The core workflow is:

1. Prepare a weekly CSV and YAML config.
2. Run `wanamaker diagnose`.
3. Fix blockers or understand warnings.
4. Run `wanamaker fit`.
5. Run `wanamaker report`.
6. Use `forecast` or `compare-scenarios` for future plans, and `suggest-plan` to
   ask the model for a plan for a budget or a target.
7. When new data arrives, run `refresh` and read the diff.

The readiness diagnostic is not paperwork. It is part of the modeling workflow.
Most bad MMM decisions start before sampling begins, with data that cannot
support the question being asked.

## Adstock

Advertising often has carryover. A TV campaign, video campaign, or podcast buy
can affect customers after the week when the money was spent. Adstock is the
model's way of representing that carryover.

For example, if a channel has short carryover, this week's spend mostly affects
this week's outcome. If it has longer carryover, some effect remains in later
weeks.

Wanamaker supports:

- **Geometric adstock**, the default. It is simple and stable.
- **Weibull adstock**, available as a per-channel override when the channel's
  carryover shape needs more flexibility.

Do not interpret adstock half-life too literally. It is useful as a summary of
carryover, but it is estimated from noisy aggregate data. Treat it as a model
parameter with uncertainty, not as a physical law.

## Saturation

Saturation means diminishing returns. The first dollars in a channel may be
more productive than later dollars. At some point, more spend may still help,
but each additional dollar adds less.

Wanamaker uses Hill saturation curves to model this behavior. The report should
distinguish the part of a response curve supported by observed spend from the
part that extrapolates beyond history.

This distinction matters. A model can draw a curve beyond the spend levels it
has seen, but that does not mean the business has tested that spend range.

When a channel has nearly constant spend, Wanamaker flags saturation
identifiability risk. In plain English:

> The model may estimate that the channel contributes to revenue, but it cannot
> learn much about what would happen at meaningfully different spend levels.

## Credible Intervals

Wanamaker reports credible intervals for estimates such as ROI, contribution,
and forecasts.

A 95% credible interval means that, given the model and data, most posterior
mass lies in that range. It is not a guarantee that next quarter's outcome will
fall there. It is also not a promise that the model includes every possible
source of business risk.

Use intervals to calibrate confidence:

- A narrow interval entirely above zero is stronger evidence.
- A wide interval means the estimate could change materially.
- A channel with high expected ROI and very wide uncertainty may be a good
  experiment candidate, not an automatic budget winner.

The mean is only one part of the decision. The interval tells you how much faith
to put in that mean.

## The Trust Card

The Trust Card is Wanamaker's summary of model credibility. It does not say
"good model" or "bad model" as a single score. It names the dimensions that
matter.

The v1 Trust Card dimensions are:

| Dimension | What It Checks | Why It Matters |
|---|---|---|
| Convergence | Whether sampling diagnostics look stable | Bad sampling can make estimates unreliable |
| Holdout accuracy | Whether predictions matched held-out data | A model that cannot predict withheld data deserves caution |
| Refresh stability | Whether historical estimates changed for explainable reasons | Refreshes should not silently rewrite history |
| Prior sensitivity | Whether results move too much when priors are perturbed | Prior-driven results need careful language |
| Saturation identifiability | Whether channel spend variation can support response curves | Flat spend cannot identify saturation |
| Lift-test consistency | Whether lift tests conflict with a second fit that never saw them, and whether the calibrated ROI follows them | A precise test pulls the model into line with itself, which would hide a conflict |

Runs with lift tests are fitted twice, with and without the tests, so they take
about twice as long. The second fit is used only for the lift-test consistency
check. It also ignores refresh anchoring, because the previous run may already
have used the same tests. Its ROI ranges are in `summary.json` under
`without_lift_tests`.

Status values are:

- `pass`: no major concern found
- `moderate`: use the result, but read the explanation
- `weak`: do not rely on the affected output without additional evidence

Weak status should change how you act. For example, a weak saturation
identifiability flag should make you cautious about reallocating budget into or
out of that channel based on curve shape.

A run's Trust Card is rebuilt from the run's input files each time you open a
report, so those files have to be the ones the run was fit on. If the input CSV
or the lift-test CSV has been edited since the fit, `report`, `trust-card`,
`export`, `showcase`, `recommend-ramp` and `compare-calibration` stop with an
error instead of showing an old run with new diagnostics. Restore the original
files, or fit (or refresh) a new run on the updated ones.

## Reading the Executive Summary

The executive summary is deterministic text generated from model statistics.
There are no LLM calls in product output.

Read the summary in this order:

1. What are the strongest findings?
2. Which findings are explicitly hedged?
3. Which Trust Card dimensions explain the hedges?
4. What decision is supported now?
5. What decision needs more evidence?

If the summary says a channel is "likely" contributing, that is different from
saying the channel's exact ROI is known. If the summary says Wanamaker cannot
estimate saturation for a channel, do not use that channel's curve as a budget
allocation tool.

## Forecasts and Scenario Comparison

Forecasting asks:

> What does the model expect if I use this future spend plan?

Scenario comparison asks:

> Among the plans I supplied, which looks better, and how uncertain is that
> ranking?

Wanamaker's v1 scenario comparison is user-driven. You provide plans. The tool
ranks them with uncertainty and flags extrapolation beyond historical spend
ranges.

This is deliberately more conservative than automatic budget optimization.
The user remains in control of the strategic options being evaluated.

A few rules about plans:

- **Carryover from past spend counts.** A forecast starts from the spend in
  the fitted data, so a big campaign in the last fitted weeks still lifts the
  first forecast weeks. If a dated plan starts some periods after the
  fitted data ends, Wanamaker assumes no spend in the periods in between (weeks
  for weekly data, months for monthly data).
- **Plan rows must be spaced like the fitted data.** Carryover is computed row by
  row, so a weekly model needs a weekly plan. A daily plan, or one that skips
  weeks, is refused.
- **Plans in one comparison must cover the same periods.** A 13-week plan
  can't be ranked against a 12-week baseline; the totals would differ by a
  week of outcome. Give every plan the baseline's periods.
- **Rankings compare outcome, not profit.** If one plan spends more than the
  baseline and is expected to bring in more revenue, the comparison has not
  shown that the extra revenue covers the extra spend. Wanamaker has no
  margin or cost model. When totals differ, the report and the terminal output
  say so; do that arithmetic yourself before calling the bigger plan better.
  The same holds for a plan that spends less: a lower expected outcome may
  still be worth the saving. See [Comparing Plans That Spend Different
  Amounts](#comparing-plans-that-spend-different-amounts).
- **A run forecasts from the data it was fit on.** If the input CSV has been
  edited or appended to since the fit, `forecast` and the other commands that
  forecast from a saved run stop with an error. Restore the original file, or
  run `refresh` on the new data and forecast from that run.

### Forecasting From Python

Another tool (a planning spreadsheet's backend, a notebook, a scheduled job)
can load a fitted run and forecast from it without the command line:

```python
import wanamaker

run = wanamaker.load_run("<run_id>")  # looks in ./.wanamaker
result = run.forecast("plans/q3.csv")  # or a pandas DataFrame
result.mean, result.hdi_low, result.hdi_high  # one value per plan period
result.draws  # per-draw outcomes

ranked = run.compare(["plans/q3.csv", "plans/q3_shift.csv"])
```

These are the same computations as `wanamaker forecast` and
`wanamaker compare-scenarios`, with the same warnings for spend outside the
range the model saw. `run.summary` holds the ROI and contribution estimates.

To see what a forecast will assume before running it, inspect the plan. No
samples are drawn, and the answer comes from the same preparation code the
forecast runs:

```python
inspection = run.inspect_plan("plans/q3.csv")
inspection.layout.gap_periods  # periods before the plan forecast with zero spend
inspection.controls  # each control's values and source: supplied, fitted_mean or zero_fallback
inspection.notes  # the same, in plain English
```

`wanamaker forecast` prints these notes under "Plan assumptions" and adds
them to its report. Watch for two. Periods between the end of the fitted
data and the plan's first period are forecast with zero spend, so less
carryover reaches the plan. A control left out of the plan is held at its
average over the fitted data.

The run's Trust Card and ramp recommendation come from the same code as
`wanamaker trust-card` and `wanamaker recommend-ramp`:

```python
card = run.trust_card()
card.not_evaluated_dimension_names  # checks that did not run, e.g. prior_sensitivity

ramp = run.recommend_ramp("plans/current.csv", "plans/q3_shift.csv")
ramp.status, ramp.recommended_fraction  # sized with the card above
```

The card is rebuilt from the run's files, so the training CSV (and the
lift-test CSV of a calibrated run) must be unchanged, and a refreshed run
reads its `refresh_diff.json`. If that diff is missing, refresh stability
stays on the card as not evaluated; nothing missing makes the card cleaner
than the CLI's.

Suggested scenarios and plans need no wrapper. Pass the run's summary, seed
and engine, with the constraints from its config:

```python
from wanamaker.forecast import (
    resolve_scenario_generation_constraints,
    suggest_plan,
    suggest_scenarios,
)

constraints = resolve_scenario_generation_constraints(run.config)
plans = suggest_plan(
    run.summary, "plans/current.csv", constraints, run.seed, run.engine, budget=250_000
)
candidates = suggest_scenarios(run.summary, "plans/current.csv", constraints, run.seed, run.engine)
```

These match `wanamaker suggest-plan` and `wanamaker suggest-scenarios` run
without command-line overrides.

A run is not a self-contained file. Loading it rebuilds the model from the
CSV it was fit on, so that file must still be available and unchanged;
`load_run` checks it against the hash recorded at fit time and refuses a run
whose data has been edited. If the CSV has moved, pass its new location with
`data_csv=`. The same goes for the lift-test CSV of a calibrated run, with
`lift_test_csv=`. Everything runs on your machine.

## Refresh Workflow

Refresh is one of Wanamaker's headline features. When new data arrives, you can
re-run the model and compare the new estimates to the prior run.

A refresh diff should answer:

- Which historical estimates changed?
- How much did they change?
- Are the movements explainable?
- Did the change affect the decision?

Movement classes include:

| Class | Meaning |
|---|---|
| Within prior credible interval | Expected movement; usually not a concern |
| Improved holdout accuracy | Larger movement, but new fit appears better |
| Unexplained | Trust risk; investigate before acting |
| User-induced | Driven by config or prior changes |

An estimate whose interval is wider than the estimate itself is also flagged
**weakly identified**. The flag sits beside the class and does not change it:
a weakly identified estimate that left its previous interval is still
unexplained.

Channel contributions are compared over the weeks both runs cover. When a
refresh adds new weeks, their contribution is listed separately in the refresh
notes: it is new, not a change to an earlier estimate.

The point is not to freeze history. New data should be allowed to update the
model. The point is to prevent historical estimates from silently changing with
no explanation.

## Risk-Adjusted Ramps

Scenario comparison answers "which plan looks better." It does not answer
"how much of the way toward Plan B should we move now." A model that says
Plan B beats Plan A in expectation is not the same as a model that supports
shifting the full budget today.

`wanamaker recommend-ramp` evaluates a ladder of partial moves
(`x(f) = x0 + f * (x_star - x0)` at `f` in `{10%, 25%, 50%, 75%, 100%}`)
and recommends the largest fraction the model can defend right now. The
verdict is one of four discrete categories:

| Status | Read it as |
|---|---|
| `proceed` | The model supports the recommended fraction. Higher fractions either fail because the model genuinely doesn't believe in larger moves, or you're already at 100%. Act with normal caution. |
| `stage` | The recommended fraction passes, but higher fractions fail on **evidence-quality** grounds — extrapolation, weak Trust Card, or the sizing cap. Adopt the recommended fraction and refresh after new data; the cap may lift on the next run. |
| `test_first` | No positive fraction passes, **and** the binding failures are evidence-quality. The next useful action is a controlled experiment or a refresh, not a smaller move. |
| `do_not_recommend` | No positive fraction passes, and the failures are about expected value or downside risk. The model does not currently support this reallocation in any form. |

A few practical notes:

- **Every CLI run is currently sized at the Trust Card's moderate level.**
  The Trust Card's prior-sensitivity check is not yet run by any command,
  so that dimension always reads "not evaluated". It counts as moderate as a
  precaution, which means `recommend-ramp` uses the moderate sizing cap
  (25 % of the move instead of 50 %) and the moderate Trust Card cap (50 %
  instead of 100 %). The sizing cap binds first, so no step above 25 % can
  pass, however clean the other checks are. Setting a `holdout` window evaluates holdout accuracy but does
  not lift this limit. (From Python, `RiskTolerance.kelly_multiplier_override`
  replaces the multiplier; the 50 % Trust Card cap still applies.) Read a `stage` verdict at 25 % with this in mind: the
  limit is a precaution about a check that has not run, not a finding about
  your model. The ramp explanation
  names the checks that were not run. Reports label these checks "not
  evaluated" rather than "moderate" so they are not mistaken for results
  ([#148](https://github.com/mbagalman/wanamaker/issues/148)).
- The verdict is gated on probability of improvement, probability of
  material loss, lower-tail (CVaR) risk, extrapolation severity, the Trust
  Card, a sizing cap, and an up-front block on
  reallocations involving spend-invariant channels (FR-3.2). The math lives
  in [`docs/internal/risk_adjusted_allocation.md`](../internal/risk_adjusted_allocation.md).
- The sizing cap has a maximum set by the Trust Card: 50 % of the move for
  a clean card, 25 % for moderate (or not evaluated), 10 % for weak. That
  maximum is normally the binding value. The cap can be lower when the
  forecast for the full move is very uncertain, but uncertainty in the
  forecast mainly shows up in the probability and tail-risk gates
  ([#149](https://github.com/mbagalman/wanamaker/issues/149); the math is in
  [the reference](../references/risk_adjusted_allocation_math.md)).
- v1 limits the sizing cap to 50 % even with a clean Trust Card, so
  `proceed` at `f = 100%` is uncommon and `stage` at `f = 50%` is the
  normal "everything looks good" outcome once every Trust Card check runs
  (until prior sensitivity is evaluated, see the first note: 25 %). That is intentional: the v1
  position is "the model can advise on direction, but the user owns the
  decision to commit the full budget."
- `largest_move_share` (the share of moved budget concentrated in one
  channel) is reported on each candidate but is **not** gated in v1. Read
  it alongside the Trust Card; a high concentration on a channel with weak
  identifiability deserves caution that the per-candidate score won't
  capture by itself.

## Common Pitfalls

### Too Little History

MMM needs enough variation over enough time. Fewer than 52 weekly observations
is usually fragile, and fewer than 26 is usually not recommended.

### Seasonal Sales

If your sales rise every December and so does your spend, a model that ignores
the season credits media for it. Wanamaker includes a yearly cycle and a trend
by default. Sharp peaks such as Black Friday still need their own control
column (for example, a `holiday_flag`), because the yearly cycle is smooth.
With less than about two years of data, the model can struggle to tell the
season from media that follows the same calendar.

### Missing Weeks

Every period needs a row. Carryover is computed one row at a time, so if three
weeks are missing, spend from before the gap decays as if one week had passed:
a pulse that should carry 12.5% (at a weekly decay of 0.5) would carry 50%.
`diagnose` treats date gaps as a blocker, and `fit` and `refresh` stop on them.
If nothing ran in those weeks, add the rows with zero spend and the actual
outcome. Dated forecast plans follow the same rule.

### Flat Spend

If a channel spends almost the same amount every week, the model cannot learn
how response changes at different spend levels.

### Collinear Channels

If two channels always move together, the model may struggle to separate their
effects. Wanamaker can still fit, but individual channel estimates may be less
stable.

### Revenue That Isn't Revenue

`target_type: revenue` (the default) tells Wanamaker the target is money in
the same currency as spend. The model then starts from the assumption that
each channel roughly breaks even, and it will not readily believe a channel
returns 50 or 100 per unit spent. That is a sensible starting point for real
revenue, where media usually costs 2–20% of sales.

It is the wrong starting point when the target is conversions, units or leads,
or when spend is recorded in thousands while revenue is in units. Then a
channel's true return per unit of spend can be 100 or more, and the revenue
setting holds it near 1. In a test on a public dataset with true returns of 93
and 171 per unit, the revenue setting estimated about 1 for both, with no
convergence or fit warning; `target_type: other` recovered both within their
intervals.

`diagnose` warns when a revenue target totals more than 100 times media spend.
If you see that warning, check the units: set `target_type: other` for a
non-money target, or put spend and revenue in the same units.

### Carryover at the Start of the Data

The model treats spend before your first row as zero. A channel that was
already running then looks, in the first weeks, as if it had just started:
the effect carried over from earlier spend is missing, and the model credits
it to the baseline instead. For a channel with a 6-week half-life this takes
about 19 weeks to fall below 10%; for a 1-week half-life, about 3 weeks.

`diagnose` prints a note for each channel where those weeks are more than 10%
of the data. Wanamaker does not correct for it. A longer history is the
remedy: the affected weeks stay the same in number and become a smaller share.

### Data That Isn't Weekly

Weekly data is what Wanamaker is designed around. Other regular cadences,
such as monthly, will fit: carryover half-lives are always stated in weeks,
and the model converts them to the length of your rows, so a 6-week half-life
is about 1.4 monthly rows. `diagnose` prints a note when the rows are not
weekly. Monthly data has few rows per year, so the history-length guidance,
written for weekly rows, is harder to meet.

### Target Leakage

Do not include controls that are mechanically derived from the target. A
conversion rate, revenue-derived metric, or post-outcome operational measure can
make the model look better while making the marketing estimates worse.

### Overreading ROI Rankings

A channel with the highest mean ROI is not always the best place to move budget.
Look at the interval, saturation identifiability, historical spend range, and
operational reality.

### Comparing Plans That Spend Different Amounts

`compare-scenarios`, `recommend-ramp` and `suggest-plan` all compare a plan's
modelled outcome with the baseline's. That is the right question when the
budget is fixed and only the split changes. When the totals differ, "beats the
baseline" means "brings in more modelled outcome," not "is the better use of
money." A plan that spends 10% more and is expected to bring in 3% more
revenue will rank above the baseline, and may still lose money once margin is
counted.

Wanamaker adds a note to the comparison, ramp and suggestion reports whenever
a plan's total spend differs from the baseline's by more than 0.1%. It does
not net the spend out, because it does not know your margins. For a fair
read, either compare plans with the same total, or take the expected change in
outcome (and its interval) and set it against the change in spend yourself.

A ramp toward a bigger budget has the same limit: the verdict says how far the
model supports moving toward the target plan's outcome, not whether the extra
spend pays.

### Weekly Totals in Suggested Plans

`suggest-scenarios` and `suggest-plan` move money between channels by changing
each channel's level across the whole plan, keeping its week-by-week shape
from the baseline. Holding the overall budget does not hold each week's total:
moving money from a channel concentrated in early weeks to one spread evenly
changes how much is spent in each week. If a weekly cash or pacing limit
matters, check the weekly totals in the candidate CSVs before using them.

`suggest-scenarios` also stops at `top_n` candidates *before* ranking. It
works through moves in a fixed order (from the lowest-ROI channel to the
highest-ROI channel, largest move first) and keeps the first `top_n` that
pass every constraint. If you then filter those candidates on something the
generator did not check, such as a weekly limit, you may be left with none,
even though other moves would have passed. Raising `top_n` (up to 20) gives a
filter more to work with.

### Reading Average ROI as the Return on More Spend

Wanamaker reports two ROI figures per channel, each with a 95% credible
interval:

- **Average ROI** is the channel's total contribution divided by its total
  spend. It describes the spend already made.
- **Marginal ROI** is the model's estimate of the return on a further 1% of
  spend, added in every period in proportion to what was spent there. It
  describes the next dollar.

Channels have diminishing returns, so marginal ROI is usually lower than average
ROI. A channel with a high average ROI can have a low marginal ROI: most of its
return has already been bought, and moving budget into it would pay less than
the average suggests. Use marginal ROI when the question is "what if we spent a
bit more or a bit less?", and average ROI when the question is "what did this
channel do for us?".

Things to keep in mind:

- Marginal ROI depends on the shape of the saturation curve, which is harder to
  estimate than the channel's total contribution. Expect wider intervals than
  for average ROI.
- It is a statement about a small change. The report's response-curve table
  shows the return on larger steps (from 50% to 150% of what was spent). Steps
  above 100% are beyond the spend the model saw.
- Channels whose spend didn't vary get no marginal ROI. Their curve's shape
  comes from prior knowledge only, so a marginal figure would not be an
  estimate from your data.
- The "all paid media" marginal ROI is the return on 1% more spend on every
  channel at once, in the current mix. It is not the return on putting the next
  dollar into the strongest channel. Channels without a marginal ROI are left
  out of it, though the average ROI beside it includes them; the report then
  names them and gives the share of spend the marginal figure covers.

The definitions and formulas are in `wanamaker.model.marginal`. The values are
in `summary.json` under each channel (`mroi_mean`, `mroi_hdi_low`,
`mroi_hdi_high`, `mroi_evaluation_spend`, `response_curve`) and under
`overall_roi`.

### Treating Extrapolation as Evidence

If a future plan spends far above anything in history, the forecast is partly an
extrapolation. Wanamaker should flag this clearly. Treat it as a reason to stage
or test, not as proof.

## Practical Decision Rules

Use these defaults unless there is a strong reason not to:

- Fix blockers before fitting.
- Treat warnings as report language, not as noise.
- Do not make large reallocations involving spend-invariant channels.
- Prefer scenario comparison over automatic optimization.
- If a recommended plan is far from historical behavior, stage the move and
  refresh after new data arrives.
- Use `wanamaker recommend-ramp` between scenario comparison and execution:
  it ranks the partial moves by posterior risk and tells you which fraction
  the model can defend now versus which need an experiment first.
- Use experiments when a high-value decision depends on a wide interval.

## What To Bring To A Review Meeting

For a stakeholder meeting, bring:

- the executive summary
- the Trust Card
- top channel contributions and ROI intervals
- any scenario comparison output
- any ramp recommendation for the plan you intend to act on
- any refresh diff if this is not the first run
- a short list of decisions the model supports now
- a short list of decisions that need more evidence

The best Wanamaker meeting should not end with "the model said so." It should
end with a clear decision, a clear uncertainty statement, and a clear next
measurement step.
