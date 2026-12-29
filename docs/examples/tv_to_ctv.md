# Example: a DTC brand reallocates linear TV to CTV

A direct-to-consumer apparel brand has been running roughly $21K/week in
linear TV and $12K/week in CTV. The CMO wants to shift $5K/week from
linear TV to CTV to chase younger viewers. The CFO wants to see the
math before approving the move.

This walk-through uses Wanamaker to:

1. Estimate channel ROIs with credible intervals from history.
2. Score the proposed move against the current plan.
3. Decide whether to ramp the move all at once, partially, or test first.

It runs end-to-end on the bundled `public_benchmark` dataset — no
private data needed. The fit takes about 5–10 minutes on a laptop in
`quick` mode (9 minutes on the Windows laptop we checked it on).

## What you need

Use a Bash shell and a fresh [Python environment](../installation.md).

```bash
git clone https://github.com/mbagalman/wanamaker.git
cd wanamaker
python -m pip install .
```

## Step 1 — Fit the baseline model

```bash
wanamaker run --example public_benchmark
```

Note the run ID printed at the end (e.g. `1a2b3c4d_20260501T120000Z`).
Save it:

```bash
RUN_ID=$(ls -t .wanamaker/runs | head -1)
echo "$RUN_ID"
```

The Markdown report is at `.wanamaker/runs/$RUN_ID/report.md` and the
HTML showcase at `.wanamaker/runs/$RUN_ID/showcase.html`. Open the
showcase in a browser before continuing — the channel ROI table is the
context for everything below.

The dataset is engineered so `linear_tv` has a higher absolute
contribution but `ctv` has a higher per-dollar ROI. That is exactly the
shape of the question the CMO is asking, which is why this dataset is
useful for the example.

## Step 2 — Write the two plans

`baseline.csv` keeps the current mix; `tv_to_ctv.csv` shifts $5K/week
from linear TV to CTV. Both run for the eight weeks after the data ends
(the last week in the data is 2024-12-23), and both spend $71,300 a week,
so the comparison is about the split, not the budget.

```bash
cat > baseline.csv <<'EOF'
period,paid_search,paid_social,linear_tv,ctv,online_video,display,affiliate,email
2024-12-30,11000,8500,20800,12100,8100,5000,3300,2500
2025-01-06,11000,8500,20800,12100,8100,5000,3300,2500
2025-01-13,11000,8500,20800,12100,8100,5000,3300,2500
2025-01-20,11000,8500,20800,12100,8100,5000,3300,2500
2025-01-27,11000,8500,20800,12100,8100,5000,3300,2500
2025-02-03,11000,8500,20800,12100,8100,5000,3300,2500
2025-02-10,11000,8500,20800,12100,8100,5000,3300,2500
2025-02-17,11000,8500,20800,12100,8100,5000,3300,2500
EOF

cat > tv_to_ctv.csv <<'EOF'
period,paid_search,paid_social,linear_tv,ctv,online_video,display,affiliate,email
2024-12-30,11000,8500,15800,17100,8100,5000,3300,2500
2025-01-06,11000,8500,15800,17100,8100,5000,3300,2500
2025-01-13,11000,8500,15800,17100,8100,5000,3300,2500
2025-01-20,11000,8500,15800,17100,8100,5000,3300,2500
2025-01-27,11000,8500,15800,17100,8100,5000,3300,2500
2025-02-03,11000,8500,15800,17100,8100,5000,3300,2500
2025-02-10,11000,8500,15800,17100,8100,5000,3300,2500
2025-02-17,11000,8500,15800,17100,8100,5000,3300,2500
EOF
```

Every amount sits inside the range that channel covered in the data, so
the model has direct evidence for both plans. Wanamaker warns when a plan
goes outside the historical range, and a plan that starts later than the
week after the data ends is forecast as if nothing was spent in between.

## Step 3 — Compare the two plans

```bash
wanamaker compare-scenarios --run-id "$RUN_ID" --plans baseline.csv --plans tv_to_ctv.csv
```

The output ranks the plans by expected outcome with credible intervals.
On our run, `tv_to_ctv` came out ahead on the mean by about $300 of revenue
over eight weeks, against roughly $1.26M for either plan. The interval for
the difference straddles zero, and the probability that the move beats the
baseline is about 55%: close to a coin flip. Your numbers may differ
slightly; the reading should not.

That is the honest answer for this dataset. CTV's true ROI is set higher
than linear TV's (about 0.65 against 0.56), but the gap is small, and the
fitted ROI intervals for both channels run from near zero to about 0.6 for
linear TV and about 1.0 for CTV. Moving $5K a week between them is a change
the model cannot tell apart from noise.

## Step 4 — Ask how far to move

`compare-scenarios` says which plan looks better. It does not say how
much of the way to move toward it. That is the job of `recommend-ramp`:

```bash
wanamaker recommend-ramp --run-id "$RUN_ID" --baseline baseline.csv --target tv_to_ctv.csv
```

The output is one of four verdicts:

| Verdict | What it means |
|---|---|
| `proceed` | The recommended fraction passes. Check the fraction before changing spend. |
| `stage` | Evidence limits a larger move. At the current CLI ceiling of 25%, a $5,000 shift means moving $1,250 per week. |
| `test_first` | The move is plausible, but evidence is too thin — design an experiment first. |
| `do_not_recommend` | Either the math is unfavorable or the Trust Card flags a blocker. |

For this dataset, expect `do_not_recommend`. Every step of the ladder
fails the same gate: the probability that the move improves on the
baseline is 55–59%, below the 75% the ramp requires. Downside risk is not
the problem (the probability of a material loss is 0%); the model simply
can't say the move helps. The full report at
`.wanamaker/runs/$RUN_ID/ramp_baseline_to_tv_to_ctv.md` shows the
per-fraction gate table: which fractions failed and why.

`do_not_recommend` here does not mean "CTV is worse." It means the
history can't support the move either way.

## Step 5 — What this means for the business

Put the numbers in business terms:

- **The change:** $40,000 moved from linear TV to CTV over eight weeks
  ($5,000 a week).
- **The expected payoff:** about $300 of extra revenue, roughly 0.024% of
  the $1.26M the model forecasts for those eight weeks.
- **The odds:** about a 55% chance that the move does better than the
  current plan at all.

That is not a case for changing the plan. Reallocating budget has costs the
model does not see: renegotiating buys, new creative, the team's time, and
the attention of everyone who has to approve and track the change. An
expected gain of $300, with odds barely better than a coin flip, does not
pay for any of that.

**Keeping the current allocation is a reasonable decision**, and it is the
one this analysis supports. Wanamaker is doing its job when it says a
proposed change is not worth making: a tool that endorsed every move it
was shown would not be worth consulting.

The CMO's interest in younger viewers may still be a good strategic reason
to grow CTV, but it is not a reason this data can confirm. If the business
is weighing a materially larger or longer-term CTV commitment, one big
enough that getting it wrong would be expensive, that is the point at which
a CTV lift test earns its cost. A well-designed test would narrow CTV's ROI
far more than more weeks of the same history. See [Lift-test calibration
changes the verdict](lift_test_changes_verdict.md) for how to feed one back
in. For a $5,000-a-week shift, the test would likely cost more than the
decision is worth.

## Step 6 — Read the verdict alongside the showcase

The ramp output answers "how much to shift now". The showcase from Step 1
answers "why do we believe it". Open both side by side before changing
the media plan, or before deciding to leave it alone.

## What this example demonstrates

- **`compare-scenarios`** is descriptive: which plan does the model
  expect to do better?
- **`recommend-ramp`** is prescriptive: how much of the move can we
  defend with the evidence we have right now?
- The two answers can disagree. Here a plan ranks first on expected
  outcome and still gets `do_not_recommend`, because ranking first by a
  few hundred dollars is not evidence that it is better.
- "Don't change the plan" is a legitimate result. Wanamaker will advise
  against a budget move when the evidence doesn't justify it.

## Next reading

- [Risk-Adjusted Allocation Ramps](../guides/analyst_guide.md#risk-adjusted-ramps) —
  how to interpret the four verdicts
- [Refresh after a noisy quarter](refresh_after_noisy_quarter.md) —
  the next workflow you'll need
- [Lift-test calibration changes the verdict](lift_test_changes_verdict.md) —
  what happens when an experiment contradicts the model
