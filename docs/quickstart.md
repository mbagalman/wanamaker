# Quickstart

This tutorial walks through a first Wanamaker analysis using the public example
dataset included in the repository.

The goal is to go from installation to a first Markdown report. The report is
not a final business recommendation by itself. It is the starting point for
reading channel estimates, uncertainty, and the Trust Card.

## Browser version (no install)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mbagalman/wanamaker/blob/master/notebooks/quickstart.ipynb)

The [Colab notebook](https://github.com/mbagalman/wanamaker/blob/master/notebooks/quickstart.ipynb)
runs the same flow end-to-end in a hosted Python kernel. It is the fastest way
to evaluate Wanamaker without a local PyMC install.

## The 30-second version

If you just want to see Wanamaker run end-to-end on the public example:

```bash
git clone https://github.com/mbagalman/wanamaker.git
cd wanamaker
pip install -e ".[dev]"
wanamaker run --example public_benchmark
```

That command chains the readiness diagnostic, a quick-mode fit, and the
report rendering on a dataset shipped inside the package. It prints the
executive summary plus the Model Trust Card to stdout and saves the full
report under `.wanamaker/runs/<run_id>/report.md`. The rest of this page
walks through the same steps individually so you can see what each one
does and how they map to your own data.

## What You Need

- Python 3.11 or newer
- A local checkout of the Wanamaker repository
- A terminal in the repository root

The public example uses synthetic, anonymized weekly marketing data. It is safe
to inspect and commit publicly.

## Install

For development or source checkout usage:

```bash
pip install -e ".[dev]"
```

If you only want to build documentation:

```bash
pip install -e ".[docs]"
```

The Bayesian engine dependencies can take longer to install than the rest of the
package. That is normal.

## Inspect The Example Files

The quickstart uses:

```text
benchmark_data/public_example.csv
benchmark_data/public_example_metadata.json
benchmark_data/public_example.yaml
```

The CSV has one row per week. The key columns are:

| Type | Columns |
|---|---|
| Date | `week` |
| Target | `revenue` |
| Media spend | `paid_search`, `paid_social`, `linear_tv`, `ctv`, `online_video`, `display`, `affiliate`, `email` |
| Controls | `price_index`, `promo_flag`, `holiday_flag`, `macro_index` |

The YAML config tells Wanamaker which columns are media channels, which columns
are controls, and which runtime tier to use.

## Step 1: Run The Readiness Diagnostic

Start by checking whether the data is suitable for MMM:

```bash
wanamaker diagnose benchmark_data/public_example.csv --config benchmark_data/public_example.yaml
```

The diagnostic looks for common problems such as:

- insufficient history
- missing values
- irregular dates
- low spend variation
- collinearity
- too many predictors for the amount of history
- target leakage
- a revenue target far larger than media spend (usually a units mix-up)
- structural breaks

It also prints two notes that do not change the verdict: one when the rows are
not weekly, and one for each long-carryover channel whose first weeks are
missing the effect of spend from before the data starts.

Expected result for the public example: the command should finish without
blockers. Warnings are possible as checks evolve; read them before fitting.

Readiness levels are:

| Level | Meaning |
|---|---|
| `ready` | No blockers or major warnings found |
| `usable_with_warnings` | Fit is possible, but some outputs need caution |
| `diagnostic_only` | Useful for understanding data, not for decisions (reserved: no check produces it yet) |
| `not_recommended` | Do not fit until the data problem is fixed |

## Step 2: Fit The Model

Run a quick fit:

```bash
wanamaker fit --config benchmark_data/public_example.yaml
```

The config uses `runtime_mode: quick` so the tutorial is practical on a laptop.
For real decision support, use the default or full runtime after the workflow is
working.

At the end, Wanamaker prints a run ID and an artifact directory, for example:

```text
Done. Run ID: 1a2b3c4d_20260430T120000Z
  .wanamaker/runs/1a2b3c4d_20260430T120000Z
```

Copy the run ID for the next step.

The run directory contains files such as:

| File | Purpose |
|---|---|
| `manifest.json` | Run ID, fingerprint, seed, engine, readiness level |
| `config.yaml` | Snapshot of the config used for the run |
| `data_hash.txt` | Hash of the input CSV |
| `posterior.nc` | Engine-native posterior draws |
| `summary.json` | Engine-neutral posterior summary |
| `timestamp.txt` | Fit timestamp |
| `engine.txt` | Engine name and version |

## Step 3: Render The Reports

Use the run ID from the fit command. Wanamaker can produce four output formats
from one fitted run; pick the ones that match your audience.

### Markdown report — analyst-facing

```bash
wanamaker report --run-id <run_id>
```

Writes `.wanamaker/runs/<run_id>/report.md`. Includes the executive summary,
channel contribution and ROI language, uncertainty-aware wording, and the Model
Trust Card. Best for git-tracked review and pasting into Slack.

The executive summary is deterministic template output. Wanamaker does not use
LLM calls to generate product reports.

### HTML showcase — stakeholder-facing

```bash
wanamaker showcase --run-id <run_id>
```

Writes `.wanamaker/runs/<run_id>/showcase.html`: a single self-contained HTML
file with all CSS and SVG charts inlined. No JS, no CDN, no external assets, so
it renders identically in browsers, email previews, and print. Includes a
contribution waterfall, channel bars with credible-interval whiskers, ROI dot
plot, per-channel response (saturation) curves, and the Trust Card panel.

For side-by-side scenario comparison, pass plan CSVs:

```bash
wanamaker showcase --run-id <run_id> \
    --scenario base.csv --scenario alt.csv
```

The first plan is treated as the baseline for the comparison table's delta
column.

### Trust Card one-pager — executive-facing

```bash
wanamaker trust-card --run-id <run_id>
```

Writes `.wanamaker/runs/<run_id>/trust_card.html`: a single-page artifact
designed for forwarding to non-technical executives. Plain-English translations
of every Trust Card dimension (no jargon — no "credible interval", "R-hat",
"MCMC"), a verdict pill, and a short "what this means for decisions" block.
Prints to one page on US Letter or A4.

### Excel workbook — analyst slicing

```bash
wanamaker export --run-id <run_id> --format excel
```

Writes `.wanamaker/runs/<run_id>/summary.xlsx`. Sheets: Summary, Channels,
Trust Card, Parameters, optional Refresh diff, optional Scenarios. Numbers are
stored as numbers (not formatted strings) so analysts can pivot and compute on
them directly.

> **Tip:** `wanamaker run --example public_benchmark` runs the diagnostic, fit,
> and *all four* report formats in one command. Use it as the canonical demo.

## Step 4: Read The Trust Card

Before using the results, read the Trust Card.

Pay special attention to any dimension marked `weak`:

- convergence
- holdout accuracy
- refresh stability
- prior sensitivity
- saturation identifiability
- lift-test consistency

A weak dimension does not always mean the whole model is useless. It means the
affected output needs caution. For example, weak saturation identifiability
means you should not make strong reallocation decisions based on that channel's
response curve.

## Step 5: Compare Future Plans

Once you have a fitted run, you can compare user-supplied future spend plans.
Each plan should use the same channel names as the training data.

Example wide-format plan:

```csv
period,paid_search,paid_social,linear_tv,ctv,online_video,display,affiliate,email
2024-12-30,21000,16000,30000,15000,12000,8500,6000,2800
2025-01-06,21000,16000,30000,15000,12000,8500,6000,2800
```

Start a plan in the period right after the training data ends (the example
data ends on 2024-12-23). If a plan starts later, Wanamaker assumes no spend
in the periods in between, and the forecast loses the carryover from recent
spend. Keep each channel inside the range it covered in the training data;
Wanamaker flags amounts outside it.

Forecast one plan:

```bash
wanamaker forecast --run-id <run_id> --plan path/to/plan.csv
```

Compare multiple plans:

```bash
wanamaker compare-scenarios --run-id <run_id> --plans path/to/base.csv --plans path/to/test.csv
```

Scenario comparison is not automatic optimization. You provide the candidate
plans. Wanamaker ranks them with uncertainty and flags extrapolation beyond the
historical spend ranges seen in the training data.

## Step 6: Refresh When New Data Arrives

After more weeks of data are available, update the CSV and run:

```bash
wanamaker refresh --config benchmark_data/public_example.yaml
```

Refresh uses light posterior anchoring and writes a diff report. The diff shows
which historical estimates moved and whether the movement looks expected,
user-induced, or unexplained. Estimates the data barely pin down are also
marked weakly identified, which is context and not an explanation.

Use refresh to avoid silently rewriting history. A changed estimate is not
automatically bad, but it should be visible and explainable.

## Step 7 (optional): Ask How Far To Move

Scenario comparison ranks the plans you supplied. It does not tell you how
much of the way toward the preferred plan to adopt today. The
`recommend-ramp` command answers that question.

You will need a baseline plan and a target plan. Both must use the same
columns as the training data. For this tutorial, write two simple
two-period plans next to the example YAML:

```bash
cat > base.csv <<EOF
period,paid_search,paid_social,linear_tv,ctv,online_video,display,affiliate,email
2024-12-30,18000,15000,28000,15000,12000,8000,5500,2600
2025-01-06,18000,15000,28000,15000,12000,8000,5500,2600
EOF

cat > alt.csv <<EOF
period,paid_search,paid_social,linear_tv,ctv,online_video,display,affiliate,email
2024-12-30,21000,16000,30000,15000,12000,8500,6000,2800
2025-01-06,21000,16000,30000,15000,12000,8500,6000,2800
EOF
```

`base.csv` continues the previous spend mix; `alt.csv` spends $7,200 a week
more, mostly on search and social. Because the totals differ, the ramp
report notes that its verdict compares modelled revenue only: it does not show
that the extra revenue covers the extra spend. With a fitted run ID
in hand, ask Wanamaker how far to move:

```bash
wanamaker recommend-ramp --run-id <run_id> --baseline base.csv --target alt.csv
```

The output is a discrete verdict — one of `proceed`, `stage`,
`test_first`, or `do_not_recommend` — plus a per-candidate gate table and
a Markdown report saved to:

```text
.wanamaker/runs/<run_id>/ramp_base_to_alt.md
```

Read the verdict alongside the candidate table. The verdict tells you
which fraction of the move the model can defend now; the table shows
*why* higher fractions failed (extrapolation, weak Trust Card, expected
value, downside risk). v1 limits each recommendation to 50% of the move
even on a clean run, so a `stage` verdict at 50% is the typical "everything looks
good" outcome and `proceed` at 100% is uncommon — that is intentional.

For the design rationale and the four-status interpretation guide, see
[Risk-Adjusted Allocation Ramps](internal/risk_adjusted_allocation.md).

## Troubleshooting

### The diagnostic says the data is not recommended

Do not jump straight to `--skip-validation`. Read the blockers first. Common
causes are too little history, missing target values, duplicate dates, or a
structural break.

### Fit is slow

Start with `runtime_mode: quick` in the YAML config. Once the workflow works,
move to `standard` for normal analysis and `full` for final decision support.

### A channel has weak saturation identifiability

Check whether spend changed enough in history. Flat spend can support a rough
contribution estimate, but it cannot support a confident response curve.

### Scenario comparison flags extrapolation

The plan is outside the spend range the model observed. Treat the result as a
staged test candidate, not as proof that the full move is safe.

### The report language is cautious

That is intentional. Wanamaker changes wording when uncertainty is high or the
Trust Card flags a risk. Cautious language is a feature, not a failure.

## Next Reading

- [Worked Examples](examples/index.md) — three end-to-end walk-throughs:
  TV→CTV reallocation, refresh after a noisy quarter, lift-test calibration
- [Analyst's Guide](guides/analyst_guide.md)
- [What Wanamaker Tells Your CMO](guides/cmo_guide.md)
- [Risk-Adjusted Allocation Ramps](internal/risk_adjusted_allocation.md)
- [Privacy and Data Handling](guides/privacy.md)
- [Technical Architecture](internal/architecture.md)
