# Wanamaker

*Knowing which half.*

Wanamaker is an open-source Bayesian marketing mix model. It uses weekly
spend and sales data to estimate how much each marketing channel contributed,
how uncertain those estimates are, and what might change under a proposed budget.

**Alpha release.** Commands, defaults, and report formats may change before 1.0.
These guides describe the current repository. The [PyPI release](https://pypi.org/project/wanamaker/)
may lag behind it.

## Try it with sample data

Use Python 3.11 or newer in a fresh environment. On Windows, follow the
[Windows setup](docs/installation.md#windows) first.

```bash
python -m pip install --pre wanamaker
wanamaker run --example public_benchmark
```

Allow several minutes for the first fit. The example checks synthetic weekly
data, fits a model in quick mode, and saves reports under
`.wanamaker/runs/<run_id>/` in your working directory.

| Open this file | To answer this question |
| --- | --- |
| `trust_card.html` | Which estimates need extra caution? |
| `showcase.html` | How do the channels compare visually? |
| `report.md` | What did the model find, and where is it uncertain? |
| `summary.xlsx` | Which numbers can I explore in a spreadsheet? |

Prefer a browser? [Run the example in Colab](https://colab.research.google.com/github/mbagalman/wanamaker/blob/master/notebooks/quickstart.ipynb).
Colab runs on Google infrastructure. Keep confidential data in a local installation.

## Is Wanamaker a fit?

Wanamaker is designed for marketing analysts working with about 18–36 months
of weekly aggregate data. A typical analysis starts with a CSV of revenue,
channel spend, and factors such as promotions, plus a YAML file describing the columns.

- **Check the data first.** The diagnostic flags gaps and channels where spend barely varied.
- **Compare proposed budgets.** See a range of outcomes for each plan and where it assumes spending beyond historical levels.
- **Track revisions.** When you add new weeks, the refresh report shows which historical estimates changed and flags unexplained shifts.

Core commands run locally without network calls or telemetry. Wanamaker does
not support geographic hierarchies or unrestricted budget optimization.

## Documentation

- [Installation](docs/installation.md) and [quickstart](docs/quickstart.md) walk through a first run.
- [Analyst’s guide](docs/guides/analyst_guide.md) explains the estimates and their limits.
- [CMO guide](docs/guides/cmo_guide.md) explains how to read the reports before changing spend.
- [Worked examples](docs/examples/index.md) cover a TV budget shift, a quarterly refresh, and a lift test.
- [Command and configuration reference](docs/api_reference.md) lists CLI options and YAML fields.
- [Privacy and data handling](docs/guides/privacy.md) explains what stays on disk.
- [Comparison with other tools](docs/guides/comparison.md) covers tradeoffs.

## Contributing

See the [contributor guide](CONTRIBUTING.md) for development setup, design
decisions, and the verification guide.

Released under the [MIT license](LICENSE).
