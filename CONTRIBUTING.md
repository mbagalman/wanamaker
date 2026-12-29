# Contributing to Wanamaker

For help running an analysis, start with the [user guide](docs/index.md).

## Development setup

From the repository root in a Python 3.11+ environment, run

```bash
python -m pip install -e ".[dev,docs]"
ruff check .
pytest
mkdocs build --strict
```

Use `mkdocs serve` to preview the user guide. Keep setup, workflows, and
interpretation in the published pages listed in [mkdocs.yml](mkdocs.yml).
Keep planning notes in `docs/internal/` and old reviews in `docs/archive/`.
Excluded files remain public on GitHub. Never include confidential data.

## Design and verification

- [Repository conventions](AGENTS.md)
- [Product requirements](docs/internal/wanamaker_brd_prd.md) and [architecture](docs/internal/architecture.md)
- [Bayesian engine decision](docs/decisions/0001-bayesian-engine-selection.md) and [sampler notes](docs/internal/sampler_geometry_plan.md)
- [Adstock and saturation](docs/references/adstock_and_saturation.md)
- [Ramp design](docs/internal/risk_adjusted_allocation.md) and [mathematical reference](docs/references/risk_adjusted_allocation_math.md)
- [Verification guide](docs/verification.md) maps requirements to code and tests.
  Update the matching row when adding, moving, or renaming a requirement claim.

## Platform test coverage

### No downloads at run time

Core commands make no network calls. `tests/test_network_isolation.py` runs
the six core commands with outbound network blocked, but only on Linux in CI
(`.github/workflows/network_isolation.yml`, using a network namespace). The
equivalent has not been run on Windows.

### What CI covers on Windows

- `.github/workflows/install.yml`: a plain `pip install .` on `windows-latest`,
  then `wanamaker --help`, `diagnose --help`, and `diagnose` on the bundled
  example. No fit.
- `.github/workflows/ci.yml`: the unit tests on `windows-latest`, and the
  engine tests (real PyMC fits) on `windows-latest` for Python 3.11 and 3.12.
  These use `pip` on the runner's own Python, not conda. The GitHub Windows
  runner image includes a MinGW `g++`, so these lanes do not show what happens
  on a machine without a compiler.
