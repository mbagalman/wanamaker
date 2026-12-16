# Installation

Wanamaker is in active pre-1.0 development. The package is not published to
PyPI yet, so the supported path today is a source checkout.

## Requirements

- Python 3.11+
- No R runtime
- No GPU requirement for v1
- No network access required for core commands after installation

The selected Bayesian engine is PyMC. Install time can be longer than a small
pure-Python package because the scientific Python stack is part of the runtime.

## Source Checkout

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/mbagalman/wanamaker.git
cd wanamaker
pip install -e ".[dev]"
```

For documentation work:

```bash
pip install -e ".[docs]"
```

For both development and docs:

```bash
pip install -e ".[dev,docs]"
```

Verify the CLI is available:

```bash
wanamaker --help
wanamaker run --example public_benchmark
```

The example writes artifacts under `.wanamaker/runs/<run_id>/`.

## Windows

`diagnose` works with an ordinary `pip install`. Fitting, forecasting and the
other commands that run the model are where Windows needs care, because PyMC's
backend (PyTensor) compiles C code. This section records the setup we have
actually run fits on, and what we have not tested.

### The tested setup

Fits have been run locally on Windows 11 in a conda environment (Miniforge,
conda-forge channel) with:

| Package | Version |
|---|---|
| Python | 3.12.13 |
| PyMC | 5.28.5 |
| PyTensor | 2.38.3 |
| ArviZ | 0.23.4 |
| NumPy | 2.4.6 |
| numba | 0.65.1 |
| gcc / g++ (conda-forge `gxx`) | 15.2.0 |

```bash
conda create -n wanamaker -c conda-forge python=3.12 gxx
conda activate wanamaker
pip install -e ".[dev]"
```

Things we learned running fits this way:

- **Activate the environment, or use `conda run`.** Calling the environment's
  `python.exe` directly, without activating it, crashed with a DLL load error
  (`0xC06D007F`): the compiler and maths-library DLLs are only on `PATH` when
  the environment is active. `conda run -n wanamaker wanamaker fit ...` works.
- **The first fit is slower.** PyTensor compiles its C code on first use and
  caches it, so the first fit after an install (or an upgrade) takes longer
  than later ones. On a slow machine the compile lock can time out; raise the
  limit with `PYTENSOR_FLAGS=compile__timeout=3600`.
- **Cap the maths-library threads when chains run in parallel.** Standard and
  full mode run 4 chains at once. On our machine, 4-chain sampling hung until
  the thread pools were capped, because MKL's OpenMP and numba's OpenMP were
  both loaded. Set these before fitting:

  ```powershell
  $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
  $env:OPENBLAS_NUM_THREADS = "1"; $env:NUMBA_NUM_THREADS = "1"
  ```

  Each chain is a little slower, but the run finishes.
- **Set `PYTHONUTF8=1` when output is captured.** Reports contain non-ASCII
  characters (for example "·" and "—"), and the default Windows code page can
  fail to encode them when output is piped or redirected.
- **Python scripts need a main guard.** Sampling can run in separate
  processes, and Windows starts them by re-importing your script. A script
  that uses `wanamaker.load_run(...)` or drives the engine directly should put
  that code under `if __name__ == "__main__":`. The `wanamaker` command does
  not need this.

### Where files are written

- Run artifacts: the project's `.wanamaker/` directory (or the configured
  artifact directory).
- PyTensor's compile cache: under `%LOCALAPPDATA%\PyTensor\` by default.
  Override it with `PYTENSOR_FLAGS=base_compiledir=<path>` if that location is
  not writable.

Wanamaker itself writes nothing else. We have not audited every dependency:
numba can keep its own cache, and ArviZ and matplotlib (if installed) may
create configuration directories. If your environment restricts writable
locations, check those too.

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

### Not tested

- **No C++ compiler.** PyTensor then warns and falls back to slower Python
  implementations. Our one observation: engine tests that take minutes with a
  compiler ran for hours without one. We have not measured a full fit this way,
  so treat a compiler-free setup as unsupported for fitting. `diagnose` does
  not compile anything.
- **A pip-only install on a user's machine.** CI runs fits this way on the
  runner, which has a compiler; we have not tried it on a machine without
  conda and without a separately installed compiler.
- **A frozen or bundled interpreter** (PyInstaller and similar). Not tried.

## Docker

A `Dockerfile` ships in the repository root. Until an official image is
published, build it locally:

```bash
git clone https://github.com/mbagalman/wanamaker.git
cd wanamaker
docker build -t wanamaker .
```

Run the bundled example:

```bash
docker run --rm wanamaker run --example public_benchmark
```

Run a command against local files by mounting your project directory:

```bash
docker run --rm -v "$PWD":/workspace wanamaker diagnose /workspace/data.csv --config /workspace/config.yaml
```

Run artifacts written under `/workspace/.wanamaker/` persist on the host when
the project directory is mounted.

## Not Yet Published

The future user-facing install paths are still release work:

- `pip install wanamaker` after the PyPI package is published
- `docker run --rm wanamaker/wanamaker ...` after the official image is published

Until then, use the source checkout or locally built Docker image.
