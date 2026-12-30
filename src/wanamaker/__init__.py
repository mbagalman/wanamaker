"""Wanamaker -- open-source Bayesian marketing mix model.

Strategic and product context lives in ``docs/internal/wanamaker_brd_prd.md``.
Architectural invariants and contributor guidance live in ``AGENTS.md``.

Public workflows are exposed through ``wanamaker.cli``. ``load_run`` opens a
fitted run from Python so another tool can forecast from it, and ``read_run``
reads one run's results without loading the Bayesian engine. The package
remains pre-1.0 while the modeling, reporting, and release contracts stabilize.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from wanamaker.saved_run import RunRecord, SavedRun, SavedRunError, load_run, read_run

try:
    __version__ = _pkg_version("wanamaker")
except PackageNotFoundError:  # pragma: no cover -- only hit when run from a
    # source checkout that has not been ``pip install``-ed (e.g. tarball
    # extraction). Keep ``pyproject.toml`` as the single source of truth and
    # fall back to a sentinel so consumers can still inspect the attribute.
    __version__ = "0.0.0+unknown"

__all__ = [
    "RunRecord",
    "SavedRun",
    "SavedRunError",
    "__version__",
    "load_run",
    "read_run",
]
