"""Shared pytest configuration.

Tests marked ``engine`` run real PyMC fits, some of them minutes long. They
are skipped unless ``WANAMAKER_RUN_ENGINE_TESTS=1``, so a plain ``pytest``
stays fast and never imports the PyMC stack by accident.
"""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``engine``-marked tests unless the engine gate is set."""
    if os.getenv("WANAMAKER_RUN_ENGINE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="Set WANAMAKER_RUN_ENGINE_TESTS=1 to run engine tests.")
    for item in items:
        if "engine" in item.keywords:
            item.add_marker(skip)
