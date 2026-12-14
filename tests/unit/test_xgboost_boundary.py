"""Hard Rule 3: xgboost stays inside ``wanamaker._xgboost_aux``.

Tree models never produce ROI, saturation or adstock output. The simplest
way to hold that line is to keep the import in one place: no module outside
``_xgboost_aux`` may import xgboost.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "wanamaker"
ALLOWED_DIR = PACKAGE_ROOT / "_xgboost_aux"


def _imports_xgboost(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "xgboost" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "xgboost":
            return True
    return False


def test_only_the_aux_package_may_import_xgboost() -> None:
    modules = list(PACKAGE_ROOT.rglob("*.py"))
    assert modules, "no modules found under src/wanamaker"
    offenders = [
        str(path.relative_to(PACKAGE_ROOT))
        for path in modules
        if ALLOWED_DIR not in path.parents and _imports_xgboost(path)
    ]
    assert not offenders, f"xgboost imported outside _xgboost_aux: {offenders}"
