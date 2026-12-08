"""Architecture contract tests enforcing zero ML training deps in kurva-core."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PACKAGES = frozenset({"torch", "torchvision", "timm", "kornia", "kurva_ml_lab"})
FORBIDDEN_TOML_SUBSTRINGS = ("torch", "torchvision", "timm", "kornia", "kurva-ml-lab")


def _extract_imports(source_path: Path) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def test_pyproject_forbids_ml_training_dependencies() -> None:
    """Verify pyproject.toml does not declare any forbidden ML training packages."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    raw_text = pyproject_path.read_text(encoding="utf-8").lower()
    for forbidden in FORBIDDEN_TOML_SUBSTRINGS:
        assert forbidden not in raw_text, f"Forbidden dependency {forbidden!r} in pyproject.toml"

    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert parsed["project"]["name"] == "kurva-core"


def test_source_files_do_not_import_forbidden_packages() -> None:
    """AST-scan all Python modules outside tests/ for forbidden ML imports."""
    for py_file in REPO_ROOT.rglob("*.py"):
        if "tests" in py_file.parts or ".venv" in py_file.parts:
            continue
        imports = _extract_imports(py_file)
        violations = imports & FORBIDDEN_PACKAGES
        assert not violations, f"{py_file} imports forbidden packages: {sorted(violations)}"
