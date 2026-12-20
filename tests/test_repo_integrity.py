"""Repository-wide Python syntax and subproject README integrity tests."""

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORED_TOP_DIRS = {".git", ".github", "tests", "assets", "docs", "__pycache__", ".pytest_cache"}


def test_all_python_files_parse_cleanly():
    """Repodaki tüm Python dosyaları sözdizimi hatası olmadan derlenebilmelidir."""
    py_files = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in {".venv", "venv", "__pycache__", ".git"} for part in p.parts)
    ]
    assert len(py_files) >= 50

    for py_path in py_files:
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))


def test_every_project_directory_has_readme():
    """Her proje klasöründe README.md bulunmalıdır."""
    project_dirs = [
        d for d in REPO_ROOT.iterdir() if d.is_dir() and d.name not in IGNORED_TOP_DIRS
    ]
    assert len(project_dirs) >= 15

    missing = [
        d.name
        for d in project_dirs
        if not any(p.name == "README.md" for p in d.iterdir())
    ]
    assert not missing, f"README.md eksik proje klasörleri: {missing}"
