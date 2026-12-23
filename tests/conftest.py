"""Shared fixtures for the Murmind test suite.

Default run (`pytest`): fast CPU tests. `pytest -m slow`: longer CPU tests. `pytest -m gpu`: CUDA tests (skipped
without a CUDA device). `pytest -m ""`: everything.
"""
from __future__ import annotations

import pytest
import warp as wp

wp.config.quiet = True


def _import_package():
    """Import every murmind module once, so that the skills, playbooks and plugins the package registers at import are
    in place before any test runs (the registry clean-up below keeps them)."""
    import importlib
    import pkgutil

    import murmind

    for m in pkgutil.walk_packages(murmind.__path__, "murmind."):
        if m.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(m.name)
        except Exception:  # noqa: BLE001  (optional dependencies)
            pass


_import_package()
wp.config.quiet = True


def cuda_available() -> bool:
    try:
        return wp.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    if cuda_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _clean_registry():
    """Remove skills and playbooks a test registered (code skills stay: they cannot be removed)."""
    from murmind import skillkit

    skills, books = list(skillkit.REGISTRY), list(skillkit.PLAYBOOKS)
    yield
    for name in [n for n in skillkit.PLAYBOOKS if n not in books]:
        skillkit.unregister(name)
    for name in reversed([n for n in skillkit.REGISTRY if n not in skills]):
        try:
            skillkit.unregister(name, force=True)
        except skillkit.SkillError:
            pass


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path, monkeypatch):
    """Run every test in its own temporary folder, so that nothing a run writes lands in the repository."""
    monkeypatch.chdir(tmp_path)
