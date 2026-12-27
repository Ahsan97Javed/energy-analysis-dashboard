"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from energy_dashboard.data import load_panel  # noqa: E402


@pytest.fixture(scope="session")
def panel():
    return load_panel(ROOT / "data" / "panel_format.csv")


@pytest.fixture(scope="session")
def repo_root():
    return ROOT
