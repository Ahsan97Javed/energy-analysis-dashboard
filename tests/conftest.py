from pathlib import Path

import pytest

from energy_dashboard.data import load_dashboard_frames

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def frames():
    return load_dashboard_frames(REPO_ROOT / "data" / "panel_format.csv")


@pytest.fixture(scope="session")
def countries(frames):
    return frames[1]


@pytest.fixture(scope="session")
def aggregates(frames):
    return frames[2]
