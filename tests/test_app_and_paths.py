"""App smoke, path, and reproducibility tests."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

from energy_dashboard.config import BANNER_IMAGE, DATA_PATH, SIDEBAR_IMAGE


def test_app_smoke():
    at = AppTest.from_file("app.py", default_timeout=90)
    at.run()
    assert not at.exception
    at.selectbox[0].select("Germany").run()
    assert not at.exception
    at.selectbox[0].select("India").run()
    assert not at.exception


def test_load_uses_relative_paths(repo_root):
    assert DATA_PATH == repo_root / "data" / "panel_format.csv"
    assert BANNER_IMAGE == repo_root / "assets" / "Energy.jpg"
    assert SIDEBAR_IMAGE == repo_root / "assets" / "Energy1.jpeg"
    assert DATA_PATH.exists()
    assert BANNER_IMAGE.exists()
    assert SIDEBAR_IMAGE.exists()


def test_evaluate_script_reproducible(repo_root, tmp_path):
    script = repo_root / "scripts" / "evaluate.py"
    first = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    first_forecast = pd.read_csv(repo_root / "reports" / "forecast_results.csv")
    first_class = pd.read_csv(repo_root / "reports" / "classification_results.csv")
    second = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    second_forecast = pd.read_csv(repo_root / "reports" / "forecast_results.csv")
    second_class = pd.read_csv(repo_root / "reports" / "classification_results.csv")
    pd.testing.assert_frame_equal(first_forecast, second_forecast)
    pd.testing.assert_frame_equal(first_class, second_class)
    assert first.returncode == 0
    assert second.returncode == 0
    assert tmp_path.exists()
