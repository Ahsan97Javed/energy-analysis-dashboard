import subprocess
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from energy_dashboard.config import BANNER_IMAGE, DATA_PATH, REPO_ROOT, SIDEBAR_IMAGE
from energy_dashboard.units import UNITS

PLOTTED_COLUMNS = {
    "Year",
    "pop",
    "pop_growth",
    "fossil_ej",
    "renewable_ej",
    "renewable_share",
    "co2_mt",
    "primary_ej",
    "primary_ej_pc",
    "pop_cagr",
}


def test_units_cover_all_plotted_columns():
    missing = sorted(PLOTTED_COLUMNS - set(UNITS))
    assert missing == []


def test_load_uses_relative_paths():
    assert DATA_PATH == REPO_ROOT / "data" / "panel_format.csv"
    assert DATA_PATH.exists()
    assert BANNER_IMAGE.exists()
    assert SIDEBAR_IMAGE.exists()
    assert REPO_ROOT == Path(__file__).resolve().parents[1]


def test_app_smoke():
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    at.selectbox[0].select("Germany").run()
    assert not at.exception
    at.selectbox[0].select("India").run()
    assert not at.exception


def test_evaluate_script_reproducible(tmp_path):
    script = REPO_ROOT / "scripts" / "evaluate.py"
    first = REPO_ROOT / "reports" / "forecast_results.csv"
    subprocess.run([sys.executable, str(script)], check=True, cwd=REPO_ROOT)
    run1 = pd.read_csv(first)
    subprocess.run([sys.executable, str(script)], check=True, cwd=REPO_ROOT)
    run2 = pd.read_csv(first)
    pd.testing.assert_frame_equal(run1, run2)
