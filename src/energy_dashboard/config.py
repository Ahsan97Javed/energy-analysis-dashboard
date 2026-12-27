"""Paths and modelling constants."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "panel_format.csv"
ASSETS_DIR = REPO_ROOT / "assets"
BANNER_IMAGE = ASSETS_DIR / "Energy.jpg"
SIDEBAR_IMAGE = ASSETS_DIR / "Energy1.jpeg"
REPORTS_DIR = REPO_ROOT / "reports"

TRAIN_END_YEAR = 2012
TEST_START_YEAR = 2013
TEST_END_YEAR = 2022
RANDOM_STATE = 42
DEFAULT_GLOBAL_YEAR = 2022
POPULATION_GROWTH_WINDOW = 10
