"""Paths and modelling constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "panel_format.csv"
ASSETS_DIR = ROOT / "assets"
BANNER_IMAGE = ASSETS_DIR / "Energy.jpg"
SIDEBAR_IMAGE = ASSETS_DIR / "Energy1.jpeg"
REPORTS_DIR = ROOT / "reports"

# Missing-value policy for modelling. Plots keep NaN so charts can show gaps.
# "ffill_within_country": forward-fill each country's series using only past values.
# "drop": drop rows with missing model features.
MODEL_MISSING_POLICY = "ffill_within_country"

TRAIN_END_YEAR = 2012
TEST_START_YEAR = 2013
TEST_END_YEAR = 2022
RANDOM_STATE = 42

WORLD_ENTITY = "Total World"
