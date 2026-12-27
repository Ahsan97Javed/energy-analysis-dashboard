"""Load the panel CSV, separate aggregates from countries, and derive fields."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Modelling missing values: forward-fill within each country, using only past
# values, so a later year cannot leak into an earlier one. Categorical columns
# are never filled with the mode.
MISSING_VALUE_STRATEGY = "forward_fill_within_country"

MIX_COLUMNS = (
    "oilcons_ej",
    "gascons_ej",
    "coalcons_ej",
    "nuclear_ej",
    "hydro_ej",
    "renewables_ej",
)

CATEGORICAL_COLUMNS = ("Region", "SubRegion", "Country")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "panel_format.csv"


def is_aggregate_name(name: str) -> bool:
    """Return True for regional aggregates mixed into the Country column."""
    return name.startswith("Total") or name.startswith("Other") or name == "Rest of World"


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the CSV and parse Year as an integer."""
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    df = pd.read_csv(csv_path)
    df["Year"] = df["Year"].astype(int)
    return df


def split_entities(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split individual countries from regional aggregates.

    Aggregates are names starting with Total or Other, plus Rest of World.
    Total World remains available in the aggregates frame for cross-checks.
    """
    aggregate_mask = df["Country"].map(is_aggregate_name)
    countries = df.loc[~aggregate_mask].copy()
    aggregates = df.loc[aggregate_mask].copy()
    return countries, aggregates


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add emissions totals and shares. Missing inputs stay missing."""
    out = df.copy()
    out["co2_mt"] = out["co2_combust_per_ej"] * out["primary_ej"]
    out["fossil_ej"] = out["oilcons_ej"] + out["gascons_ej"] + out["coalcons_ej"]
    out["renewable_share"] = renewable_share(out)
    out["low_carbon_share"] = low_carbon_share(out)
    return out


def energy_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the six primary-energy components that add up to primary_ej."""
    return df.loc[:, list(MIX_COLUMNS)].copy()


def renewable_share(df: pd.DataFrame) -> pd.Series:
    """Renewable share of primary energy, including hydro, in percent.

    Definition: (hydro_ej + renewables_ej) / primary_ej * 100.
    """
    share = (df["hydro_ej"] + df["renewables_ej"]) / df["primary_ej"] * 100
    return share.where(df["primary_ej"].notna() & (df["primary_ej"] != 0))


def low_carbon_share(df: pd.DataFrame) -> pd.Series:
    """Low-carbon share: hydro, other renewables, and nuclear, in percent."""
    numer = df["hydro_ej"] + df["renewables_ej"] + df["nuclear_ej"]
    share = numer / df["primary_ej"] * 100
    return share.where(df["primary_ej"].notna() & (df["primary_ej"] != 0))


def prepare_for_modelling(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a modelling frame without leaking across countries or years.

    Numeric gaps are forward-filled within each country only. Categorical
    columns are left unchanged.
    """
    if MISSING_VALUE_STRATEGY != "forward_fill_within_country":
        raise ValueError(f"Unsupported missing-value strategy: {MISSING_VALUE_STRATEGY}")

    out = df.sort_values(["Country", "Year"]).copy()
    numeric_cols = [
        col
        for col in out.select_dtypes(include="number").columns
        if col not in CATEGORICAL_COLUMNS
    ]
    out[numeric_cols] = out.groupby("Country", sort=False)[numeric_cols].ffill()
    return out


def country_list(countries_df: pd.DataFrame) -> list[str]:
    names = sorted(countries_df["Country"].dropna().unique().tolist())
    return names


def aggregate_list(aggregates_df: pd.DataFrame) -> list[str]:
    return sorted(aggregates_df["Country"].dropna().unique().tolist())


def load_dashboard_frames(
    path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw data, add derived columns, and split countries from aggregates."""
    raw = add_derived_columns(load_raw(path))
    countries, aggregates = split_entities(raw)
    return raw, countries, aggregates
