"""Load the panel, split aggregates from countries, and prepare frames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energy_dashboard.config import DATA_PATH, MODEL_MISSING_POLICY, WORLD_ENTITY

MIX_COMPONENTS = [
    "oilcons_ej",
    "gascons_ej",
    "coalcons_ej",
    "nuclear_ej",
    "hydro_ej",
    "renewables_ej",
]


def is_aggregate_name(name: str) -> bool:
    """Return True for regional aggregates mixed into the Country column."""
    return name.startswith("Total") or name.startswith("Other") or name == "Rest of World"


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and parse Year as an integer."""
    df = pd.read_csv(path)
    df["Year"] = df["Year"].astype(int)
    return df


def split_entities(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split individual countries from regional aggregates.

    Aggregates are names starting with Total or Other, plus Rest of World.
    Total World remains available in the aggregates frame for the global tab.
    """
    aggregate_mask = df["Country"].map(is_aggregate_name)
    countries = df.loc[~aggregate_mask].copy()
    aggregates = df.loc[aggregate_mask].copy()
    return countries, aggregates


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add emissions totals and the six-component energy mix."""
    out = df.copy()
    out["co2_mt"] = out["co2_combust_per_ej"] * out["primary_ej"]
    out["fossil_ej"] = out["oilcons_ej"] + out["gascons_ej"] + out["coalcons_ej"]
    out["renewable_ej"] = out["hydro_ej"] + out["renewables_ej"]
    out["renewable_share"] = renewable_share(out)
    out["low_carbon_share"] = low_carbon_share(out)
    return out


def energy_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the six components that add up to primary_ej."""
    return df[MIX_COMPONENTS].copy()


def renewable_share(df: pd.DataFrame) -> pd.Series:
    """Renewable share of primary energy, including hydro, in percent."""
    return (df["hydro_ej"] + df["renewables_ej"]) / df["primary_ej"] * 100


def low_carbon_share(df: pd.DataFrame) -> pd.Series:
    """Renewables plus nuclear, as a percent of primary energy."""
    return (df["hydro_ej"] + df["renewables_ej"] + df["nuclear_ej"]) / df["primary_ej"] * 100


def country_list(countries_df: pd.DataFrame) -> list[str]:
    """Sorted country names for the selector."""
    return sorted(countries_df["Country"].dropna().unique().tolist())


def aggregate_list(aggregates_df: pd.DataFrame) -> list[str]:
    """Sorted aggregate names for the optional Regions selector."""
    return sorted(aggregates_df["Country"].dropna().unique().tolist())


def world_series(aggregates_df: pd.DataFrame) -> pd.DataFrame:
    """Rows for Total World, used as the published global cross-check."""
    return aggregates_df.loc[aggregates_df["Country"] == WORLD_ENTITY].copy()


def prepare_plot_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Keep NaN values for plots. Plotly leaves gaps rather than inventing points."""
    return add_derived_columns(df)


def _forward_fill_within_country(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill numeric columns inside each country, using only past years."""
    out = df.sort_values(["Country", "Year"]).copy()
    numeric_cols = out.select_dtypes(include="number").columns.tolist()
    # Year is numeric but must not be filled from another row's value.
    fill_cols = [col for col in numeric_cols if col != "Year"]
    out[fill_cols] = out.groupby("Country", sort=False)[fill_cols].ffill()
    return out


def prepare_model_frame(
    df: pd.DataFrame,
    policy: str = MODEL_MISSING_POLICY,
    required_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Prepare a modelling frame without filling across countries.

    Categorical columns are never filled with the mode.
    """
    out = add_derived_columns(df)
    if policy == "ffill_within_country":
        out = _forward_fill_within_country(out)
    elif policy != "drop":
        raise ValueError(f"Unknown missing-value policy: {policy}")

    if required_columns:
        out = out.dropna(subset=required_columns)
    elif policy == "drop":
        numeric_cols = out.select_dtypes(include="number").columns.tolist()
        out = out.dropna(subset=numeric_cols)
    return out.reset_index(drop=True)


def load_panel(path: str | Path = DATA_PATH) -> dict[str, pd.DataFrame]:
    """Load, split, and attach derived columns for the app."""
    raw = load_raw(path)
    countries, aggregates = split_entities(raw)
    return {
        "raw": raw,
        "countries": prepare_plot_frame(countries),
        "aggregates": prepare_plot_frame(aggregates),
        "world": prepare_plot_frame(world_series(aggregates)),
    }
