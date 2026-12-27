"""Year-specific metrics, rankings, and energy-mix helpers."""

from __future__ import annotations

import pandas as pd

from energy_dashboard.data import MIX_COMPONENTS, energy_mix, renewable_share

# Plotly country-name fixes for the choropleth.
PLOTLY_COUNTRY_NAMES = {
    "US": "United States",
    "Turkiye": "Turkey",
    "Czech Republic": "Czechia",
    "China Hong Kong SAR": "Hong Kong",
    "Trinidad & Tobago": "Trinidad and Tobago",
}


def rows_for_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return rows for a single year."""
    return df.loc[df["Year"] == year].copy()


def world_row(world_df: pd.DataFrame, year: int) -> pd.Series:
    """Return the Total World row for one year."""
    rows = rows_for_year(world_df, year)
    if rows.empty:
        raise ValueError(f"No Total World row for {year}")
    return rows.iloc[0]


def world_metrics(world_df: pd.DataFrame, year: int) -> dict[str, float]:
    """Headline World values for the selected year."""
    row = world_row(world_df, year)
    fossil = row["oilcons_ej"] + row["gascons_ej"] + row["coalcons_ej"]
    renewable_ej = row["hydro_ej"] + row["renewables_ej"]
    return {
        "year": year,
        "co2_mt": float(row["co2_mt"]),
        "pop_million": float(row["pop"]),
        "primary_ej": float(row["primary_ej"]),
        "fossil_ej": float(fossil),
        "renewable_ej": float(renewable_ej),
        "renewable_share": float(renewable_share(pd.DataFrame([row])).iloc[0]),
    }


def world_co2_series(world_df: pd.DataFrame) -> pd.DataFrame:
    """Total World CO2 emissions from energy, in million tonnes, by year."""
    out = world_df[["Year", "co2_mt"]].dropna().sort_values("Year")
    return out.reset_index(drop=True)


def country_aggregate_co2_check(
    countries_df: pd.DataFrame,
    aggregates_df: pd.DataFrame,
    year: int,
) -> dict[str, float]:
    """Compare Total World CO2 with the sum of countries plus Other* rows."""
    world = world_metrics(
        aggregates_df.loc[aggregates_df["Country"] == "Total World"],
        year,
    )["co2_mt"]
    countries = rows_for_year(countries_df, year)["co2_mt"].sum(min_count=1)
    others = aggregates_df.loc[aggregates_df["Country"].str.startswith("Other")]
    other_sum = rows_for_year(others, year)["co2_mt"].sum(min_count=1)
    combined = float(countries) + float(other_sum)
    return {
        "world_co2_mt": float(world),
        "countries_co2_mt": float(countries),
        "other_co2_mt": float(other_sum),
        "countries_plus_other_co2_mt": combined,
        "difference_mt": combined - float(world),
    }


def mix_for_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Six-component mix for one entity-year, or a sum across rows."""
    year_df = rows_for_year(df, year)
    totals = energy_mix(year_df).sum(min_count=1)
    out = totals.rename("value_ej").rename_axis("component").reset_index()
    return out


def top_energy_consumers(countries_df: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    year_df = rows_for_year(countries_df, year)
    return (
        year_df.dropna(subset=["primary_ej"])
        .sort_values("primary_ej", ascending=False)
        .head(n)[["Country", "primary_ej"]]
        .reset_index(drop=True)
    )


def top_co2_emitters(countries_df: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    year_df = rows_for_year(countries_df, year)
    return (
        year_df.dropna(subset=["co2_mt"])
        .sort_values("co2_mt", ascending=False)
        .head(n)[["Country", "co2_mt"]]
        .reset_index(drop=True)
    )


def top_co2_per_person(countries_df: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    year_df = rows_for_year(countries_df, year).copy()
    year_df["co2_per_person"] = year_df["co2_mt"] / year_df["pop"]
    return (
        year_df.dropna(subset=["co2_per_person"])
        .sort_values("co2_per_person", ascending=False)
        .head(n)[["Country", "co2_per_person"]]
        .reset_index(drop=True)
    )


def renewable_share_table(countries_df: pd.DataFrame, year: int) -> pd.DataFrame:
    year_df = rows_for_year(countries_df, year).copy()
    year_df = year_df.dropna(subset=["renewable_share", "primary_ej"])
    year_df["plotly_name"] = year_df["Country"].map(lambda name: PLOTLY_COUNTRY_NAMES.get(name, name))
    return year_df[["Country", "plotly_name", "renewable_share", "primary_ej"]].reset_index(drop=True)


def top_renewable_share(countries_df: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    table = renewable_share_table(countries_df, year)
    return table.sort_values("renewable_share", ascending=False).head(n).reset_index(drop=True)


def lowest_energy_per_person(countries_df: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    year_df = rows_for_year(countries_df, year)
    return (
        year_df.dropna(subset=["primary_ej_pc"])
        .sort_values("primary_ej_pc", ascending=True)
        .head(n)[["Country", "primary_ej_pc"]]
        .reset_index(drop=True)
    )


def population_cagr(
    countries_df: pd.DataFrame,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Compound annual population growth rate, in percent, over a chosen window."""
    if end_year <= start_year:
        raise ValueError("end_year must be after start_year")
    start = rows_for_year(countries_df, start_year)[["Country", "pop"]].rename(columns={"pop": "pop_start"})
    end = rows_for_year(countries_df, end_year)[["Country", "pop"]].rename(columns={"pop": "pop_end"})
    merged = start.merge(end, on="Country", how="inner").dropna()
    years = end_year - start_year
    merged = merged.loc[(merged["pop_start"] > 0) & (merged["pop_end"] > 0)].copy()
    merged["pop_cagr"] = ((merged["pop_end"] / merged["pop_start"]) ** (1 / years) - 1) * 100
    return merged.reset_index(drop=True)


def slowest_population_growth(
    countries_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    n: int = 10,
) -> pd.DataFrame:
    table = population_cagr(countries_df, start_year, end_year)
    return table.sort_values("pop_cagr", ascending=True).head(n)[["Country", "pop_cagr"]].reset_index(drop=True)


def fossil_and_renewable_series(world_df: pd.DataFrame) -> pd.DataFrame:
    """World fossil (oil+gas+coal) and renewable (hydro+renewables) series."""
    out = world_df[["Year", "oilcons_ej", "gascons_ej", "coalcons_ej", "hydro_ej", "renewables_ej"]].copy()
    out["fossil_ej"] = out["oilcons_ej"] + out["gascons_ej"] + out["coalcons_ej"]
    out["renewable_ej"] = out["hydro_ej"] + out["renewables_ej"]
    return out[["Year", "fossil_ej", "renewable_ej"]].sort_values("Year").reset_index(drop=True)


def assert_single_year(df: pd.DataFrame, year: int) -> None:
    years = set(df["Year"].unique()) if "Year" in df.columns else {year}
    if years - {year}:
        raise AssertionError(f"Expected only year {year}, found {sorted(years)}")
