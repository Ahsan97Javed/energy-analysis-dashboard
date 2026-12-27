"""Year-specific metrics for the Global tab and country summaries."""

from __future__ import annotations

import pandas as pd

from energy_dashboard.data import energy_mix, renewable_share

WORLD_NAME = "Total World"


def latest_year(df: pd.DataFrame) -> int:
    return int(df["Year"].max())


def year_slice(df: pd.DataFrame, year: int) -> pd.DataFrame:
    return df.loc[df["Year"] == year].copy()


def world_row(aggregates: pd.DataFrame, year: int) -> pd.Series:
    rows = aggregates.loc[
        (aggregates["Country"] == WORLD_NAME) & (aggregates["Year"] == year)
    ]
    if rows.empty:
        raise ValueError(f"No {WORLD_NAME} row for {year}")
    return rows.iloc[0]


def world_metrics(aggregates: pd.DataFrame, year: int) -> dict[str, float]:
    row = world_row(aggregates, year)
    fossil = row["oilcons_ej"] + row["gascons_ej"] + row["coalcons_ej"]
    renewable = row["hydro_ej"] + row["renewables_ej"]
    return {
        "year": year,
        "co2_mt": float(row["co2_mt"]) if pd.notna(row["co2_mt"]) else float("nan"),
        "pop": float(row["pop"]) if pd.notna(row["pop"]) else float("nan"),
        "primary_ej": float(row["primary_ej"]) if pd.notna(row["primary_ej"]) else float("nan"),
        "fossil_ej": float(fossil) if pd.notna(fossil) else float("nan"),
        "renewable_ej": float(renewable) if pd.notna(renewable) else float("nan"),
        "renewable_share": float(renewable_share(pd.DataFrame([row])).iloc[0]),
    }


def world_co2_trend(aggregates: pd.DataFrame) -> pd.DataFrame:
    world = aggregates.loc[aggregates["Country"] == WORLD_NAME, ["Year", "co2_mt"]].copy()
    return world.sort_values("Year")


def country_co2_crosscheck(
    countries: pd.DataFrame, aggregates: pd.DataFrame, year: int
) -> dict[str, float]:
    """Compare Total World CO2 with the sum of countries plus Other* and Rest of World."""
    country_year = year_slice(countries, year)
    residual = aggregates.loc[
        (aggregates["Year"] == year)
        & (
            aggregates["Country"].str.startswith("Other")
            | (aggregates["Country"] == "Rest of World")
        )
    ]
    country_sum = float(country_year["co2_mt"].sum(skipna=True))
    residual_sum = float(residual["co2_mt"].sum(skipna=True))
    world = world_metrics(aggregates, year)["co2_mt"]
    return {
        "world_co2_mt": world,
        "countries_co2_mt": country_sum,
        "residual_co2_mt": residual_sum,
        "countries_plus_residual_co2_mt": country_sum + residual_sum,
    }


def top_energy_consumers(countries: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    frame = year_slice(countries, year)[["Country", "primary_ej"]].dropna()
    return frame.sort_values("primary_ej", ascending=False).head(n).reset_index(drop=True)


def top_co2_emitters(countries: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    frame = year_slice(countries, year)[["Country", "co2_mt"]].dropna()
    return frame.sort_values("co2_mt", ascending=False).head(n).reset_index(drop=True)


def top_co2_per_person(countries: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    frame = year_slice(countries, year)[["Country", "co2_mt", "pop"]].dropna()
    frame = frame.loc[frame["pop"] > 0].copy()
    # pop is in million people, so tonnes per person = co2_mt / pop
    frame["co2_t_per_person"] = frame["co2_mt"] / frame["pop"]
    return frame.sort_values("co2_t_per_person", ascending=False).head(n).reset_index(drop=True)


def renewable_share_table(countries: pd.DataFrame, year: int) -> pd.DataFrame:
    frame = year_slice(countries, year)[
        ["Country", "hydro_ej", "renewables_ej", "primary_ej"]
    ].copy()
    frame["renewable_share"] = renewable_share(frame)
    return frame.dropna(subset=["renewable_share"]).reset_index(drop=True)


def top_renewable_share(countries: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    frame = renewable_share_table(countries, year)
    return frame.sort_values("renewable_share", ascending=False).head(n).reset_index(drop=True)


def lowest_energy_per_person(countries: pd.DataFrame, year: int, n: int = 10) -> pd.DataFrame:
    frame = year_slice(countries, year)[["Country", "primary_ej_pc"]].dropna()
    return frame.sort_values("primary_ej_pc", ascending=True).head(n).reset_index(drop=True)


def population_cagr(
    countries: pd.DataFrame, start_year: int, end_year: int, n: int = 10
) -> pd.DataFrame:
    """Slowest population growth as a compound annual rate, in percent."""
    start = year_slice(countries, start_year)[["Country", "pop"]].rename(
        columns={"pop": "pop_start"}
    )
    end = year_slice(countries, end_year)[["Country", "pop"]].rename(columns={"pop": "pop_end"})
    merged = start.merge(end, on="Country", how="inner").dropna()
    years = end_year - start_year
    if years <= 0:
        raise ValueError("end_year must be after start_year")
    valid = merged.loc[(merged["pop_start"] > 0) & (merged["pop_end"] > 0)].copy()
    valid["pop_cagr"] = ((valid["pop_end"] / valid["pop_start"]) ** (1 / years) - 1) * 100
    return valid.sort_values("pop_cagr", ascending=True).head(n).reset_index(drop=True)


def mix_for_entity(df: pd.DataFrame, country: str, year: int) -> pd.DataFrame:
    rows = df.loc[(df["Country"] == country) & (df["Year"] == year)]
    if rows.empty:
        return pd.DataFrame(columns=["Energy Source", "Consumption"])
    mix = energy_mix(rows).iloc[0]
    out = mix.rename_axis("column").reset_index(name="Consumption")
    labels = {
        "oilcons_ej": "Oil",
        "gascons_ej": "Natural gas",
        "coalcons_ej": "Coal",
        "nuclear_ej": "Nuclear",
        "hydro_ej": "Hydroelectricity",
        "renewables_ej": "Renewables excluding hydro",
    }
    out["Energy Source"] = out["column"].map(labels)
    return out[["Energy Source", "Consumption"]]


def fossil_and_renewable_series(country_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Year", "oilcons_ej", "gascons_ej", "coalcons_ej", "hydro_ej", "renewables_ej"]
    out = country_df[cols].copy()
    out["fossil_ej"] = out["oilcons_ej"] + out["gascons_ej"] + out["coalcons_ej"]
    out["renewable_ej"] = out["hydro_ej"] + out["renewables_ej"]
    return out
