"""Metrics and units tests."""

from __future__ import annotations

from energy_dashboard.metrics import (
    lowest_energy_per_person,
    population_cagr,
    renewable_share_table,
    rows_for_year,
    top_co2_emitters,
    top_energy_consumers,
    world_metrics,
)
from energy_dashboard.units import UNITS


PLOTTED_COLUMNS = {
    "pop",
    "pop_growth",
    "fossil_ej",
    "renewable_ej",
    "renewable_share",
    "co2_mt",
    "primary_ej",
    "primary_ej_pc",
    "oilcons_ej",
    "gascons_ej",
    "coalcons_ej",
    "nuclear_ej",
    "hydro_ej",
    "renewables_ej",
    "pop_cagr",
    "co2_per_person",
}


def test_units_cover_all_plotted_columns():
    missing = sorted(PLOTTED_COLUMNS - set(UNITS))
    assert missing == []


def test_global_metrics_single_year(panel):
    year = 2022
    world = world_metrics(panel["world"], year)
    assert world["year"] == year
    emitters = top_co2_emitters(panel["countries"], year)
    consumers = top_energy_consumers(panel["countries"], year)
    share = renewable_share_table(panel["countries"], year)
    low = lowest_energy_per_person(panel["countries"], year)
    year_rows = rows_for_year(panel["countries"], year)
    assert set(emitters["Country"]).issubset(set(year_rows["Country"]))
    assert set(consumers["Country"]).issubset(set(year_rows["Country"]))
    assert set(share["Country"]).issubset(set(year_rows["Country"]))
    assert set(low["Country"]).issubset(set(year_rows["Country"]))
    assert not emitters["Country"].str.startswith(("Total", "Other", "Rest")).any()


def test_population_growth_is_percent(panel):
    growth = population_cagr(panel["countries"], 2012, 2022)
    # Percent values, not fractions. A 1% change should appear near 1, not 0.01.
    assert growth["pop_cagr"].abs().median() > 0.05
    assert growth["pop_cagr"].abs().max() < 20
