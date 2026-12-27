"""Human labels and units for dataset columns.

Units are taken from the Energy Institute Statistical Review of World Energy
2023 workbook, which matches this panel extract (years 1965 to 2022):

- Primary Energy: Consumption is in Exajoules.
- Primary energy: Consumption per capita is in Gigajoule per capita.
- Carbon Dioxide Emissions from Energy is in Million tonnes of carbon dioxide.
- Oil, gas, coal, nuclear, hydro and renewables consumption series used here
  are in Exajoules (nuclear and renewables on an input-equivalent basis).

The Consolidated Dataset Glossary spreadsheet on the Energy Institute
downloads page is behind an email and reCAPTCHA gate and could not be
retrieved. Population is stored in millions: for Germany in 2022,
primary_ej * 1e9 / primary_ej_pc equals pop * 1e6.
"""

from __future__ import annotations

# Each entry is (human label, unit). An empty unit means a dimensionless flag
# or identifier.
UNITS: dict[str, tuple[str, str]] = {
    "Country": ("Country or region", ""),
    "Year": ("Year", ""),
    "pop": ("Population", "million people"),
    "Region": ("Region", ""),
    "SubRegion": ("Sub-region", ""),
    "OPEC": ("OPEC member", "0 or 1"),
    "EU": ("EU member", "0 or 1"),
    "OECD": ("OECD member", "0 or 1"),
    "CIS": ("CIS member", "0 or 1"),
    "biogeo_ej": ("Biomass, geothermal and other renewables", "exajoules"),
    "co2_combust_per_ej": (
        "CO2 emissions from energy per unit of primary energy",
        "million tonnes of CO2 per exajoule",
    ),
    "coalcons_ej": ("Coal consumption", "exajoules"),
    "coalprod_ej": ("Coal production", "exajoules"),
    "gascons_ej": ("Natural gas consumption", "exajoules"),
    "gasprod_ej": ("Natural gas production", "exajoules"),
    "hydro_ej": ("Hydroelectricity consumption", "exajoules"),
    "nuclear_ej": ("Nuclear energy consumption", "exajoules"),
    "oilcons_ej": ("Oil consumption", "exajoules"),
    "primary_ej": ("Primary energy consumption", "exajoules"),
    "primary_ej_pc": ("Primary energy consumption per capita", "gigajoules per person"),
    "ren_power_ej": (
        "Renewable power consumption excluding hydro",
        "exajoules",
    ),
    "renewables_ej": ("Renewable energy consumption excluding hydro", "exajoules"),
    "solar_ej": ("Solar consumption", "exajoules"),
    "wind_ej": ("Wind consumption", "exajoules"),
    "co2_mt": ("CO2 emissions from energy", "million tonnes of CO2"),
    "renewable_share": ("Renewable share of primary energy", "percent"),
    "low_carbon_share": ("Low-carbon share of primary energy", "percent"),
    "fossil_ej": ("Fossil fuel consumption", "exajoules"),
    "renewable_ej": ("Renewable energy including hydro", "exajoules"),
    "pop_growth": ("Population growth rate", "percent"),
    "pop_cagr": ("Population compound annual growth rate", "percent"),
    "energy_per_capita": ("Primary energy consumption per capita", "gigajoules per person"),
}


def label_for(column: str) -> str:
    """Return a chart label that includes the unit when one is defined."""
    if column not in UNITS:
        raise KeyError(f"No unit entry for column {column!r}")
    name, unit = UNITS[column]
    if unit:
        return f"{name} ({unit})"
    return name


def unit_for(column: str) -> str:
    if column not in UNITS:
        raise KeyError(f"No unit entry for column {column!r}")
    return UNITS[column][1]


def plotly_labels(*columns: str) -> dict[str, str]:
    return {column: label_for(column) for column in columns}
