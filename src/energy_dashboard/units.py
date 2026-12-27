"""Human labels and units for plotted columns.

Units are taken from the Energy Institute Statistical Review glossary and the
2023 Review tables. Where the glossary is silent or conflicts with the published
tables, the notes below say so.
"""

# Source notes used by the README:
# Glossary: https://www.energyinst.org/__data/assets/excel_doc/0020/1540505/Consolidated-Dataset-Narrow-Format-Glossary.xlsx
# 2023 Review PDF: https://www.energyinst.org/__data/assets/pdf_file/0004/1055542/EI_Stat_Review_PDF_single_3.pdf

UNITS = {
    "Country": {"label": "Country", "unit": ""},
    "Year": {"label": "Year", "unit": ""},
    "pop": {
        "label": "Population",
        "unit": "million people",
        "note": (
            "The consolidated-dataset glossary lists pop with a blank units field. "
            "Germany 2022 population is 83.37, and 12.30 EJ / 83.37 million people "
            "equals the published 147.5 GJ per capita, so the series is treated as "
            "million people."
        ),
    },
    "Region": {"label": "Region", "unit": ""},
    "SubRegion": {"label": "Subregion", "unit": ""},
    "OPEC": {"label": "OPEC member", "unit": ""},
    "EU": {"label": "EU member", "unit": ""},
    "OECD": {"label": "OECD member", "unit": ""},
    "CIS": {"label": "CIS member", "unit": ""},
    "biogeo_ej": {
        "label": "Geothermal, biomass and other",
        "unit": "EJ",
        "source": "Glossary: Geothermal, biomass and other, Exajoules",
    },
    "co2_combust_per_ej": {
        "label": "Carbon intensity",
        "unit": "million tonnes CO2 per EJ",
        "source": (
            "Glossary: Carbon intensity, CO2 per exajoules. The product of this "
            "column and primary_ej matches published CO2 from energy in million "
            "tonnes, so the intensity is million tonnes of CO2 per exajoule."
        ),
    },
    "coalcons_ej": {
        "label": "Coal consumption",
        "unit": "EJ",
        "source": "Glossary: Coal consumption, Exajoules",
    },
    "coalprod_ej": {
        "label": "Coal production",
        "unit": "EJ",
        "source": "Glossary: Coal production, Exajoules",
    },
    "gascons_ej": {
        "label": "Gas consumption",
        "unit": "EJ",
        "source": "Glossary: Gas Consumption, Exajoules",
    },
    "gasprod_ej": {
        "label": "Gas production",
        "unit": "EJ",
        "source": "Glossary: Gas Production, Exajoules",
    },
    "hydro_ej": {
        "label": "Hydroelectricity",
        "unit": "EJ",
        "source": "Glossary: Hydro consumption, Exajoules",
    },
    "nuclear_ej": {
        "label": "Nuclear energy",
        "unit": "EJ",
        "source": "Glossary: Nuclear consumption, Exajoules",
    },
    "oilcons_ej": {
        "label": "Oil consumption",
        "unit": "EJ",
        "source": "Glossary: Oil consumption, Exajoules",
    },
    "primary_ej": {
        "label": "Primary energy consumption",
        "unit": "EJ",
        "source": "Glossary: Primary energy consumption, Exajoules",
    },
    "primary_ej_pc": {
        "label": "Primary energy consumption per capita",
        "unit": "GJ per person",
        "source": (
            "The 2023 Review table 'Primary energy Consumption per capita' is "
            "labelled Gigajoule per capita and lists Germany 2022 as 147.5. The "
            "glossary entry says Exajoules per capita, which does not match the "
            "stored values or the published table."
        ),
    },
    "ren_power_ej": {
        "label": "Renewable power",
        "unit": "EJ",
        "source": "Glossary: Renewable power consumption, Exajoules",
    },
    "renewables_ej": {
        "label": "Renewables excluding hydro",
        "unit": "EJ",
        "source": (
            "Glossary: Renewable power consumption, Exajoules. In this panel, "
            "renewables_ej is larger than ren_power_ej and hydro is reported "
            "separately, matching the Review tables for renewables excluding hydro."
        ),
    },
    "solar_ej": {
        "label": "Solar",
        "unit": "EJ",
        "source": "Glossary: Solar consumption, Exajoules",
    },
    "wind_ej": {
        "label": "Wind",
        "unit": "EJ",
        "source": "Glossary: Wind consumption, Exajoules",
    },
    "co2_mt": {
        "label": "CO2 emissions from energy",
        "unit": "million tonnes CO2",
        "source": (
            "Derived as co2_combust_per_ej * primary_ej. The 2023 Review CO2 "
            "table is in million tonnes of carbon dioxide."
        ),
    },
    "fossil_ej": {
        "label": "Fossil fuel consumption",
        "unit": "EJ",
    },
    "renewable_ej": {
        "label": "Renewable energy including hydro",
        "unit": "EJ",
    },
    "renewable_share": {
        "label": "Renewable share of primary energy",
        "unit": "%",
    },
    "low_carbon_share": {
        "label": "Low-carbon share of primary energy",
        "unit": "%",
    },
    "pop_growth": {
        "label": "Population growth rate",
        "unit": "%",
    },
    "pop_cagr": {
        "label": "Population compound annual growth rate",
        "unit": "%",
    },
    "co2_per_person": {
        "label": "CO2 emissions per person",
        "unit": "tonnes CO2 per person",
    },
}


def label_for(column: str) -> str:
    """Return 'Label (unit)' or just the label when no unit is set."""
    meta = UNITS[column]
    if meta["unit"]:
        return f"{meta['label']} ({meta['unit']})"
    return meta["label"]


def plotly_labels(*columns: str) -> dict:
    """Map column names to Plotly axis labels."""
    return {column: label_for(column) for column in columns}
