# Energy Analysis Dashboard

Interactive Streamlit dashboard for energy, emissions and population analysis.

[![CI](https://github.com/Ahsan97Javed/energy-analysis-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahsan97Javed/energy-analysis-dashboard/actions/workflows/ci.yml)

## What it is

The app shows country and world views of primary energy, fuel mix, renewable share, CO2 emissions from energy, and population. It also reports a time-split forecast of next year's primary energy and a classifier for whether renewable share rises next year.

![Population Analysis tab](assets/screenshots/population.png)

![Energy Analysis tab](assets/screenshots/energy.png)

![Correlation Analysis tab](assets/screenshots/correlation.png)

![Machine Learning tab](assets/screenshots/machine-learning.png)

![Global Data tab](assets/screenshots/global.png)

## Data

Source: Energy Institute Statistical Review of World Energy 2023, 72nd edition, published by the Energy Institute. The panel extract in this repository covers 1965 to 2022.

The Country column contains 108 individual countries and 32 regional aggregates. Aggregates are names starting with Total or Other, plus Rest of World. The country selector lists only the 108 countries.

The Consolidated Dataset Glossary spreadsheet on the Energy Institute downloads page is behind an email and reCAPTCHA gate and could not be downloaded for this rewrite. Units below are taken from the 2023 Statistical Review workbook:

| Column | Label | Unit | Workbook source |
| --- | --- | --- | --- |
| pop | Population | million people | Derived: `primary_ej * 1e9 / primary_ej_pc` equals `pop * 1e6` |
| primary_ej | Primary energy consumption | exajoules | Primary Energy: Consumption, Exajoules |
| primary_ej_pc | Primary energy consumption per capita | gigajoules per person | Primary energy: Consumption per capita, Gigajoule per capita |
| oilcons_ej | Oil consumption | exajoules | Oil: Consumption, Exajoules |
| gascons_ej | Natural gas consumption | exajoules | Natural Gas: Consumption, Exajoules |
| coalcons_ej | Coal consumption | exajoules | Coal: Consumption, Exajoules |
| coalprod_ej | Coal production | exajoules | Coal: Production, Exajoules |
| gasprod_ej | Natural gas production | exajoules | Natural Gas: Production, Exajoules |
| nuclear_ej | Nuclear energy consumption | exajoules | Nuclear: Consumption, Exajoules (input-equivalent) |
| hydro_ej | Hydroelectricity consumption | exajoules | Hydroelectricity: Consumption, Exajoules |
| renewables_ej | Renewable energy consumption excluding hydro | exajoules | Renewables: Consumption, Exajoules (input-equivalent) |
| ren_power_ej | Renewable power consumption excluding hydro | exajoules | Matches solar + wind + biomass, geothermal and other |
| solar_ej | Solar consumption | exajoules | Renewables: Consumption - Solar, Exajoules (input-equivalent) |
| wind_ej | Wind consumption | exajoules | Renewables: Consumption - Wind, Exajoules (input-equivalent) |
| biogeo_ej | Biomass, geothermal and other renewables | exajoules | Renewables: Consumption - Geothermal, Biomass and Other |
| co2_combust_per_ej | CO2 emissions from energy per unit of primary energy | million tonnes of CO2 per exajoule | Intensity whose product with primary_ej matches the CO2 table |
| co2_mt | CO2 emissions from energy | million tonnes of CO2 | Carbon Dioxide Emissions from Energy, Million tonnes of carbon dioxide |

## How to run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Development tools:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
python scripts/evaluate.py
```

The repository includes a `.devcontainer/devcontainer.json` for Codespaces and local dev containers. It uses Python 3.11 and starts `streamlit run app.py`.

## Methods

Renewable share is `(hydro_ej + renewables_ej) / primary_ej * 100`. Hydro is included. `ren_power_ej` is not used for this share, because it leaves hydro out.

CO2 emissions in million tonnes are `co2_mt = co2_combust_per_ej * primary_ej`. For 2022 this matches the Statistical Review CO2 table: Germany 634.88, India 2595.85, US 4825.78, Total World 34374.09.

Forecasting predicts next year's `primary_ej` from lagged features available up to the previous year. Training uses target years up to 2012. Testing uses 2013 to 2022. A rolling-origin evaluation is also reported. Baselines are persistence and a linear trend. Metrics are MAE and MAPE in exajoules.

The classifier predicts whether renewable share rises next year. It uses a time-based split. Baselines are the majority class and the previous year's direction.

Missing numeric values are left missing for plots. For modelling, values are forward-filled within each country only. Categorical columns are not filled with the mode.

## Results

From `reports/forecast_results.csv`, holdout 2013 to 2022:

| Model | Scope | MAE (EJ) | MAPE (%) |
| --- | --- | --- | --- |
| persistence | pooled | 0.228 | 4.23 |
| pooled_random_forest | pooled | 0.587 | 5.11 |
| linear_trend | pooled | 1.257 | 16.16 |

The random forest does not beat persistence.

Classification holdout, 2013 to 2022:

| Model | Balanced accuracy | ROC AUC | Test positive rate |
| --- | --- | --- | --- |
| random_forest | 0.554 | 0.562 | 0.662 |
| majority_class | 0.500 | 0.500 | 0.662 |
| same_direction_as_last_year | 0.488 | 0.488 | 0.662 |

## Limitations

- Each country has a short yearly sample, about 45 to 58 points.
- Many series trend over time, so random splits and raw correlations are misleading.
- The Statistical Review estimates some series and revises earlier years.
- There is no GDP in this extract, so the dashboard does not claim energy efficiency.
- Some countries have missing values, including Nigeria in 2022.
- Git history still contains the old committed virtual environments. Removing those blobs with `git filter-repo` is left as an optional later step.
