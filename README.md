# Energy Analysis Dashboard

[![CI](https://github.com/Ahsan97Javed/energy-analysis-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahsan97Javed/energy-analysis-dashboard/actions/workflows/ci.yml)

Interactive Streamlit dashboard for energy, emissions, and population analysis covering 108 countries and 32 regional groupings from 1965 to 2022.

## Screenshots

Population tab:

![Population Analysis tab](assets/screenshots/tab1_population.png)

Energy tab:

![Energy Analysis tab](assets/screenshots/tab2_energy.png)

Correlation tab:

![Correlation Analysis tab](assets/screenshots/tab3_correlation.png)

Machine Learning tab:

![Machine Learning tab](assets/screenshots/tab4_ml.png)

Global tab:

![Global Data tab](assets/screenshots/tab5_global.png)

## Data

The panel is a 24-column extract of the Energy Institute Statistical Review of World Energy, 2023 edition (72nd edition), published by the Energy Institute, London. The 2023 Review covers 1965 to 2022.

Sources:

- Statistical Review of World Energy 2023: https://www.energyinst.org/__data/assets/pdf_file/0004/1055542/EI_Stat_Review_PDF_single_3.pdf
- Consolidated dataset glossary: https://www.energyinst.org/__data/assets/excel_doc/0020/1540505/Consolidated-Dataset-Narrow-Format-Glossary.xlsx
- Download page: https://www.energyinst.org/statistical-review/resources-and-data-downloads

The `Country` column contains 140 names: 108 individual countries and 32 regional aggregates. Aggregates are names starting with `Total` or `Other`, plus `Rest of World`. `Total World` is kept for labelled world figures.

Citation: Energy Institute (2023), Statistical Review of World Energy 2023, Energy Institute, London.

### Columns and units

| Column | Label | Unit | Notes |
| --- | --- | --- | --- |
| Country | Country | | Includes countries and regional aggregates |
| Year | Year | | Integer year |
| pop | Population | million people | Glossary units field is blank. Treated as million people because Germany 2022 population 83.37 and 12.30 EJ imply the published 147.5 GJ per capita |
| Region | Region | | |
| SubRegion | Subregion | | |
| OPEC, EU, OECD, CIS | Membership flags | | |
| biogeo_ej | Geothermal, biomass and other | EJ | Glossary |
| co2_combust_per_ej | Carbon intensity | million tonnes CO2 per EJ | Glossary: "Carbon intensity", "CO2 per exajoules". Product with primary_ej matches published CO2 in million tonnes |
| coalcons_ej | Coal consumption | EJ | Glossary |
| coalprod_ej | Coal production | EJ | Glossary |
| gascons_ej | Gas consumption | EJ | Glossary |
| gasprod_ej | Gas production | EJ | Glossary |
| hydro_ej | Hydroelectricity | EJ | Glossary |
| nuclear_ej | Nuclear energy | EJ | Glossary |
| oilcons_ej | Oil consumption | EJ | Glossary |
| primary_ej | Primary energy consumption | EJ | Glossary |
| primary_ej_pc | Primary energy consumption per capita | GJ per person | 2023 Review table is labelled Gigajoule per capita. Glossary says Exajoules per capita, which does not match the stored values |
| ren_power_ej | Renewable power | EJ | Glossary. Equals solar + wind + biogeo |
| renewables_ej | Renewables excluding hydro | EJ | Glossary wording is "Renewable power consumption". In this panel the series is larger than ren_power_ej and matches the Review renewables tables |
| solar_ej | Solar | EJ | Glossary |
| wind_ej | Wind | EJ | Glossary |
| co2_mt | CO2 emissions from energy | million tonnes CO2 | Derived as co2_combust_per_ej * primary_ej |

## How to run

Python 3.11 is required.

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

The repository includes a `.devcontainer/devcontainer.json` for Codespaces and local dev containers. It opens `README.md` and `app.py` and starts the dashboard on port 8501.

## Methods

Renewable share is `(hydro_ej + renewables_ej) / primary_ej * 100`. Hydro is included. `ren_power_ej` alone is not used, because it leaves hydro out.

CO2 emissions from energy are derived as `co2_mt = co2_combust_per_ej * primary_ej`, in million tonnes. Checks against the 2023 Review:

- Germany 2022: 634.9 million tonnes published, 634.88 derived
- India 2022: 2595.8 million tonnes published, 2595.85 derived
- US 2022: 4825.8 million tonnes published, 4825.78 derived
- Total World 2022: 34374.1 million tonnes published, 34374.09 derived

Forecasting predicts next year's `primary_ej` from information available at year t: this year's and last year's primary energy, population growth, fossil share, renewable share, and a country training-mean feature. The model predicts the year-ahead change and adds it back to this year's value. Training target years end in 2012. Test target years are 2013 to 2022. Persistence (next year equals this year) and a per-country linear trend are the baselines. Metrics are MAE and MAPE in EJ. R-squared is not the headline metric.

The classifier predicts whether renewable share rises next year. Baselines are the majority class and the previous year's direction. Reported scores are balanced accuracy and ROC AUC, with the test-set positive rate.

Missing values are left as NaN for plots. For modelling, each country's numeric series is forward-filled from past years only. Categorical columns are not filled with the mode.

## Results

Hold-out results from `reports/forecast_results.csv`:

| Model | Split | MAE (EJ) | MAPE (%) | n |
| --- | --- | --- | --- | --- |
| persistence | holdout 2013-2022 | 0.228 | 4.23 | 785 |
| linear_trend | holdout 2013-2022 | 1.102 | 16.05 | 785 |
| random_forest_pooled | holdout 2013-2022 | 0.214 | 5.01 | 785 |
| persistence | rolling origin mean | 0.228 | 4.23 | 785 |
| linear_trend | rolling origin mean | 1.102 | 16.05 | 785 |
| random_forest_pooled | rolling origin mean | 0.213 | 4.71 | 785 |

The pooled Random Forest beats persistence on MAE. MAPE is slightly higher than persistence.

Classification hold-out results from `reports/classification_results.csv`:

| Model | Balanced accuracy | ROC AUC | Test positive rate |
| --- | --- | --- | --- |
| majority_class | 0.500 | 0.500 | 0.592 |
| same_direction_as_last_year | 0.556 | 0.556 | 0.592 |
| logistic_regression | 0.549 | 0.573 | 0.592 |
| random_forest | 0.575 | 0.627 | 0.592 |

## Limitations

- Per-country samples are short, often about 45 to 58 years.
- Many series trend over time, so level correlations mostly reflect shared trend.
- The Statistical Review revises historical estimates between editions.
- This dataset has no GDP, so energy use per person is not a measure of efficiency.
- Country coverage is incomplete. In 2022, 27 of the 108 country names have no primary-energy value, and USSR and Netherlands Antilles have no 2022 row.
- The sum of 108 countries plus `Other*` CO2 in 2022 is 34617.4 Mt, 243.3 Mt above Total World (34374.1 Mt).

## History note

The original repository committed Windows virtual environments, including about 617 MB under `env/`. Those files are no longer tracked. Removing them from git history with `git filter-repo` is left as an option for the owner and has not been done.
