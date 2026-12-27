# Findings

Each section records a fault in the original dashboard, how it showed up, the fix, and before and after numbers.

## 1. Regional aggregates treated as countries

What was wrong: the `Country` column mixes 108 countries with 32 aggregates (18 names starting with `Total`, 13 starting with `Other`, and `Rest of World`). The selector offered all 140 names. Global sums, rankings, and pie charts added world and regional totals on top of countries.

How it showed up: the original top-10 energy consumers for 2022 were Total World (604.04 EJ), Total Non-OECD, Total Asia Pacific, Total OECD, China, Total North America, US, Total Europe, Total EU, and Total Middle East. Only three of those ten rows were countries.

What changed: `split_entities()` separates aggregates. The selector lists 108 countries. Aggregates are in a separate Regions selector. World figures use `Total World` and are labelled World.

Before: 140 selector entries. After: 108 country entries, none starting with Total, Other, or Rest.

## 2. Global median imputation across countries and years

What was wrong: every numeric NaN was filled with the median across all rows, including aggregates and all years. `Region`, `SubRegion`, and `Country` were filled with the mode. Missing share ranges from about 20% (`pop`, `primary_ej`) to about 70% (`coalprod_ej`). The mode of `Region` is Europe, and all 32 aggregates have missing Region.

How it showed up: after the original fill, the sum of `co2_combust_per_ej` across all rows rose from 344757 to 432945. Countries with missing Region could be assigned to Europe.

What changed: plots keep NaN. Modelling forward-fills within each country from past years only. Categorical columns are not filled with the mode. The policy is `MODEL_MISSING_POLICY = "ffill_within_country"`.

Before: global median fill. After: no fill across countries. A test checks that a filled value, when present, comes from the same country's earlier years.

## 3. CO2 intensity mislabelled and summed as emissions

What was wrong: `co2_combust_per_ej` was labelled "Tonnes per Exajoule" and summed as if it were total emissions. The glossary calls it carbon intensity, "CO2 per exajoules". Multiplying by `primary_ej` recovers million tonnes of CO2.

How it showed up: the original "Total CO2 Emissions (Tonnes)" summed intensity over every row and year and displayed 432945 after median fill. The original "Top 10 Worst CO2 Emitters" ranked by summed intensity: South Africa 5125, Poland 4787, China 4657. That ranking is not an emissions ranking.

What changed: charts use `co2_mt = co2_combust_per_ej * primary_ej`. World CO2 comes from Total World. Country rankings use selected-year `co2_mt`.

Published 2023 Review checks:

| Entity | Published 2022 CO2 from energy | Derived co2_mt |
| --- | --- | --- |
| Germany | 634.9 Mt | 634.88 Mt |
| India | 2595.8 Mt | 2595.85 Mt |
| US | 4825.8 Mt | 4825.78 Mt |
| China | 10550.2 Mt | 10550.25 Mt |
| Total World | 34374.1 Mt | 34374.09 Mt |

After the fix, 2022 country emitters are China 10550 Mt, US 4826 Mt, India 2596 Mt.

## 4. Energy mix missing nuclear, hydro, and other renewables

What was wrong: pies used oil, gas, coal, and `ren_power_ej`. Nuclear, hydro, and the rest of renewables were left out, so the remaining shares were inflated. Renewable share used `ren_power_ej / primary_ej`, which leaves hydro out. For every complete country-year, `primary_ej` equals oil + gas + coal + nuclear + hydro + renewables.

How it showed up: Germany 2022 renewable share in the original app was `ren_power_ej / primary_ej` = 18.91%. Including hydro and other renewables gives 21.26%.

What changed: `energy_mix()` returns the six components. Renewable share is `(hydro_ej + renewables_ej) / primary_ej * 100`.

Before: four-slice pie and hydro-excluding share. After: six-component mix. Germany 2022 share 21.26%. From the 2023 Review fuel table, Germany 2022 hydro 0.16 EJ, renewables 2.45 EJ, primary energy 12.30 EJ, which is about 21.2% after rounding.

## 5. Temporal leakage from the random split in the regression

What was wrong: a per-country Random Forest predicted `primary_ej` from `pop`, `ren_power_ej`, and `co2_combust_per_ej` with a random 80/20 split over years. The model could train on later years than the ones it was tested on. No baseline was shown.

How it showed up: for Germany the original random split reported MSE 0.257, R-squared 0.845, MAE 0.392. Those scores describe interpolation across a trending series, not a forecast.

What changed: the task is next-year forecasting from lagged features. Train target years end in 2012. Test target years are 2013 to 2022. Persistence and a linear trend are reported. Code and tests assert that the maximum training year is before the minimum test year.

After, hold-out 2013 to 2022, 785 rows:

| Model | MAE (EJ) | MAPE (%) |
| --- | --- | --- |
| persistence | 0.228 | 4.23 |
| linear_trend | 1.102 | 16.05 |
| random_forest_pooled | 0.214 | 5.01 |

The pooled forest beats persistence on MAE (0.214 vs 0.228). MAPE is slightly higher than persistence (5.01 vs 4.23).

## 6. Circular classification target

What was wrong: `high_renewable` was 1 when `ren_power_ej` exceeded that country's median. Renewables mostly grow over time, so the label was close to "is this a later year". Population and energy use also trend upward, so accuracy and ROC AUC were inflated. The split was random.

How it showed up: for Germany the original classifier reported accuracy 1.00 and ROC AUC 1.00, with a 29/29 class split.

What changed: the target is whether renewable share rises next year, using features from year t and earlier, with the same time split. Baselines are majority class and same direction as last year.

After, hold-out 2013 to 2022, test positive rate 59.2%:

| Model | Balanced accuracy | ROC AUC |
| --- | --- | --- |
| majority_class | 0.500 | 0.500 |
| same_direction_as_last_year | 0.556 | 0.556 |
| logistic_regression | 0.549 | 0.573 |
| random_forest | 0.575 | 0.627 |

## 7. Mislabelled and misnamed metrics

What was wrong:

- "Fossil Fuel Consumption" plotted `coalcons_ej` only.
- "Most Energy Efficient Countries" used summed `primary_ej` / summed `pop`. That is not efficiency, it mixed years, and it included aggregates. Efficiency would need GDP, which this dataset does not have.
- "Top 10 Population Controllers" used loaded wording, labelled a fraction as %, and averaged yearly changes.
- The CO2 scatter used intensity on the y axis and labelled it as emissions.
- "Total Global Population" used `pop.max()`, which happened to be Total World 2022 (7974.9 million) but is not a defined world total for a chosen year.
- Renewable and fossil key metrics summed every row and every year.

What changed: fossil is oil + gas + coal. The ranking is "Lowest energy use per person" using selected-year `primary_ej_pc`. Population growth is a compound annual rate over a chosen window, times 100. The scatter uses `co2_mt` against fossil EJ. World population, CO2, fossil use, and renewable use are selected-year Total World values.

Before population table: mean of yearly fractional changes, labelled as %. After: CAGR in percent. For 2012 to 2022 the slowest country is Ukraine at -1.33% per year.

## 8. Layout bugs

What was wrong: the country energy-mix pie (`with cols[1]:` around the old line 141) sat outside `with tab2:`, so it rendered below every tab. The four ranking blocks (`with col1:` to `with col4:`) sat outside `with tab5:`, so they rendered on every tab. Tab 1 and Tab 2 wrote new columns into a filtered slice and raised `SettingWithCopyWarning`. Unused imports and generated CSS class names were present.

What changed: those blocks now sit inside their tabs. Derived columns are written on copies. Unused imports were removed. Theme settings live in `.streamlit/config.toml`.

Before: mix pie and ranking tables appeared under every tab. After: each block stays on its own tab.
