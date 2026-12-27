# Findings

This note records faults in the original single-script dashboard and the numbers before and after each fix.

## 1. Regional aggregates treated as countries

What was wrong: the Country column mixes 108 countries with 32 aggregates, including Total World, Total Europe, Other Europe and Rest of World.

How it showed up: the country selector offered Total World. Global sums, rankings and pie charts added aggregates on top of countries.

Fix: `split_entities()` keeps aggregates separate. The selector lists only the 108 countries.

Before: 140 selector entries. Top 10 energy consumers in 2022 started with Total World 604.04 EJ, Total Non-OECD 369.62 EJ and Total Asia Pacific 277.60 EJ.

After: 108 selector entries, none starting with Total, Other or Rest. Top consumers are individual countries such as China 159.39 EJ and US 95.91 EJ.

## 2. Global median imputation across countries and years

What was wrong: every numeric NaN was filled with the median across all rows, including aggregates and all years. Region, SubRegion and Country were filled with the mode.

How it showed up: missing country values were replaced with a global typical value, and a missing region could be assigned the most common region.

Fix: plots keep NaN. Modelling uses forward fill within each country only. Categorical columns are not mode-filled.

Before: after cleaning, numeric columns had no missing values. `coalprod_ej` was dropped entirely.

After: missing shares remain, for example about 20% for `pop` and `primary_ej` and about 70% for `coalprod_ej`. A test checks that one country's gap is not filled from another country.

## 3. CO2 intensity mislabelled and summed as emissions

What was wrong: `co2_combust_per_ej` was labelled tonnes per exajoule and summed as if it were total emissions. The factor is a million times larger than that label.

How it showed up: Germany 2022 has `co2_combust_per_ej` = 51.62 and `primary_ej` = 12.30. Their product is about 635, which matches Germany's published 2022 CO2 from energy.

Fix: label the intensity as million tonnes of CO2 per exajoule. Derive `co2_mt = co2_combust_per_ej * primary_ej`.

Before: Global Key Metrics reported Total CO2 Emissions (Tonnes) as 432945.04, the sum of the intensity over every row and year.

After: World CO2 for 2022 is 34374.09 million tonnes from the Total World row. The 2023 Statistical Review workbook reports Total World 2022 as 34374.085 million tonnes. Germany 2022 derived `co2_mt` is 634.88, matching the workbook value 634.878. India 2022 is 2595.85. US 2022 is 4825.78.

## 4. Energy mix missing nuclear, hydro and other renewables

What was wrong: pie charts used oil, gas, coal and `ren_power_ej`. Renewable share used `ren_power_ej / primary_ej`, which leaves hydro out.

How it showed up: nuclear, hydro and non-power renewables were missing, so the displayed shares were inflated.

Fix: `energy_mix()` uses oil, gas, coal, nuclear, hydro and renewables. Those six components add up to `primary_ej` on complete rows, with a maximum absolute difference of about 1.4e-7. Renewable share is `(hydro_ej + renewables_ej) / primary_ej * 100`.

Before: Germany 2022 renewable share used `ren_power_ej / primary_ej` = 2.325 / 12.299 = 18.91%.

After: Germany 2022 renewable share is (0.164 + 2.450) / 12.299 = 21.26%. The 2023 workbook gives the same hydro, renewables and primary values.

## 5. Temporal leakage from the random split in the regression

What was wrong: a per-country random forest predicted `primary_ej` from `pop`, `ren_power_ej` and `co2_combust_per_ej` with a random 80/20 split over years. Training years could be later than test years. No baseline was reported.

How it showed up: Germany random-split MAE was 0.392 EJ and R-squared was 0.85. India MAE was 0.339 EJ and R-squared was 0.998.

Fix: forecast next year's `primary_ej` from lagged features. Train on target years up to 2012 and test on 2013 to 2022. Report persistence and linear-trend baselines.

Before: Germany MAE 0.392 EJ on a random split.

After, holdout 2013 to 2022, pooled:
- persistence MAE 0.228 EJ
- pooled random forest MAE 0.587 EJ
- linear trend MAE 1.257 EJ

The random forest does not beat persistence.

## 6. Circular classification target

What was wrong: `high_renewable` was 1 when `ren_power_ej` was above that country's median. Population and energy use also trend upward, so the label was close to "is this a later year".

How it showed up: Germany and India random-split accuracy and ROC AUC were both 1.00.

Fix: predict whether renewable share rises next year from features at the current year and earlier, with a time split.

Before: Germany accuracy 1.00, AUC 1.00.

After, holdout 2013 to 2022:
- random forest balanced accuracy 0.554, ROC AUC 0.562
- majority class balanced accuracy 0.500
- same direction as last year balanced accuracy 0.488
- test positive rate 0.662

## 7. Mislabelled and misnamed metrics

What was wrong:
- Fossil versus renewable charts plotted `coalcons_ej` as fossil fuel consumption.
- The CO2 scatter used intensity on the y axis and labelled it as emissions.
- Total Global Population used `pop.max()`.
- Renewable and fossil totals summed every row and year.
- "Most Energy Efficient Countries" used summed energy over summed population.
- "Top 10 Population Controllers" used a mean of yearly fractional changes and labelled the column as a percent.

Fix: plot oil plus gas plus coal as fossil consumption. Plot `co2_mt` against fossil EJ. Use Total World for world metrics in the selected year. Rank countries only. Rename the energy-per-person table. Use a compound annual population growth rate in percent.

Before: Total Global Population was 7974.90, which happened to be Total World because that row was present. Total Renewable Energy Production was 1484.44 EJ, the sum of `ren_power_ej` over all rows and years. Worst emitters ranked South Africa, Poland and China by summed intensity.

After, 2022: World population 7974.90 million. World fossil consumption 494.05 EJ. World renewable energy including hydro 85.86 EJ. Top CO2 emitters are China 10550.25, US 4825.78 and India 2595.85 million tonnes.

## 8. Layout bugs

What was wrong: the country energy-mix pie sat outside Tab 2. The four ranking blocks sat outside Tab 5, so they rendered under every tab. Tab 1 and Tab 2 wrote new columns into a filtered slice.

How it showed up: mix and ranking widgets appeared below unrelated tabs. Pandas raised SettingWithCopyWarning.

Fix: move those widgets into their tabs, copy frames before assignment, and rebuild the app as `app.py` plus package modules.

Before: ranking tables rendered on every tab.

After: ranking tables appear only on Global Data. Browser checks for Germany, India, Brazil, Nigeria and Norway found no Streamlit exception boxes.
