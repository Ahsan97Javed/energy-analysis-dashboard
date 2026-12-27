# Release check

This note records the Phase 8 verification. The `v2.0.0` tag has not been created. Streamlit Community Cloud deploy was skipped. Both wait for the owner.

## Headline numbers for 2022

Dashboard values were compared with the Energy Institute Statistical Review of World Energy 2023, 72nd edition:

https://www.energyinst.org/__data/assets/pdf_file/0004/1055542/EI_Stat_Review_PDF_single_3.pdf

| Figure | Dashboard | Published source |
| --- | --- | --- |
| World CO2 emissions from energy, 2022 | 34374.09 million tonnes, from Total World `co2_mt` | 34374.1 million tonnes, CO2 table, Total World |
| Germany renewable share, 2022 | 21.26% | Fuel table: hydro 0.16 EJ, renewables 2.45 EJ, primary energy 12.30 EJ. Those rounded published figures give (0.16 + 2.45) / 12.30 = 21.22%. The dashboard uses the unrounded panel values: hydro 0.164 EJ, renewables 2.450 EJ, primary 12.299 EJ |
| India primary energy, 2022 | 36.444 EJ | 36.44 EJ, primary energy consumption table |

Current Our World in Data renewable-share series use the later Statistical Review 2026 edition and a different primary-energy method, so those 2022 figures are not comparable with this 2023 panel.

## What still needs an independent check

The plan asks for a last check by someone other than the author: clone fresh, install, run the tests, open the app, and compare the three headline numbers above. That independent check has not been done here.

## Owner steps

1. Review and merge the stacked pull requests in order, Phase 1 through Phase 8.
2. After `main` has the full rewrite and CI is green, create the `v2.0.0` tag if you want it.
3. Optional: remove the old virtualenv blobs from git history with `git filter-repo`. This was not done.
4. Optional: deploy to Streamlit Community Cloud and add the link to the README.
5. Ask someone else to repeat the fresh-clone check and the three headline comparisons.
6. Update CV wording from "140 countries" to "108 countries" or "108 countries and 32 regional groupings". Mention the forecasting MAE only with the persistence comparison: hold-out MAE 0.214 EJ versus persistence 0.228 EJ.
