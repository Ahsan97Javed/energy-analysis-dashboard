# Release check

This file records the local release check. It does not create the v2.0.0 tag.

## Local fresh clone

A fresh clone of the documentation branch was installed with Python 3.11, `requirements-dev.txt`, `ruff check .` and `pytest`. All 17 tests passed. The app loaded with 108 countries.

## Headline numbers for 2022

These values come from the dashboard data layer and match the Energy Institute Statistical Review of World Energy 2023 workbook:

| Figure | Dashboard | 2023 workbook |
| --- | --- | --- |
| World CO2 emissions from energy | 34374.085 million tonnes | 34374.085 million tonnes |
| Germany renewable share | 21.258 percent | hydro 0.164 EJ, renewables 2.450 EJ, primary 12.299 EJ |
| India primary energy | 36.444 EJ | 36.444 EJ |

Germany renewable share uses `(hydro_ej + renewables_ej) / primary_ej * 100`.

## Left for the owner

- Merge the stacked pull requests in order, from Phase 1 into main through Phase 8.
- Create the v2.0.0 tag only after that merge and after CI is green on main.
- Optionally clean the old virtual-environment blobs out of git history with `git filter-repo`. That rewrite was not done.
- Ask someone other than the author to clone, install, run the tests, open the app, and compare the three headline numbers above with a published source.
- Streamlit Community Cloud deploy was skipped.
- Update CV wording from 140 countries to 108 countries, or 108 countries and 32 regional groupings. Mention the forecasting result only with the persistence comparison: the random forest MAE is 0.587 EJ and persistence MAE is 0.228 EJ, so the forest does not beat the baseline.
