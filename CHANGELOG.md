# Changelog

- Phase 1: removed committed virtualenvs, pinned dependencies, and moved data and images.
- Phase 2: added the data layer, split 108 countries from 32 aggregates, and documented units.
- Phase 3: fixed Global tab metrics so figures are for one year and countries only, unless labelled World.
- Phase 4: replaced leaking models with time-based forecasts, baselines, and a non-circular classifier.
- Phase 5: split the app into `app.py` and package modules, and fixed layout bugs.
- Phase 6: added pytest coverage and GitHub Actions for ruff and pytest.
- Phase 7: added README, FINDINGS, and this changelog.
- Phase 8: recorded the release check against the 2023 Statistical Review. The v2.0.0 tag was not created.
