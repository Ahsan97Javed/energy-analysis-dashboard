"""Forecasting and classification tests."""

from __future__ import annotations

import pandas as pd

from energy_dashboard.models import (
    assert_features_use_past_only,
    build_classification_frame,
    build_forecast_frame,
    time_split_classification,
    time_split_forecast,
)


def test_time_split_no_leakage(panel):
    forecast_train, forecast_test = time_split_forecast(build_forecast_frame(panel["countries"]))
    assert forecast_train["target_year"].max() < forecast_test["target_year"].min()
    class_train, class_test = time_split_classification(build_classification_frame(panel["countries"]))
    assert class_train["target_year"].max() < class_test["target_year"].min()


def test_lag_features_use_past_only(panel):
    forecast = build_forecast_frame(panel["countries"]).dropna(subset=["target_year"])
    assert_features_use_past_only(forecast)
    sample = forecast.loc[forecast["Country"] == "Germany"].sort_values("origin_year")
    row = sample.loc[sample["origin_year"] == 2010].iloc[0]
    germany = panel["countries"].loc[panel["countries"]["Country"] == "Germany"]
    primary_2010 = float(germany.loc[germany["Year"] == 2010, "primary_ej"].iloc[0])
    primary_2009 = float(germany.loc[germany["Year"] == 2009, "primary_ej"].iloc[0])
    primary_2011 = float(germany.loc[germany["Year"] == 2011, "primary_ej"].iloc[0])
    assert row["primary_lag1"] == primary_2010
    assert row["primary_lag2"] == primary_2009
    assert row["target_primary"] == primary_2011
    assert row["target_year"] == 2011


def test_baselines_present(repo_root):
    scores = pd.read_csv(repo_root / "reports" / "forecast_results.csv")
    models = set(scores["model"])
    assert "persistence" in models
    assert "linear_trend" in models
