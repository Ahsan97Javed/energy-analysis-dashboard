"""Data-layer tests."""

from __future__ import annotations

import pandas as pd

from energy_dashboard.data import (
    MIX_COMPONENTS,
    country_list,
    energy_mix,
    load_raw,
    prepare_model_frame,
    prepare_plot_frame,
    split_entities,
)


def test_country_list_excludes_aggregates(panel):
    names = country_list(panel["countries"])
    assert len(names) == 108
    assert not any(name.startswith("Total") or name.startswith("Other") or name.startswith("Rest of") for name in names)


def test_no_duplicate_country_year(panel):
    raw = panel["raw"]
    assert raw.duplicated(["Country", "Year"]).sum() == 0


def test_energy_mix_sums_to_primary(panel):
    countries = panel["countries"]
    complete = countries.dropna(subset=MIX_COMPONENTS + ["primary_ej"])
    diff = (energy_mix(complete).sum(axis=1) - complete["primary_ej"]).abs()
    assert (diff <= 1e-6).all()


def test_renewable_share_in_range(panel):
    share = panel["countries"]["renewable_share"].dropna()
    assert share.between(0, 100).all()


def test_co2_mt_derivation(panel):
    germany = panel["countries"]
    row = germany.loc[(germany["Country"] == "Germany") & (germany["Year"] == 2022)].iloc[0]
    assert abs(row["co2_mt"] - 635) / 635 < 0.01


def test_no_cross_country_imputation(panel):
    raw_countries, _ = split_entities(load_raw())
    filled = prepare_model_frame(raw_countries, policy="ffill_within_country")
    merged = raw_countries.merge(filled, on=["Country", "Year"], suffixes=("_raw", "_filled"))
    for column in ["primary_ej", "pop", "co2_combust_per_ej"]:
        changed = merged.loc[merged[f"{column}_raw"].isna() & merged[f"{column}_filled"].notna()]
        for _, row in changed.iterrows():
            past = raw_countries.loc[
                (raw_countries["Country"] == row["Country"])
                & (raw_countries["Year"] < row["Year"])
                & raw_countries[column].notna(),
                column,
            ]
            assert not past.empty
            assert past.iloc[-1] == row[f"{column}_filled"]


def test_plot_frame_keeps_missing_values(panel):
    raw_countries, _ = split_entities(panel["raw"])
    plot = prepare_plot_frame(raw_countries)
    assert plot["primary_ej"].isna().sum() == raw_countries["primary_ej"].isna().sum()


def test_year_is_integer(panel):
    assert pd.api.types.is_integer_dtype(panel["raw"]["Year"])
