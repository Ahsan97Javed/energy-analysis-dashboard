import pandas as pd

from energy_dashboard.data import (
    MIX_COLUMNS,
    country_list,
    energy_mix,
    is_aggregate_name,
    load_raw,
    prepare_for_modelling,
    renewable_share,
)


def test_country_list_excludes_aggregates(countries):
    names = country_list(countries)
    assert len(names) == 108
    assert all(not name.startswith("Total") for name in names)
    assert all(not name.startswith("Other") for name in names)
    assert all(not name.startswith("Rest of") for name in names)


def test_no_duplicate_country_year(frames):
    raw = frames[0]
    assert not raw.duplicated(["Country", "Year"]).any()


def test_energy_mix_sums_to_primary(countries):
    complete = countries.dropna(subset=list(MIX_COLUMNS) + ["primary_ej"])
    mix_sum = energy_mix(complete).sum(axis=1)
    assert (mix_sum - complete["primary_ej"]).abs().max() <= 1e-6


def test_renewable_share_in_range(countries):
    share = renewable_share(countries).dropna()
    assert share.min() >= 0
    assert share.max() <= 100


def test_co2_mt_derivation(countries):
    row = countries.loc[(countries["Country"] == "Germany") & (countries["Year"] == 2022)].iloc[0]
    expected = 634.9
    assert abs(row["co2_mt"] - expected) / expected <= 0.01


def test_no_cross_country_imputation():
    frame = pd.DataFrame(
        {
            "Country": ["A", "A", "B", "B"],
            "Year": [2000, 2001, 2000, 2001],
            "primary_ej": [1.0, None, 100.0, 110.0],
            "Region": ["R1", "R1", "R2", None],
        }
    )
    filled = prepare_for_modelling(frame)
    a_2001 = filled.loc[(filled["Country"] == "A") & (filled["Year"] == 2001), "primary_ej"].iloc[0]
    assert a_2001 == 1.0
    b_region = filled.loc[(filled["Country"] == "B") & (filled["Year"] == 2001), "Region"].iloc[0]
    assert pd.isna(b_region)


def test_load_raw_year_is_int():
    raw = load_raw()
    assert pd.api.types.is_integer_dtype(raw["Year"])


def test_aggregate_rule():
    assert is_aggregate_name("Total World")
    assert is_aggregate_name("Other Europe")
    assert is_aggregate_name("Rest of World")
    assert not is_aggregate_name("Germany")
