from energy_dashboard.metrics import (
    latest_year,
    population_cagr,
    top_co2_emitters,
    world_metrics,
    year_slice,
)


def test_global_metrics_single_year(countries, aggregates):
    year = latest_year(countries)
    world = world_metrics(aggregates, year)
    assert world["year"] == year
    emitters = top_co2_emitters(countries, year)
    sliced = year_slice(countries, year)
    assert set(emitters["Country"]).issubset(set(sliced["Country"]))
    assert emitters["co2_mt"].notna().all()


def test_population_growth_is_percent(countries):
    year = latest_year(countries)
    growth = population_cagr(countries, year - 10, year)
    # Compound annual rates for countries are well below 20 percent in this panel.
    assert growth["pop_cagr"].abs().max() < 20
    assert growth["pop_cagr"].abs().max() > 0.01
