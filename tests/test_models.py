from energy_dashboard.models import (
    build_classification_frame,
    build_forecast_frame,
    evaluate_classification,
    evaluate_forecast,
    time_split,
)


def test_time_split_no_leakage(countries):
    train, test = time_split(build_forecast_frame(countries))
    assert train["target_year"].max() < test["target_year"].min()
    train_c, test_c = time_split(build_classification_frame(countries))
    assert train_c["target_year"].max() < test_c["target_year"].min()


def test_lag_features_use_past_only(countries):
    forecast = build_forecast_frame(countries)
    assert (forecast["feature_year"] < forecast["target_year"]).all()
    classified = build_classification_frame(countries)
    assert (classified["feature_year"] < classified["target_year"]).all()


def test_baselines_present(countries):
    forecast, _, _ = evaluate_forecast(countries)
    models = set(forecast["model"])
    assert "persistence" in models
    assert "linear_trend" in models
    classified, _ = evaluate_classification(countries)
    class_models = set(classified["model"])
    assert "majority_class" in class_models
    assert "same_direction_as_last_year" in class_models
