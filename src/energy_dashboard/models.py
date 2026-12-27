"""Time-aware forecasting and classification models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    mean_absolute_error,
    roc_auc_score,
)

from energy_dashboard.config import (
    RANDOM_STATE,
    TEST_END_YEAR,
    TEST_START_YEAR,
    TRAIN_END_YEAR,
)
from energy_dashboard.data import prepare_for_modelling

FORECAST_FEATURES = (
    "primary_lag1",
    "primary_lag2",
    "pop_growth_lag1",
    "fossil_share_lag1",
    "renewable_share_lag1",
)

CLASS_FEATURES = (
    "renewable_share_lag1",
    "renewable_share_change_lag1",
    "fossil_share_lag1",
    "pop_growth_lag1",
    "primary_lag1",
)


def _safe_share(numer: pd.Series, denom: pd.Series) -> pd.Series:
    return numer / denom.where(denom != 0)


def build_forecast_frame(countries: pd.DataFrame) -> pd.DataFrame:
    """Build next-year primary-energy targets from information up to year t."""
    frame = prepare_for_modelling(countries).sort_values(["Country", "Year"]).copy()
    grouped = frame.groupby("Country", sort=False)
    frame["primary_lag1"] = grouped["primary_ej"].shift(1)
    frame["primary_lag2"] = grouped["primary_ej"].shift(2)
    frame["pop_lag1"] = grouped["pop"].shift(1)
    frame["pop_lag2"] = grouped["pop"].shift(2)
    frame["pop_growth_lag1"] = (frame["pop_lag1"] - frame["pop_lag2"]) / frame["pop_lag2"]
    fossil_lag1 = (
        grouped["oilcons_ej"].shift(1)
        + grouped["gascons_ej"].shift(1)
        + grouped["coalcons_ej"].shift(1)
    )
    frame["fossil_share_lag1"] = _safe_share(fossil_lag1, frame["primary_lag1"])
    renewable_lag1 = grouped["hydro_ej"].shift(1) + grouped["renewables_ej"].shift(1)
    frame["renewable_share_lag1"] = _safe_share(renewable_lag1, frame["primary_lag1"])
    frame["target_year"] = frame["Year"]
    frame["feature_year"] = frame["Year"] - 1
    needed = list(FORECAST_FEATURES) + ["primary_ej", "Country", "target_year", "feature_year"]
    return frame.dropna(subset=needed).reset_index(drop=True)


def build_classification_frame(countries: pd.DataFrame) -> pd.DataFrame:
    """Predict whether renewable share rises next year from information up to year t."""
    frame = prepare_for_modelling(countries).sort_values(["Country", "Year"]).copy()
    share = _safe_share(frame["hydro_ej"] + frame["renewables_ej"], frame["primary_ej"])
    frame["renewable_share"] = share
    grouped = frame.groupby("Country", sort=False)
    frame["renewable_share_lag1"] = frame["renewable_share"]
    frame["renewable_share_change_lag1"] = (
        frame["renewable_share"] - grouped["renewable_share"].shift(1)
    )
    frame["primary_lag1"] = frame["primary_ej"]
    frame["pop_growth_lag1"] = (frame["pop"] - grouped["pop"].shift(1)) / grouped["pop"].shift(1)
    fossil = frame["oilcons_ej"] + frame["gascons_ej"] + frame["coalcons_ej"]
    frame["fossil_share_lag1"] = _safe_share(fossil, frame["primary_ej"])
    next_share = grouped["renewable_share"].shift(-1)
    frame["target"] = (next_share > frame["renewable_share"]).astype("float")
    frame.loc[next_share.isna() | frame["renewable_share"].isna(), "target"] = np.nan
    frame["target_year"] = frame["Year"] + 1
    frame["feature_year"] = frame["Year"]
    needed = list(CLASS_FEATURES) + ["target", "Country", "target_year", "feature_year"]
    out = frame.dropna(subset=needed).reset_index(drop=True)
    out["target"] = out["target"].astype(int)
    return out


def assert_no_time_leakage(train_years: pd.Series, test_years: pd.Series) -> None:
    if train_years.empty or test_years.empty:
        raise ValueError("Train and test sets must both be non-empty")
    if int(train_years.max()) >= int(test_years.min()):
        raise AssertionError(
            f"Time leakage: max train year {int(train_years.max())} "
            f"is not before min test year {int(test_years.min())}"
        )


def time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame.loc[frame["target_year"] <= TRAIN_END_YEAR].copy()
    test = frame.loc[
        (frame["target_year"] >= TEST_START_YEAR) & (frame["target_year"] <= TEST_END_YEAR)
    ].copy()
    assert_no_time_leakage(train["target_year"], test["target_year"])
    return train, test


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _forecast_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": mape(y_true, y_pred),
    }


def persistence_forecast(test: pd.DataFrame) -> np.ndarray:
    return test["primary_lag1"].to_numpy()


def linear_trend_forecast(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    preds = []
    for _, row in test.iterrows():
        hist = train.loc[train["Country"] == row["Country"], ["target_year", "primary_ej"]]
        if len(hist) < 2:
            preds.append(row["primary_lag1"])
            continue
        slope, intercept = np.polyfit(hist["target_year"], hist["primary_ej"], 1)
        preds.append(slope * row["target_year"] + intercept)
    return np.asarray(preds, dtype=float)


def fit_pooled_forecaster(train: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
        n_jobs=1,
    )
    model.fit(train.loc[:, list(FORECAST_FEATURES)], train["primary_ej"])
    return model


def fit_country_forecaster(train: pd.DataFrame, country: str) -> RandomForestRegressor | None:
    subset = train.loc[train["Country"] == country]
    if len(subset) < 8:
        return None
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
        n_jobs=1,
    )
    model.fit(subset.loc[:, list(FORECAST_FEATURES)], subset["primary_ej"])
    return model


def rolling_origin_forecast(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in range(TEST_START_YEAR, TEST_END_YEAR + 1):
        train = frame.loc[frame["target_year"] < year]
        test = frame.loc[frame["target_year"] == year]
        if train.empty or test.empty:
            continue
        assert_no_time_leakage(train["target_year"], test["target_year"])
        model = fit_pooled_forecaster(train)
        pooled_pred = model.predict(test.loc[:, list(FORECAST_FEATURES)])
        persist_pred = persistence_forecast(test)
        trend_pred = linear_trend_forecast(train, test)
        for name, pred in (
            ("pooled_random_forest", pooled_pred),
            ("persistence", persist_pred),
            ("linear_trend", trend_pred),
        ):
            metrics = _forecast_metrics(test["primary_ej"], pred)
            rows.append(
                {
                    "task": "forecast",
                    "model": name,
                    "scope": "pooled",
                    "evaluation": "rolling_origin",
                    "target_year": year,
                    "n_test": int(len(test)),
                    "mae": metrics["mae"],
                    "mape": metrics["mape"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_forecast(
    countries: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, RandomForestRegressor]:
    frame = build_forecast_frame(countries)
    train, test = time_split(frame)
    model = fit_pooled_forecaster(train)
    pooled_pred = model.predict(test.loc[:, list(FORECAST_FEATURES)])
    persist_pred = persistence_forecast(test)
    trend_pred = linear_trend_forecast(train, test)

    holdout_rows = []
    for name, pred in (
        ("pooled_random_forest", pooled_pred),
        ("persistence", persist_pred),
        ("linear_trend", trend_pred),
    ):
        metrics = _forecast_metrics(test["primary_ej"], pred)
        holdout_rows.append(
            {
                "task": "forecast",
                "model": name,
                "scope": "pooled",
                "evaluation": "holdout_2013_2022",
                "target_year": "2013-2022",
                "n_test": int(len(test)),
                "mae": metrics["mae"],
                "mape": metrics["mape"],
            }
        )

    # Per-country holdout, averaged across countries with enough history.
    country_maes = {"random_forest": [], "persistence": [], "linear_trend": []}
    for country, test_country in test.groupby("Country"):
        train_country = train.loc[train["Country"] == country]
        model_c = fit_country_forecaster(train, country)
        if model_c is None or test_country.empty:
            continue
        pred_c = model_c.predict(test_country.loc[:, list(FORECAST_FEATURES)])
        country_maes["random_forest"].append(
            mean_absolute_error(test_country["primary_ej"], pred_c)
        )
        country_maes["persistence"].append(
            mean_absolute_error(test_country["primary_ej"], persistence_forecast(test_country))
        )
        country_maes["linear_trend"].append(
            mean_absolute_error(
                test_country["primary_ej"],
                linear_trend_forecast(train_country, test_country),
            )
        )
    for name, values in country_maes.items():
        if values:
            holdout_rows.append(
                {
                    "task": "forecast",
                    "model": name,
                    "scope": "per_country_mean",
                    "evaluation": "holdout_2013_2022",
                    "target_year": "2013-2022",
                    "n_test": int(len(values)),
                    "mae": float(np.mean(values)),
                    "mape": float("nan"),
                }
            )

    rolling = rolling_origin_forecast(frame)
    if not rolling.empty:
        summary = (
            rolling.groupby(
                ["task", "model", "scope", "evaluation"], as_index=False
            )[["mae", "mape"]]
            .mean()
        )
        summary["target_year"] = "2013-2022"
        summary["n_test"] = int(rolling["n_test"].mean())
        holdout_rows.extend(summary.to_dict(orient="records"))

    results = pd.DataFrame(holdout_rows)
    predictions = test[["Country", "target_year", "primary_ej", "primary_lag1"]].copy()
    predictions["pooled_random_forest"] = pooled_pred
    predictions["persistence"] = persist_pred
    predictions["linear_trend"] = trend_pred
    return results, predictions, model


def majority_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    majority = int(train["target"].mode().iloc[0])
    return np.full(len(test), majority)


def same_direction_baseline(test: pd.DataFrame) -> np.ndarray:
    return (test["renewable_share_change_lag1"] > 0).astype(int).to_numpy()


def evaluate_classification(countries: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = build_classification_frame(countries)
    train, test = time_split(frame)
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
        n_jobs=1,
    )
    model.fit(train.loc[:, list(CLASS_FEATURES)], train["target"])
    proba = model.predict_proba(test.loc[:, list(CLASS_FEATURES)])[:, 1]
    pred = (proba >= 0.5).astype(int)
    majority = majority_baseline(train, test)
    same_dir = same_direction_baseline(test)

    def _row(name, y_pred, y_score=None):
        auc = float("nan")
        if y_score is not None and test["target"].nunique() == 2:
            auc = float(roc_auc_score(test["target"], y_score))
        return {
            "task": "classification",
            "model": name,
            "scope": "pooled",
            "evaluation": "holdout_2013_2022",
            "target_year": "2013-2022",
            "n_test": int(len(test)),
            "balanced_accuracy": float(balanced_accuracy_score(test["target"], y_pred)),
            "roc_auc": auc,
            "positive_rate": float(test["target"].mean()),
        }

    results = pd.DataFrame(
        [
            _row("random_forest", pred, proba),
            _row("majority_class", majority, majority.astype(float)),
            _row("same_direction_as_last_year", same_dir, same_dir.astype(float)),
        ]
    )
    predictions = test[["Country", "target_year", "target"]].copy()
    predictions["random_forest"] = pred
    predictions["random_forest_proba"] = proba
    return results, predictions


def permutation_importance_table(
    model, test: pd.DataFrame, features: tuple[str, ...], target: str
) -> pd.DataFrame:
    result = permutation_importance(
        model,
        test.loc[:, list(features)],
        test[target],
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(features),
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def country_forecast_chart_frame(predictions: pd.DataFrame, country: str) -> pd.DataFrame:
    frame = predictions.loc[predictions["Country"] == country].sort_values("target_year")
    return frame
