"""Forecasting and classification with time-based evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score

from energy_dashboard.config import RANDOM_STATE, TEST_END_YEAR, TEST_START_YEAR, TRAIN_END_YEAR
from energy_dashboard.data import prepare_model_frame

FORECAST_FEATURES = [
    "primary_lag1",
    "primary_lag2",
    "pop_growth",
    "fossil_share_lag1",
    "renewable_share_lag1",
    "country_train_mean_primary",
]

CLASS_FEATURES = [
    "renewable_share",
    "renewable_share_lag1",
    "share_change_lag1",
    "fossil_share",
    "pop_growth",
    "primary_ej",
]


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-9
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def build_forecast_frame(countries_df: pd.DataFrame) -> pd.DataFrame:
    """Build next-year primary energy targets from information available at year t."""
    frame = prepare_model_frame(countries_df)
    frame = frame.sort_values(["Country", "Year"]).copy()
    grouped = frame.groupby("Country", sort=False)
    frame["primary_lag1"] = grouped["primary_ej"].shift(0)
    frame["primary_lag2"] = grouped["primary_ej"].shift(1)
    frame["pop_growth"] = grouped["pop"].pct_change(fill_method=None)
    frame["fossil_share"] = frame["fossil_ej"] / frame["primary_ej"]
    frame["fossil_share_lag1"] = frame["fossil_share"]
    frame["renewable_share_lag1"] = frame["renewable_share"]
    frame["target_primary"] = grouped["primary_ej"].shift(-1)
    frame["target_year"] = grouped["Year"].shift(-1)
    frame["origin_year"] = frame["Year"]
    consecutive = frame["target_year"] == frame["origin_year"] + 1
    frame.loc[~consecutive, ["target_primary", "target_year"]] = pd.NA
    return frame


def assert_features_use_past_only(forecast_df: pd.DataFrame) -> None:
    """Features for origin year t must not use target-year values."""
    if forecast_df.empty:
        return
    if not (forecast_df["target_year"] == forecast_df["origin_year"] + 1).all():
        raise AssertionError("Forecast rows must target the next year only")
    if (forecast_df["origin_year"] >= forecast_df["target_year"]).any():
        raise AssertionError("A feature year is not strictly before the target year")


def time_split_forecast(forecast_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = forecast_df.dropna(subset=FORECAST_FEATURES[:-1] + ["target_primary", "target_year"]).copy()
    train = usable.loc[usable["target_year"] <= TRAIN_END_YEAR].copy()
    test = usable.loc[
        (usable["target_year"] >= TEST_START_YEAR) & (usable["target_year"] <= TEST_END_YEAR)
    ].copy()
    if train.empty or test.empty:
        raise ValueError("Time split produced an empty train or test set")
    if train["target_year"].max() >= test["target_year"].min():
        raise AssertionError("Test year is not strictly after every training year")
    return train, test


def _add_country_train_mean(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    means = train.groupby("Country")["target_primary"].mean()
    fallback = float(train["target_primary"].mean())
    train = train.copy()
    test = test.copy()
    train["country_train_mean_primary"] = train["Country"].map(means).fillna(fallback)
    test["country_train_mean_primary"] = test["Country"].map(means).fillna(fallback)
    return train, test


def persistence_predict(frame: pd.DataFrame) -> np.ndarray:
    """Next year equals this year."""
    return frame["primary_lag1"].to_numpy()


def linear_trend_predict(history: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Per-country linear trend fitted on years available before each target year."""
    preds = []
    for _, row in targets.iterrows():
        past = history.loc[
            (history["Country"] == row["Country"]) & (history["Year"] < row["target_year"]),
            ["Year", "primary_ej"],
        ].dropna()
        if len(past) < 2:
            preds.append(row["primary_lag1"])
            continue
        slope, intercept = np.polyfit(past["Year"].to_numpy(), past["primary_ej"].to_numpy(), 1)
        preds.append(intercept + slope * row["target_year"])
    return np.asarray(preds, dtype=float)


def _score_regression(name: str, split: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "task": "forecast_primary_ej",
        "model": name,
        "split": split,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": _safe_mape(y_true, y_pred),
        "n": int(len(y_true)),
    }


def evaluate_forecast(countries_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hold-out and rolling-origin evaluation for pooled forecasting."""
    forecast_df = build_forecast_frame(countries_df)
    assert_features_use_past_only(forecast_df.dropna(subset=["target_year"]))
    train, test = time_split_forecast(forecast_df)
    train, test = _add_country_train_mean(train, test)

    y_test = test["target_primary"].to_numpy()
    persistence = persistence_predict(test)
    trend = linear_trend_predict(countries_df, test)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        random_state=RANDOM_STATE,
        min_samples_leaf=3,
        n_jobs=1,
    )
    # Predict the year-ahead change, then add it back to this year's value.
    train_residual = train["target_primary"] - train["primary_lag1"]
    model.fit(train[FORECAST_FEATURES], train_residual)
    rf_pred = test["primary_lag1"].to_numpy() + model.predict(test[FORECAST_FEATURES])

    rows = [
        _score_regression("persistence", "holdout_2013_2022", y_test, persistence),
        _score_regression("linear_trend", "holdout_2013_2022", y_test, trend),
        _score_regression("random_forest_pooled", "holdout_2013_2022", y_test, rf_pred),
    ]

    rolling_rows = []
    for year in range(TEST_START_YEAR, TEST_END_YEAR + 1):
        roll_train = forecast_df.loc[forecast_df["target_year"] < year].dropna(
            subset=FORECAST_FEATURES[:-1] + ["target_primary"]
        )
        roll_test = forecast_df.loc[forecast_df["target_year"] == year].dropna(
            subset=FORECAST_FEATURES[:-1] + ["target_primary"]
        )
        if roll_train.empty or roll_test.empty:
            continue
        if roll_train["target_year"].max() >= roll_test["target_year"].min():
            raise AssertionError("Rolling split leaked a future year")
        roll_train, roll_test = _add_country_train_mean(roll_train, roll_test)
        roll_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            random_state=RANDOM_STATE,
            min_samples_leaf=3,
            n_jobs=1,
        )
        roll_residual = roll_train["target_primary"] - roll_train["primary_lag1"]
        roll_model.fit(roll_train[FORECAST_FEATURES], roll_residual)
        y_roll = roll_test["target_primary"].to_numpy()
        rolling_rows.append(_score_regression("persistence", f"rolling_{year}", y_roll, persistence_predict(roll_test)))
        rolling_rows.append(_score_regression("linear_trend", f"rolling_{year}", y_roll, linear_trend_predict(countries_df, roll_test)))
        rolling_rows.append(
            _score_regression(
                "random_forest_pooled",
                f"rolling_{year}",
                y_roll,
                roll_test["primary_lag1"].to_numpy() + roll_model.predict(roll_test[FORECAST_FEATURES]),
            )
        )

    rolling = pd.DataFrame(rolling_rows)
    if not rolling.empty:
        for model_name, group in rolling.groupby("model"):
            rows.append(
                {
                    "task": "forecast_primary_ej",
                    "model": model_name,
                    "split": "rolling_origin_mean",
                    "mae": float(group["mae"].mean()),
                    "mape": float(group["mape"].mean()),
                    "n": int(group["n"].sum()),
                }
            )

    predictions = test[["Country", "origin_year", "target_year", "target_primary", "primary_lag1"]].copy()
    predictions["persistence"] = persistence
    predictions["linear_trend"] = trend
    predictions["random_forest_pooled"] = rf_pred

    importance = permutation_importance(
        model,
        test[FORECAST_FEATURES],
        test["target_primary"] - test["primary_lag1"],
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    extras = {
        "model": model,
        "feature_names": FORECAST_FEATURES,
        "permutation_importance": pd.DataFrame(
            {
                "Feature": FORECAST_FEATURES,
                "Importance": importance.importances_mean,
            }
        ).sort_values("Importance", ascending=False),
        "train_max_year": int(train["target_year"].max()),
        "test_min_year": int(test["target_year"].min()),
    }
    return pd.DataFrame(rows), predictions, extras


def build_classification_frame(countries_df: pd.DataFrame) -> pd.DataFrame:
    """Predict whether renewable share rises next year from information at year t."""
    frame = prepare_model_frame(countries_df)
    frame = frame.sort_values(["Country", "Year"]).copy()
    grouped = frame.groupby("Country", sort=False)
    frame["renewable_share_lag1"] = grouped["renewable_share"].shift(1)
    frame["share_change"] = grouped["renewable_share"].diff()
    frame["share_change_lag1"] = grouped["share_change"].shift(1)
    frame["fossil_share"] = frame["fossil_ej"] / frame["primary_ej"]
    frame["pop_growth"] = grouped["pop"].pct_change(fill_method=None)
    frame["next_share"] = grouped["renewable_share"].shift(-1)
    frame["target_year"] = grouped["Year"].shift(-1)
    frame["origin_year"] = frame["Year"]
    consecutive = frame["target_year"] == frame["origin_year"] + 1
    frame.loc[~consecutive, ["next_share", "target_year"]] = pd.NA
    frame["share_rises"] = (frame["next_share"] > frame["renewable_share"]).astype("float")
    frame.loc[frame["next_share"].isna() | frame["renewable_share"].isna(), "share_rises"] = np.nan
    frame["same_direction_as_last_year"] = (frame["share_change"] > 0).astype("float")
    return frame


def time_split_classification(class_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = class_df.dropna(subset=CLASS_FEATURES + ["share_rises", "target_year"]).copy()
    train = usable.loc[usable["target_year"] <= TRAIN_END_YEAR].copy()
    test = usable.loc[
        (usable["target_year"] >= TEST_START_YEAR) & (usable["target_year"] <= TEST_END_YEAR)
    ].copy()
    if train["target_year"].max() >= test["target_year"].min():
        raise AssertionError("Classifier test year is not strictly after every training year")
    return train, test


def evaluate_classification(countries_df: pd.DataFrame) -> pd.DataFrame:
    class_df = build_classification_frame(countries_df)
    train, test = time_split_classification(class_df)
    y_train = train["share_rises"].astype(int)
    y_test = test["share_rises"].astype(int)

    majority = int(y_train.mode().iloc[0])
    majority_pred = np.full(len(y_test), majority)
    majority_prob = np.full(len(y_test), float(y_train.mean()))

    direction_pred = test["same_direction_as_last_year"].fillna(majority).astype(int).to_numpy()
    direction_prob = direction_pred.astype(float)

    logit = LogisticRegression(max_iter=500, random_state=RANDOM_STATE)
    logit.fit(train[CLASS_FEATURES], y_train)
    logit_pred = logit.predict(test[CLASS_FEATURES])
    logit_prob = logit.predict_proba(test[CLASS_FEATURES])[:, 1]

    forest = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        min_samples_leaf=2,
        n_jobs=1,
    )
    forest.fit(train[CLASS_FEATURES], y_train)
    forest_pred = forest.predict(test[CLASS_FEATURES])
    forest_prob = forest.predict_proba(test[CLASS_FEATURES])[:, 1]

    def _row(name: str, pred: np.ndarray, prob: np.ndarray) -> dict:
        auc = float("nan")
        if y_test.nunique() == 2:
            auc = float(roc_auc_score(y_test, prob))
        return {
            "task": "classify_share_rise",
            "model": name,
            "split": "holdout_2013_2022",
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "roc_auc": auc,
            "positive_rate_test": float(y_test.mean()),
            "n": int(len(y_test)),
        }

    return pd.DataFrame(
        [
            _row("majority_class", majority_pred, majority_prob),
            _row("same_direction_as_last_year", direction_pred, direction_prob),
            _row("logistic_regression", logit_pred, logit_prob),
            _row("random_forest", forest_pred, forest_prob),
        ]
    )


def country_forecast_chart_frame(predictions: pd.DataFrame, country: str) -> pd.DataFrame:
    subset = predictions.loc[predictions["Country"] == country].sort_values("target_year")
    return subset.reset_index(drop=True)
