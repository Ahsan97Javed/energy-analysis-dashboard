"""Write reproducible forecast and classification results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from energy_dashboard.config import DATA_PATH, REPORTS_DIR
from energy_dashboard.data import load_panel
from energy_dashboard.models import evaluate_classification, evaluate_forecast


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel(DATA_PATH)
    forecast_scores, predictions, extras = evaluate_forecast(panel["countries"])
    class_scores = evaluate_classification(panel["countries"])

    forecast_path = REPORTS_DIR / "forecast_results.csv"
    class_path = REPORTS_DIR / "classification_results.csv"
    pred_path = REPORTS_DIR / "forecast_predictions.csv"
    importance_path = REPORTS_DIR / "permutation_importance.csv"

    forecast_scores.to_csv(forecast_path, index=False)
    class_scores.to_csv(class_path, index=False)
    predictions.to_csv(pred_path, index=False)
    extras["permutation_importance"].to_csv(importance_path, index=False)

    print(forecast_scores.to_string(index=False))
    print()
    print(class_scores.to_string(index=False))
    print(f"Wrote {forecast_path}")


if __name__ == "__main__":
    main()
