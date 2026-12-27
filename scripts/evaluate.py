"""Write reproducible forecast and classification results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from energy_dashboard.config import DATA_PATH, REPORTS_DIR
from energy_dashboard.data import load_dashboard_frames
from energy_dashboard.models import evaluate_classification, evaluate_forecast


def main() -> None:
    _, countries, _ = load_dashboard_frames(DATA_PATH)
    forecast_results, _, _ = evaluate_forecast(countries)
    class_results, _ = evaluate_classification(countries)
    reports = REPORTS_DIR
    reports.mkdir(exist_ok=True)
    forecast_path = reports / "forecast_results.csv"
    class_path = reports / "classification_results.csv"
    forecast_results.to_csv(forecast_path, index=False)
    class_results.to_csv(class_path, index=False)
    print(forecast_results.to_string(index=False))
    print()
    print(class_results.to_string(index=False))
    print(f"Wrote {forecast_path}")
    print(f"Wrote {class_path}")


if __name__ == "__main__":
    main()
