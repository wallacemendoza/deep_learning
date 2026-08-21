"""Lightweight validation for completed Task 3 artifacts; never trains a model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports" / "task3"
    required = [
        root / "notebooks" / "D802_Task3_Deep_Learning_Model.ipynb",
        root / "src" / "task3_model.py",
        reports / "dataset_validation.json",
        reports / "model_summary.txt",
        reports / "baseline_training_history.csv",
        reports / "baseline_metrics.json",
        reports / "hyperparameter_tuning_results.csv",
        reports / "best_hyperparameters.json",
        reports / "tuned_training_history.csv",
        reports / "final_metrics.json",
        reports / "final_classification_report.csv",
        reports / "final_confusion_matrix.csv",
        reports / "model_comparison.csv",
        root / "models" / "baseline_resnet50.keras",
        root / "models" / "tuned_resnet50.keras",
    ]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing Task 3 artifacts:\n" + "\n".join(missing))
    validation = json.loads((reports / "dataset_validation.json").read_text(encoding="utf-8"))
    if validation["sha256"] != "d83c55d9c8d84b96ebc02792797dbf5277664b7306086f0348c2990a26736539":
        raise SystemExit("Task 2 prepared ZIP checksum mismatch")
    if importlib.util.spec_from_file_location("task3_model", root / "src" / "task3_model.py") is None:
        raise SystemExit("Task 3 source import specification could not be created")
    if "Task 3" not in (root / "README.md").read_text(encoding="utf-8"):
        raise SystemExit("README does not contain Task 3 instructions")
    print("TASK 3 ARTIFACT VERIFICATION PASSED")


if __name__ == "__main__":
    main()
