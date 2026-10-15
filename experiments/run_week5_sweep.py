from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path


GROUND_ROOT = Path(r"C:\Users\kim\Documents\GitHub\GROUND-LSTM")
sys.path.insert(0, str(GROUND_ROOT / "src"))

from ground_lstm.multivariate import load_all_sensor_config  # noqa: E402
from ground_lstm.multivariate_pipeline import run_all_sensor_pipeline  # noqa: E402


RAW_PATH = GROUND_ROOT / "artifacts_all_sensors" / "synthetic_all_sensors_raw.csv"
OUTPUT_ROOT = GROUND_ROOT / "artifacts_week5"

THRESHOLDS = [round(value / 100, 2) for value in range(5, 96, 5)]

CANDIDATES = {
    "extended_24x1": {
        "hidden_size": 24,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 64,
        "learning_rate": 0.001,
        "max_epochs": 40,
        "patience": 8,
    },
    "compact_16x1": {
        "hidden_size": 16,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 64,
        "learning_rate": 0.0005,
        "max_epochs": 50,
        "patience": 8,
    },
    "wider_32x1": {
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 64,
        "learning_rate": 0.0005,
        "max_epochs": 50,
        "patience": 8,
    },
    "stacked_32x2": {
        "hidden_size": 32,
        "num_layers": 2,
        "dropout": 0.2,
        "batch_size": 64,
        "learning_rate": 0.0005,
        "max_epochs": 50,
        "patience": 8,
    },
}


def model_metrics(report: dict, split: str) -> dict:
    return report["models"]["all_sensor_lstm"]["splits"][split]["overall"]


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_config = load_all_sensor_config(GROUND_ROOT / "configs" / "all_sensors.json")
    results: list[dict] = []

    for name, training in CANDIDATES.items():
        print(f"\n===== training {name} =====", flush=True)
        config = copy.deepcopy(base_config)
        config["project"]["output_dir"] = str(OUTPUT_ROOT / name)
        config["project"]["name"] = f"GROUND-LSTM week5 tuning: {name}"
        config["training"].update(training)
        config["training"]["threshold_candidates"] = THRESHOLDS

        output_dir = run_all_sensor_pipeline(
            config,
            size_profile="small",
            sampling_profile="demo_profile",
            raw_path=RAW_PATH,
        )
        report = json.loads((output_dir / "comparison_metrics.json").read_text(encoding="utf-8"))
        validation = model_metrics(report, "validation")
        test = model_metrics(report, "test")
        hard_test = model_metrics(report, "hard_test")
        selected_threshold = report["models"]["all_sensor_lstm"]["selected_on_validation"]
        results.append(
            {
                "candidate": name,
                "training": training,
                "selected_threshold": selected_threshold,
                "validation": validation,
                "test": test,
                "hard_test": hard_test,
                "artifact_dir": str(output_dir),
            }
        )
        print(
            f"{name}: val PR-AUC={validation['pr_auc']:.4f}, "
            f"val F1={validation['f1']:.4f}, threshold={selected_threshold:.2f}",
            flush=True,
        )

    best = max(
        results,
        key=lambda item: (
            item["validation"]["pr_auc"],
            item["validation"]["f1"],
            item["validation"]["recall"],
        ),
    )

    best_dir = Path(best["artifact_dir"])
    for source_name, target_name in (
        ("all_sensor_lstm.pt", "best_all_sensor_lstm.pt"),
        ("all_sensor_scaler.joblib", "best_all_sensor_scaler.joblib"),
        ("resolved_config.json", "best_resolved_config.json"),
        ("all_sensor_loss_curve.png", "best_all_sensor_loss_curve.png"),
    ):
        shutil.copy2(best_dir / source_name, OUTPUT_ROOT / target_name)

    summary = {
        "selection_policy": (
            "후보와 임계값은 validation 데이터만으로 선택했다. 후보 모델은 validation PR-AUC, "
            "F1, recall 순으로 비교했으며 test와 hard_test는 선택 후 보고용으로만 사용했다."
        ),
        "fixed_data": str(RAW_PATH),
        "selected_candidate": best["candidate"],
        "selected_artifact_dir": best["artifact_dir"],
        "candidates": results,
    }
    (OUTPUT_ROOT / "week5_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSELECTED: {best['candidate']}", flush=True)
    print(json.dumps(best, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
