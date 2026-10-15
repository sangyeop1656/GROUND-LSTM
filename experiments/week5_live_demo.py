from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ground_lstm.model import LSTMClassifier  # noqa: E402
from ground_lstm.multivariate import (  # noqa: E402
    TARGET_COLUMN,
    aggregate_all_sensors,
    generate_all_sensor_dataset,
    load_all_sensor_config,
)


DEFAULT_PATTERNS = (
    "all_stable",
    "ground_rise_then_h",
    "transient_sensor_spike_no_h",
)


def _load_model(artifact_dir: Path) -> tuple[LSTMClassifier, object, dict]:
    checkpoint = torch.load(
        artifact_dir / "all_sensor_lstm.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = LSTMClassifier(
        checkpoint["input_size"],
        checkpoint["hidden_size"],
        checkpoint["num_layers"],
        checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    scaler = joblib.load(artifact_dir / "all_sensor_scaler.joblib")
    return model, scaler, checkpoint


def _score_scenario(
    group: pd.DataFrame,
    model: LSTMClassifier,
    scaler: object,
    checkpoint: dict,
    config: dict,
) -> pd.DataFrame:
    group = group.sort_values("interval_end_second").reset_index(drop=True)
    features = checkpoint["features"]
    step_seconds = config["experimental_assumptions"]["model_interval_seconds"]
    history = round(
        config["experimental_assumptions"]["history_seconds"] / step_seconds
    )
    horizon = round(
        config["experimental_assumptions"]["future_horizon_seconds"] / step_seconds
    )
    windows: list[np.ndarray] = []
    row_indices: list[int] = []
    labels: list[float] = []

    for end in range(history - 1, len(group)):
        current = group.iloc[end]
        if int(current[TARGET_COLUMN]) == 1:
            continue
        window = group.iloc[end - history + 1 : end + 1]
        if len(window) != history:
            continue
        if not np.allclose(np.diff(window["interval_end_second"]), step_seconds):
            continue
        values = window[features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            continue
        scaled = scaler.transform(values).astype(np.float32)
        windows.append(scaled)
        row_indices.append(end)
        future = group.iloc[end + 1 : end + horizon + 1]
        labels.append(
            float(future["lightning_transition"].any())
            if len(future) == horizon
            else np.nan
        )

    result = group[
        [
            "scenario_id",
            "pattern",
            "difficulty",
            "interval_end_second",
            TARGET_COLUMN,
            "lightning_transition",
            "ground_potential_a_current",
            "ground_potential_b_current",
            "leakage_current_current",
        ]
    ].copy()
    result["score"] = np.nan
    result["label"] = np.nan
    result["alarm"] = 0

    if windows:
        tensor = torch.from_numpy(np.stack(windows))
        with torch.no_grad():
            scores = torch.sigmoid(model(tensor)).cpu().numpy()
        result.loc[row_indices, "score"] = scores
        result.loc[row_indices, "label"] = labels
        result.loc[row_indices, "alarm"] = (
            scores >= checkpoint["classification_threshold"]
        ).astype(int)
    return result


def _scenario_summary(frame: pd.DataFrame, threshold: float) -> dict:
    valid = frame.dropna(subset=["score", "label"]).copy()
    pred = valid["score"].to_numpy() >= threshold
    label = valid["label"].to_numpy().astype(bool)
    event_rows = frame[frame["lightning_transition"] == 1]
    event_time = (
        float(event_rows["interval_end_second"].iloc[0])
        if not event_rows.empty
        else None
    )
    eligible_alarm = valid[valid["alarm"] == 1]
    first_alarm = (
        float(eligible_alarm["interval_end_second"].iloc[0])
        if not eligible_alarm.empty
        else None
    )
    detection_alarm = None
    lead_seconds = None
    if event_time is not None:
        horizon_alarm = eligible_alarm[
            (eligible_alarm["interval_end_second"] >= event_time - 10)
            & (eligible_alarm["interval_end_second"] < event_time)
        ]
        if not horizon_alarm.empty:
            detection_alarm = float(horizon_alarm["interval_end_second"].iloc[0])
            lead_seconds = event_time - detection_alarm

    return {
        "scenario_id": str(frame["scenario_id"].iloc[0]),
        "pattern": str(frame["pattern"].iloc[0]),
        "threshold": threshold,
        "prediction_windows": int(frame["score"].notna().sum()),
        "event_time_second": event_time,
        "first_alarm_second": first_alarm,
        "detected_within_10_seconds": detection_alarm is not None,
        "detection_alarm_second": detection_alarm,
        "lead_seconds": lead_seconds,
        "alarm_windows": int((frame["alarm"] == 1).sum()),
        "tp": int(np.sum(pred & label)),
        "fp": int(np.sum(pred & ~label)),
        "tn": int(np.sum(~pred & ~label)),
        "fn": int(np.sum(~pred & label)),
    }


def _terminal_replay(frame: pd.DataFrame, threshold: float, delay: float) -> None:
    pattern = str(frame["pattern"].iloc[0])
    print(f"\n[{pattern}]  threshold={threshold:.2f}")
    previous_alarm = 0
    for _, row in frame.dropna(subset=["score"]).iterrows():
        second = int(row["interval_end_second"])
        alarm = int(row["alarm"])
        transition = int(row["lightning_transition"])
        should_print = second % 5 == 0 or alarm != previous_alarm or transition == 1
        if should_print:
            score = float(row["score"])
            bar = "#" * min(20, round(score * 20))
            state = "ALARM" if alarm else "normal"
            print(
                f"t={second:3d}s | score={score:0.3f} | {bar:<20} | {state}"
            )
        previous_alarm = alarm
        if delay > 0:
            time.sleep(delay)


def _save_plot(frames: list[pd.DataFrame], threshold: float, output: Path) -> None:
    fig, axes = plt.subplots(len(frames), 1, figsize=(12, 3.1 * len(frames)), sharex=False)
    if len(frames) == 1:
        axes = [axes]
    for axis, frame in zip(axes, frames):
        x = frame["interval_end_second"]
        axis.plot(x, frame["score"], color="#0f766e", linewidth=2, label="LSTM score")
        axis.axhline(threshold, color="#dc2626", linestyle="--", linewidth=1.5, label=f"threshold {threshold:.2f}")
        alarm = frame[frame["alarm"] == 1]
        axis.scatter(alarm["interval_end_second"], alarm["score"], color="#f59e0b", s=20, label="alarm", zorder=3)
        transitions = frame[frame["lightning_transition"] == 1]
        for transition_time in transitions["interval_end_second"]:
            axis.axvline(transition_time, color="#1d4ed8", linewidth=2, label="actual L→H")
        axis.set_ylim(-0.03, 1.03)
        axis.set_ylabel("score")
        axis.set_title(str(frame["pattern"].iloc[0]).replace("_", " "))
        axis.grid(alpha=0.2)
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        axis.legend(unique.values(), unique.keys(), loc="upper left", ncol=4, fontsize=8)
    axes[-1].set_xlabel("elapsed time (seconds)")
    fig.suptitle("GROUND-LSTM Week 5 Demonstration (synthetic data)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay new synthetic sensor scenarios through the Week 5 LSTM."
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts_week5" / "compact_16x1",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "artifacts_week5" / "best_resolved_config.json",
    )
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--patterns", nargs="+", default=list(DEFAULT_PATTERNS))
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between replay steps")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts_week5_demo")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)

    config = load_all_sensor_config(args.config)
    generation_config = copy.deepcopy(config)
    generation_config["project"]["seed"] = args.seed
    raw = generate_all_sensor_dataset(generation_config, "small", "demo_profile")
    wanted = [f"normal-{pattern}-000" for pattern in args.patterns]
    selected_raw = raw[raw["scenario_id"].isin(wanted)].copy()
    missing = sorted(set(wanted) - set(selected_raw["scenario_id"].unique()))
    if missing:
        raise ValueError(f"Demo scenarios not generated: {missing}")
    selected_raw.to_csv(args.output / "demo_raw.csv", index=False)

    aggregated = aggregate_all_sensors(selected_raw, config, "demo_profile")
    aggregated.to_csv(args.output / "demo_aggregated_1s.csv", index=False)
    model, scaler, checkpoint = _load_model(args.artifacts)
    threshold = float(checkpoint["classification_threshold"])

    frames: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for scenario_id in wanted:
        group = aggregated[aggregated["scenario_id"] == scenario_id]
        scored = _score_scenario(group, model, scaler, checkpoint, config)
        scored.to_csv(args.output / f"{scenario_id}_replay.csv", index=False)
        frames.append(scored)
        summaries.append(_scenario_summary(scored, threshold))
        _terminal_replay(scored, threshold, args.delay)

    plot_path = args.output / "week5_demo_replay.png"
    _save_plot(frames, threshold, plot_path)
    payload = {
        "warning": "가상 생성 규칙 기반 시연이며 실제 낙뢰 예측 성능이 아닙니다.",
        "demo_seed": args.seed,
        "trained_seed": config["project"]["seed"],
        "uses_new_synthetic_data": args.seed != config["project"]["seed"],
        "model_artifacts": str(args.artifacts),
        "input_shape": [
            config["experimental_assumptions"]["history_seconds"],
            checkpoint["input_size"],
        ],
        "threshold": threshold,
        "scenarios": summaries,
        "plot": str(plot_path),
    }
    (args.output / "demo_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DEMO SUMMARY ===")
    for summary in summaries:
        print(
            f"{summary['pattern']}: detected={summary['detected_within_10_seconds']}, "
            f"lead={summary['lead_seconds']}, TP/FP/FN={summary['tp']}/{summary['fp']}/{summary['fn']}"
        )
    print(f"plot: {plot_path}")


if __name__ == "__main__":
    main()
