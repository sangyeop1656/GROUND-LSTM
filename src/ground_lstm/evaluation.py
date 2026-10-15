from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    matrix = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    pr_auc = float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else None
    return {
        "samples": int(len(y)), "positives": int(y.sum()), "threshold": float(threshold),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "pr_auc": pr_auc, "confusion_matrix": {"labels": [0, 1], "matrix": matrix},
    }


def metrics_by_pattern(metadata: pd.DataFrame, y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    result = {}
    for pattern in sorted(metadata["pattern"].unique()):
        mask = metadata["pattern"].to_numpy() == pattern
        result[pattern] = classification_metrics(y[mask], scores[mask], threshold)
    return result


def baseline_scores(metadata: pd.DataFrame, threshold_v: float, horizon: int) -> np.ndarray:
    projected_a = metadata["current_a_max"].to_numpy() + np.maximum(metadata["recent_a_slope"].to_numpy(), 0) * horizon
    projected_b = metadata["current_b_max"].to_numpy() + np.maximum(metadata["recent_b_slope"].to_numpy(), 0) * horizon
    margin = np.maximum(projected_a, projected_b) - threshold_v
    return 1 / (1 + np.exp(-np.clip(margin / 0.15, -30, 30)))


def save_loss_plot(history: list[dict], path: Path) -> None:
    epochs = [item["epoch"] for item in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [item["train_loss"] for item in history], label="train")
    plt.plot(epochs, [item["validation_loss"] for item in history], label="validation")
    plt.xlabel("epoch"); plt.ylabel("binary cross entropy"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=140); plt.close()


def save_example_plot(aggregated: pd.DataFrame, predictions: pd.DataFrame, threshold_v: float, path: Path) -> None:
    if predictions.empty:
        return
    positives = predictions[predictions["label"] == 1]
    selected = positives.iloc[0] if not positives.empty else predictions.iloc[0]
    scenario = selected["scenario_id"]
    data = aggregated[aggregated["scenario_id"] == scenario].sort_values("interval_end_second")
    pred = predictions[predictions["scenario_id"] == scenario]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(data["interval_end_second"], data["ground_potential_a_max"], label="a max")
    ax1.plot(data["interval_end_second"], data["ground_potential_b_max"], label="b max")
    ax1.axhline(threshold_v, color="red", linestyle="--", label="experimental threshold")
    ax1.set_ylabel("V (1-second raw max)"); ax1.legend()
    ax2.plot(pred["window_end_second"], pred["score"], label="LSTM score")
    ax2.step(pred["window_end_second"], pred["label"], where="post", label="future exceed label", alpha=.7)
    ax2.set_ylim(-.05, 1.05); ax2.set_xlabel("scenario elapsed seconds"); ax2.legend()
    fig.suptitle(f"Synthetic example: {scenario}"); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
