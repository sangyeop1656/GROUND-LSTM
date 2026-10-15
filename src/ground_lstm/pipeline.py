from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluation import (baseline_scores, classification_metrics, metrics_by_pattern,
                         save_example_plot, save_loss_plot, write_json)
from .generate import generate_dataset, save_dataset
from .model import LSTMClassifier
from .preprocess import (WindowSet, aggregate_raw, feature_names, fit_and_apply_scaler,
                         make_windows, split_scenarios)


def _seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _loader(dataset: WindowSet, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(dataset.x), torch.from_numpy(dataset.y.astype(np.float32))), batch_size=batch_size, shuffle=shuffle)


def _loss(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval(); total = count = 0
    with torch.no_grad():
        for x, y in loader:
            value = criterion(model(x.to(device)), y.to(device))
            total += float(value) * len(x); count += len(x)
    return total / max(count, 1)


def predict_scores(model: nn.Module, dataset: WindowSet, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval(); chunks = []
    with torch.no_grad():
        for x, _ in _loader(dataset, batch_size, False):
            chunks.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty(0)


def describe_sets(datasets: dict[str, WindowSet]) -> dict:
    result = {}
    for name, dataset in datasets.items():
        patterns = dataset.metadata.groupby("pattern")["label"].agg(["count", "sum"]).to_dict("index") if not dataset.metadata.empty else {}
        result[name] = {
            "scenarios": int(dataset.metadata["scenario_id"].nunique()) if not dataset.metadata.empty else 0,
            "windows": int(len(dataset.y)), "positive": int(dataset.y.sum()),
            "negative": int(len(dataset.y) - dataset.y.sum()), "positive_ratio": float(dataset.y.mean()) if len(dataset.y) else None,
            "patterns": {key: {"windows": int(value["count"]), "positive": int(value["sum"])} for key, value in patterns.items()},
        }
    return result


def run_pipeline(config: dict, profile: str = "small", raw_path: str | Path | None = None) -> Path:
    seed = config["project"]["seed"]; _seed_everything(seed)
    output = Path(config["project"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    raw_file = Path(raw_path) if raw_path else output / "synthetic_raw.csv"
    if raw_path is None:
        save_dataset(generate_dataset(config, profile), raw_file)
    raw = pd.read_csv(raw_file, parse_dates=["timestamp"])
    aggregated = aggregate_raw(raw, config)
    aggregated.to_csv(output / "aggregated_1s.csv", index=False)
    splits = split_scenarios(aggregated, config)
    datasets = {name: make_windows(aggregated, ids, config) for name, ids in splits.items()}
    summary = describe_sets(datasets)
    write_json(output / "data_summary.json", summary)
    if not len(datasets["train"].y) or not len(datasets["validation"].y):
        raise RuntimeError("학습 또는 검증 윈도우가 없습니다. 시나리오 길이와 설정을 확인하세요.")
    scaler, train, transformed = fit_and_apply_scaler(datasets["train"], {k: v for k, v in datasets.items() if k != "train"})
    scaled = {"train": train, **transformed}
    joblib.dump(scaler, output / "scaler.joblib")
    write_json(output / "feature_names.json", {"features": feature_names()})
    saved_config = copy.deepcopy(config); saved_config.pop("_config_path", None)
    write_json(output / "resolved_config.json", saved_config)
    write_json(output / "scenario_splits.json", {key: sorted(value) for key, value in splits.items()})

    settings = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(len(feature_names()), settings["hidden_size"], settings["num_layers"], settings["dropout"]).to(device)
    positives = int(train.y.sum()); negatives = len(train.y) - positives
    pos_weight = torch.tensor([negatives / positives if positives else 1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    train_loader = _loader(train, settings["batch_size"], True)
    val_loader = _loader(scaled["validation"], settings["batch_size"], False)
    best_state, best_loss, remaining, history = None, float("inf"), settings["patience"], []
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train(); total = count = 0
        for x, y in train_loader:
            optimizer.zero_grad(); loss = criterion(model(x.to(device)), y.to(device)); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(x); count += len(x)
        validation_loss = _loss(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": total / count, "validation_loss": validation_loss})
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss; best_state = copy.deepcopy(model.state_dict()); remaining = settings["patience"]
        else:
            remaining -= 1
            if remaining <= 0: break
    model.load_state_dict(best_state)
    checkpoint = {
        "model_state": model.state_dict(), "input_size": len(feature_names()),
        "hidden_size": settings["hidden_size"], "num_layers": settings["num_layers"], "dropout": settings["dropout"],
        "classification_threshold": settings["classification_threshold"], "history_seconds": config["experimental_assumptions"]["history_seconds"],
    }
    torch.save(checkpoint, output / "model.pt")
    write_json(output / "training_history.json", {"device": str(device), "epochs": history})
    save_loss_plot(history, output / "loss_curve.png")

    threshold = settings["classification_threshold"]
    report = {"warning": "이 점수와 지표는 가상 데이터의 미래 기준 초과 실험 결과이며 실제 낙뢰 확률/현장 성능이 아닙니다.", "device": str(device), "sets": {}}
    for name in ("validation", "test", "hard_test"):
        dataset = scaled[name]
        scores = predict_scores(model, dataset, settings["batch_size"], device)
        base = baseline_scores(dataset.metadata, config["experimental_assumptions"]["threshold_v"], config["experimental_assumptions"]["future_horizon_seconds"])
        report["sets"][name] = {
            "lstm": classification_metrics(dataset.y, scores, threshold),
            "linear_extrapolation_baseline": classification_metrics(dataset.y, base, threshold),
            "lstm_by_pattern": metrics_by_pattern(dataset.metadata, dataset.y, scores, threshold),
            "baseline_by_pattern": metrics_by_pattern(dataset.metadata, dataset.y, base, threshold),
        }
        table = dataset.metadata.copy(); table["score"] = scores; table["baseline_score"] = base
        table.to_csv(output / f"predictions_{name}.csv", index=False)
        if name == "test": save_example_plot(aggregated, table, config["experimental_assumptions"]["threshold_v"], output / "example_prediction.png")
    write_json(output / "metrics.json", report)
    return output


def load_model(path: Path, device: torch.device | None = None) -> tuple[LSTMClassifier, dict]:
    device = device or torch.device("cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = LSTMClassifier(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state"]); model.to(device); model.eval()
    return model, checkpoint


def predict_latest(raw_path: Path, artifact_dir: Path, config: dict, scenario_id: str | None = None) -> dict:
    raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
    aggregated = aggregate_raw(raw, config)
    if scenario_id is None:
        scenario_id = str(aggregated["scenario_id"].iloc[-1])
    exp = config["experimental_assumptions"]
    history_steps = round(exp["history_seconds"] / exp["model_interval_seconds"])
    subset = aggregated[aggregated["scenario_id"] == scenario_id].tail(history_steps)
    if subset["current_exceed"].iloc[-1]:
        return {"scenario_id": scenario_id, "status": "current_threshold_exceedance", "prediction_score": None,
                "note": "현재 초과는 미래 신규 초과 예측에서 제외됩니다."}
    columns = json.loads((artifact_dir / "feature_names.json").read_text(encoding="utf-8"))["features"]
    if len(subset) != history_steps or not np.isfinite(subset[columns]).all().all():
        raise ValueError("연속된 완료 60초 특징이 부족합니다.")
    scaler = joblib.load(artifact_dir / "scaler.joblib")
    values = scaler.transform(subset[columns].to_numpy()).astype(np.float32)[None, :, :]
    model, checkpoint = load_model(artifact_dir / "model.pt")
    with torch.no_grad(): score = float(torch.sigmoid(model(torch.from_numpy(values))).item())
    return {"scenario_id": scenario_id, "status": "future_threshold_exceedance_experiment", "prediction_score": score,
            "classification_threshold": checkpoint["classification_threshold"], "predicted_label": int(score >= checkpoint["classification_threshold"]),
            "note": "가상 데이터로 학습한 미래 기준 초과 점수이며 실제 낙뢰 확률이 아닙니다."}
