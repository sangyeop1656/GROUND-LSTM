from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluation import classification_metrics, metrics_by_pattern, save_loss_plot, write_json
from .model import LSTMClassifier
from .multivariate import (CONTINUOUS_SENSORS, GROUND_SENSORS, TARGET_COLUMN,
                           aggregate_all_sensors, all_feature_names, find_constant_features,
                           generate_all_sensor_dataset, make_all_sensor_windows,
                           select_features, split_all_sensor_scenarios,
                           validate_split_coverage)
from .preprocess import WindowSet


def _seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _scale(train: WindowSet, datasets: dict[str, WindowSet]) -> tuple[StandardScaler, dict[str, WindowSet]]:
    scaler = StandardScaler().fit(train.x.reshape(-1, train.x.shape[-1]))
    result = {}
    for name, dataset in datasets.items():
        shape = dataset.x.shape
        x = scaler.transform(dataset.x.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)
        result[name] = WindowSet(x, dataset.y, dataset.metadata.copy())
    return scaler, result


def _loader(dataset: WindowSet, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(dataset.x), torch.from_numpy(dataset.y.astype(np.float32))), batch_size=batch_size, shuffle=shuffle)


def _scores(model: nn.Module, dataset: WindowSet, batch_size: int, device: torch.device) -> np.ndarray:
    chunks = []; model.eval()
    with torch.no_grad():
        for x, _ in _loader(dataset, batch_size, False):
            chunks.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty(0)


def _train_lstm(datasets: dict[str, WindowSet], config: dict, device: torch.device) -> tuple[LSTMClassifier, list[dict]]:
    settings = config["training"]; train, validation = datasets["train"], datasets["validation"]
    model = LSTMClassifier(train.x.shape[-1], settings["hidden_size"], settings["num_layers"], settings["dropout"]).to(device)
    positives = int(train.y.sum()); negatives = len(train.y) - positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / max(positives, 1)], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    train_loader = _loader(train, settings["batch_size"], True); validation_loader = _loader(validation, settings["batch_size"], False)
    best_loss, best_state, patience, history = float("inf"), None, settings["patience"], []
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train(); total = count = 0
        for x, y in train_loader:
            optimizer.zero_grad(); loss = criterion(model(x.to(device)), y.to(device)); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(x); count += len(x)
        model.eval(); val_total = val_count = 0
        with torch.no_grad():
            for x, y in validation_loader:
                loss = criterion(model(x.to(device)), y.to(device)); val_total += float(loss) * len(x); val_count += len(x)
        val_loss = val_total / val_count
        history.append({"epoch": epoch, "train_loss": total / count, "validation_loss": val_loss})
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss; best_state = copy.deepcopy(model.state_dict()); patience = settings["patience"]
        else:
            patience -= 1
            if patience == 0: break
    model.load_state_dict(best_state)
    return model, history


def _threshold_table(y: np.ndarray, scores: np.ndarray, candidates: list[float]) -> tuple[float, list[dict]]:
    table = [classification_metrics(y, scores, threshold) for threshold in candidates]
    best = max(table, key=lambda item: (item["f1"], item["recall"], -abs(item["threshold"] - .5)))
    return float(best["threshold"]), table


def _simple_rule_scores(dataset: WindowSet, features: list[str]) -> np.ndarray:
    last = dataset.x[:, -1, :]
    index = {name: position for position, name in enumerate(features)}
    evidence = np.full(len(last), -2.0)
    # Threshold flags with known non-constant information. Leakage and limiting-temperature
    # flags are deliberately omitted because their company threshold equals the range minimum.
    for sensor in (*GROUND_SENSORS, "relative_humidity"):
        name = f"{sensor}_threshold_reached"
        if name in index: evidence = np.maximum(evidence, last[:, index[name]] * 2 - 1)
    trend_scales = {
        "ground_potential_a": .06, "ground_potential_b": .06, "leakage_current": .0015,
        "limiting_temperature_a": 1.5, "limiting_temperature_b": 1.5, "limiting_temperature_c": 1.5,
        "relative_humidity": 1.5, "ambient_temperature": 1.5, "input_voltage": 20.0,
    }
    for sensor, scale in trend_scales.items():
        name = f"{sensor}_slope"
        if name in index: evidence = np.maximum(evidence, last[:, index[name]] / scale - .5)
    return 1 / (1 + np.exp(-np.clip(evidence, -30, 30)))


def _model_report(y: np.ndarray, score: np.ndarray, metadata: pd.DataFrame, threshold: float) -> dict:
    return {"overall": classification_metrics(y, score, threshold), "by_scenario_pattern": metrics_by_pattern(metadata, y, score, threshold)}


def _checkpoint(model: LSTMClassifier, config: dict, threshold: float, features: list[str]) -> dict:
    settings = config["training"]
    return {"model_state": model.state_dict(), "input_size": len(features), "hidden_size": settings["hidden_size"],
            "num_layers": settings["num_layers"], "dropout": settings["dropout"], "classification_threshold": threshold,
            "features": features, "history_seconds": config["experimental_assumptions"]["history_seconds"]}


def _permutation_importance(model: nn.Module, dataset: WindowSet, features: list[str], config: dict, device: torch.device) -> dict:
    rng = np.random.default_rng(config["project"]["seed"] + 99)
    base_scores = _scores(model, dataset, config["training"]["batch_size"], device)
    base_ap = float(average_precision_score(dataset.y, base_scores))
    result = {}
    for sensor in CONTINUOUS_SENSORS:
        indices = [i for i, name in enumerate(features) if name.startswith(sensor + "_")]
        if not indices: continue
        permuted = dataset.x.copy(); order = rng.permutation(len(permuted))
        permuted[:, :, indices] = permuted[order][:, :, indices]
        changed = WindowSet(permuted, dataset.y, dataset.metadata)
        score = _scores(model, changed, config["training"]["batch_size"], device)
        ap = float(average_precision_score(dataset.y, score))
        result[sensor] = {"validation_pr_auc_after_permutation": ap, "pr_auc_drop": base_ap - ap}
    return {"interpretation": "가상 validation 데이터 내 의존도이며 인과관계 또는 현장 중요도가 아님", "base_validation_pr_auc": base_ap, "sensors": result}


def _summary(datasets: dict[str, WindowSet]) -> dict:
    return {name: {"scenarios": int(data.metadata["scenario_id"].nunique()), "windows": len(data.y),
                   "positive": int(data.y.sum()), "negative": int(len(data.y) - data.y.sum()),
                   "positive_ratio": float(data.y.mean())} for name, data in datasets.items()}


def run_all_sensor_pipeline(config: dict, size_profile: str = "small", sampling_profile: str = "demo_profile", raw_path: str | Path | None = None) -> Path:
    _seed(config["project"]["seed"]); output = Path(config["project"]["output_dir"]); output.mkdir(parents=True, exist_ok=True)
    raw_file = Path(raw_path) if raw_path else output / "synthetic_all_sensors_raw.csv"
    if raw_path is None:
        generate_all_sensor_dataset(config, size_profile, sampling_profile).to_csv(raw_file, index=False)
    raw = pd.read_csv(raw_file, parse_dates=["timestamp"])
    aggregated = aggregate_all_sensors(raw, config, sampling_profile); aggregated.to_csv(output / "aggregated_all_sensors_1s.csv", index=False)
    splits = split_all_sensor_scenarios(aggregated, config)
    split_coverage = validate_split_coverage(aggregated, splits)
    candidates = all_feature_names(config)
    unfiltered = {name: make_all_sensor_windows(aggregated, ids, config, candidates) for name, ids in splits.items()}
    constants = find_constant_features(unfiltered["train"], candidates, config["experimental_assumptions"]["constant_tolerance"])
    selected = [name for name in candidates if name not in constants] if config["experimental_assumptions"]["exclude_constant_features"] else candidates
    if any(TARGET_COLUMN in name or "transition" in name or "future" in name for name in selected):
        raise RuntimeError("lightning_state 또는 미래 정보가 모델 특징에 포함되었습니다.")
    all_unscaled = {name: select_features(data, candidates, selected) for name, data in unfiltered.items()}
    ground_features = [name for name in selected if name.startswith("ground_potential_a_") or name.startswith("ground_potential_b_")]
    ground_unscaled = {name: select_features(data, selected, ground_features) for name, data in all_unscaled.items()}
    all_scaler, all_scaled = _scale(all_unscaled["train"], all_unscaled)
    ground_scaler, ground_scaled = _scale(ground_unscaled["train"], ground_unscaled)
    joblib.dump(all_scaler, output / "all_sensor_scaler.joblib"); joblib.dump(ground_scaler, output / "ground_only_scaler.joblib")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ground_model, ground_history = _train_lstm(ground_scaled, config, device)
    all_model, all_history = _train_lstm(all_scaled, config, device)
    batch = config["training"]["batch_size"]
    scores = {"ground_only_lstm": {}, "all_sensor_lstm": {}, "simple_rule": {}, "logistic_regression": {}}
    logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config["project"]["seed"])
    logistic.fit(all_scaled["train"].x[:, -1, :], all_scaled["train"].y)
    for split_name in splits:
        scores["ground_only_lstm"][split_name] = _scores(ground_model, ground_scaled[split_name], batch, device)
        scores["all_sensor_lstm"][split_name] = _scores(all_model, all_scaled[split_name], batch, device)
        scores["simple_rule"][split_name] = _simple_rule_scores(all_unscaled[split_name], selected)
        scores["logistic_regression"][split_name] = logistic.predict_proba(all_scaled[split_name].x[:, -1, :])[:, 1]

    report = {"warnings": [
        "가상 센서 생성 규칙에서의 lightning_state 전환 예측 실험이며 실제 낙뢰 예측 성능이 아님",
        "누설전류 1mA와 제한소자 온도 25℃는 측정 범위 최솟값과 같아 거의 모든 유효값에서 기준 도달이며 예측 정보가 없을 수 있음",
        "상대습도 60%는 기업 제공 기준값일 뿐 낙뢰 발생의 절대 기준으로 사용하지 않음"
    ], "device": str(device), "models": {}}
    chosen = {}
    for model_name, split_scores in scores.items():
        threshold, table = _threshold_table(all_unscaled["validation"].y, split_scores["validation"], config["training"]["threshold_candidates"])
        chosen[model_name] = threshold
        report["models"][model_name] = {"selected_on_validation": threshold, "threshold_tables": {"validation": table}, "splits": {}}
        for split_name in ("validation", "test", "hard_test"):
            data = all_unscaled[split_name]
            report["models"][model_name]["splits"][split_name] = _model_report(data.y, split_scores[split_name], data.metadata, threshold)
            if split_name != "validation":
                report["models"][model_name]["threshold_tables"][split_name] = [
                    classification_metrics(data.y, split_scores[split_name], candidate)
                    for candidate in config["training"]["threshold_candidates"]
                ]
            if model_name == "all_sensor_lstm":
                table_out = data.metadata.copy(); table_out["score"] = split_scores[split_name]
                table_out.to_csv(output / f"all_sensor_predictions_{split_name}.csv", index=False)

    torch.save(_checkpoint(ground_model, config, chosen["ground_only_lstm"], ground_features), output / "ground_only_lstm.pt")
    torch.save(_checkpoint(all_model, config, chosen["all_sensor_lstm"], selected), output / "all_sensor_lstm.pt")
    joblib.dump(logistic, output / "logistic_regression.joblib")
    save_loss_plot(ground_history, output / "ground_only_loss_curve.png"); save_loss_plot(all_history, output / "all_sensor_loss_curve.png")
    warning_features = [name for name in constants if name.endswith("threshold_reached")]
    feature_audit = {"candidate_features": candidates, "selected_features": selected, "ground_only_features": ground_features,
                     "constant_features_removed": constants, "constant_threshold_features_warning": warning_features,
                     "warning": "누설전류/제한소자 온도 기준은 측정 범위 최솟값과 같아 기준 도달 특징이 상수일 수 있음"}
    write_json(output / "feature_audit.json", feature_audit)
    write_json(output / "comparison_metrics.json", report)
    write_json(output / "data_summary.json", _summary(all_unscaled))
    write_json(output / "split_coverage.json", split_coverage)
    write_json(output / "scenario_splits.json", {name: sorted(ids) for name, ids in splits.items()})
    write_json(output / "sensor_columns.json", {"raw_sensor_columns": [*CONTINUOUS_SENSORS, TARGET_COLUMN], "target_only": TARGET_COLUMN})
    write_json(output / "permutation_importance.json", _permutation_importance(all_model, all_scaled["validation"], selected, config, device))
    saved_config = copy.deepcopy(config); write_json(output / "resolved_config.json", saved_config)
    return output


def predict_all_sensors(raw_path: Path, artifact_dir: Path, config: dict, sampling_profile: str, scenario_id: str | None = None) -> dict:
    raw = pd.read_csv(raw_path, parse_dates=["timestamp"]); aggregated = aggregate_all_sensors(raw, config, sampling_profile)
    scenario_id = scenario_id or str(aggregated["scenario_id"].iloc[-1])
    group = aggregated[aggregated["scenario_id"] == scenario_id].sort_values("interval_end_second")
    if int(group[TARGET_COLUMN].iloc[-1]) == 1:
        return {"scenario_id": scenario_id, "status": "current_H_state", "prediction_score": None}
    checkpoint = torch.load(artifact_dir / "all_sensor_lstm.pt", map_location="cpu", weights_only=True)
    features = checkpoint["features"]; steps = round(config["experimental_assumptions"]["history_seconds"] / config["experimental_assumptions"]["model_interval_seconds"])
    latest = group.tail(steps)
    if len(latest) != steps or not np.isfinite(latest[features]).all().all(): raise ValueError("연속된 완료 입력 이력이 부족합니다.")
    scaler = joblib.load(artifact_dir / "all_sensor_scaler.joblib")
    x = scaler.transform(latest[features].to_numpy()).astype(np.float32)[None]
    model = LSTMClassifier(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state"]); model.eval()
    with torch.no_grad(): score = float(torch.sigmoid(model(torch.from_numpy(x))).item())
    return {"scenario_id": scenario_id, "status": "future_synthetic_L_to_H_transition_experiment", "prediction_score": score,
            "classification_threshold": checkpoint["classification_threshold"], "predicted_label": int(score >= checkpoint["classification_threshold"]),
            "note": "가상 lightning_state 전환 점수이며 실제 낙뢰 확률이 아닙니다."}
