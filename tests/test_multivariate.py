from __future__ import annotations

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from ground_lstm.model import LSTMClassifier
from ground_lstm.multivariate import (CONTINUOUS_SENSORS, TARGET_COLUMN,
                                      aggregate_all_sensors, all_feature_names,
                                      find_constant_features, generate_all_sensor_dataset,
                                      load_all_sensor_config, make_all_sensor_windows,
                                      split_all_sensor_scenarios, validate_split_coverage)
from ground_lstm.multivariate_pipeline import predict_all_sensors
from ground_lstm.preprocess import WindowSet


@pytest.fixture(scope="module")
def generated():
    config = load_all_sensor_config(); config = copy.deepcopy(config)
    config["generation"]["small"]["duration_seconds"] = 100
    frame = generate_all_sensor_dataset(config, "small", "demo_profile")
    return config, frame


def test_all_sensor_values_ranges_and_columns(generated):
    config, frame = generated
    assert set((*CONTINUOUS_SENSORS, TARGET_COLUMN)).issubset(frame.columns)
    for sensor in CONTINUOUS_SENSORS:
        values = frame[sensor].dropna(); low, high = config["company_provided"][sensor]["range"]
        assert values.between(low, high).all(), sensor
    assert set(frame[TARGET_COLUMN].dropna().unique()) <= {0, 1}


def test_sampling_intervals_are_applied(generated):
    config, frame = generated; one = frame[frame["scenario_id"] == frame["scenario_id"].iloc[0]]
    intervals = config["sampling_profiles"]["demo_profile"]
    for sensor in (*CONTINUOUS_SENSORS, TARGET_COLUMN):
        times = one.loc[one[sensor].notna(), "elapsed_ms"].to_numpy()
        assert len(times) > 1
        assert np.all(np.diff(times) == intervals[sensor]), sensor


def test_sampling_profiles_keep_uncertain_periods_separate(generated):
    config, _ = generated
    demo = config["sampling_profiles"]["demo_profile"]
    literal = config["sampling_profiles"]["company_literal_profile"]
    assert demo["relative_humidity"] == demo["ambient_temperature"] == 5000
    assert literal["relative_humidity"] == literal["ambient_temperature"] == 3_600_000
    assert config["company_provided"]["relative_humidity"]["sampling_interval_ms"] is None
    assert config["company_provided"]["ambient_temperature"]["sampling_interval_ms"] is None


def test_lightning_and_future_information_never_enter_features(generated):
    config, _ = generated; features = all_feature_names(config)
    assert features
    assert all("lightning" not in name and "future" not in name and "transition" not in name for name in features)


def test_constant_threshold_features_are_detected():
    features = ["leakage_current_threshold_reached", "ground_potential_a_current"]
    x = np.zeros((3, 4, 2), dtype=np.float32); x[:, :, 0] = 1; x[:, :, 1] = np.arange(4)
    data = WindowSet(x, np.array([0, 1, 0]), pd.DataFrame())
    assert find_constant_features(data, features, 1e-12) == ["leakage_current_threshold_reached"]


def test_each_split_has_positive_and_negative_scenarios(generated):
    config, raw = generated
    aggregated = aggregate_all_sensors(raw, config, "demo_profile")
    splits = split_all_sensor_scenarios(aggregated, config)
    coverage = validate_split_coverage(aggregated, splits)
    for item in coverage.values():
        assert item["positive_scenarios"] > 0 and item["negative_scenarios"] > 0
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]: assert splits[left].isdisjoint(splits[right])


def test_future_transition_boundary_current_h_and_tail_exclusion(generated):
    config, raw = generated; config = copy.deepcopy(config)
    config["experimental_assumptions"]["history_seconds"] = 10
    aggregated = aggregate_all_sensors(raw, config, "demo_profile")
    features = all_feature_names(config)
    scenario = next(item for item in aggregated["scenario_id"].unique() if "ground_rise_then_h" in item)
    data = make_all_sensor_windows(aggregated, {scenario}, config, features)
    assert (data.metadata["current_lightning_state"] == 0).all()
    assert data.metadata["label"].sum() > 0
    assert data.metadata["window_end_second"].max() <= aggregated[aggregated["scenario_id"] == scenario]["interval_end_second"].max() - config["experimental_assumptions"]["future_horizon_seconds"]


def test_future_sensor_changes_cannot_change_past_input_window(generated):
    config, raw = generated; config = copy.deepcopy(config)
    config["experimental_assumptions"]["history_seconds"] = 10
    aggregated = aggregate_all_sensors(raw, config, "demo_profile")
    scenario = next(item for item in aggregated["scenario_id"].unique() if "all_stable" in item)
    features = all_feature_names(config)
    original = make_all_sensor_windows(aggregated, {scenario}, config, features)
    changed = aggregated.copy()
    future_mask = (changed["scenario_id"] == scenario) & (changed["interval_end_second"] > 50)
    changed.loc[future_mask, [name for name in features if "ground_potential_a" in name]] = 49.0
    modified = make_all_sensor_windows(changed, {scenario}, config, features)
    left = original.x[original.metadata["window_end_second"].to_numpy() == 50]
    right = modified.x[modified.metadata["window_end_second"].to_numpy() == 50]
    assert left.shape == right.shape == (1, 10, len(features))
    assert np.array_equal(left, right)


def test_saved_full_sensor_model_can_reload_and_predict(tmp_path, generated):
    config, raw = generated; aggregated = aggregate_all_sensors(raw, config, "demo_profile")
    scenario = next(item for item in aggregated["scenario_id"].unique() if "all_stable" in item)
    features = all_feature_names(config)
    latest = aggregated[aggregated["scenario_id"] == scenario].tail(config["experimental_assumptions"]["history_seconds"])
    variable = [name for name in features if np.isfinite(latest[name]).all()]
    scaler = StandardScaler().fit(latest[variable].to_numpy()); joblib.dump(scaler, tmp_path / "all_sensor_scaler.joblib")
    model = LSTMClassifier(len(variable), hidden_size=8)
    torch.save({"model_state": model.state_dict(), "input_size": len(variable), "hidden_size": 8, "num_layers": 1,
                "dropout": 0.0, "classification_threshold": .5, "features": variable, "history_seconds": 60}, tmp_path / "all_sensor_lstm.pt")
    path = tmp_path / "raw.csv"; raw.to_csv(path, index=False)
    result = predict_all_sensors(path, tmp_path, config, "demo_profile", scenario)
    assert result["status"] == "future_synthetic_L_to_H_transition_experiment"
    assert 0 <= result["prediction_score"] <= 1
