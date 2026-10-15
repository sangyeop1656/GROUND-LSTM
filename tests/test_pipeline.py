from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch

from ground_lstm.config import load_config
from ground_lstm.generate import generate_dataset
from ground_lstm.model import LSTMClassifier
from ground_lstm.pipeline import load_model
from ground_lstm.preprocess import (SENSORS, WindowSet, aggregate_raw, feature_names,
                                    fit_and_apply_scaler, make_windows, split_scenarios)


def test_generated_values_stay_inside_company_range():
    config = load_config()
    config["generation"]["small"] = {"scenarios_per_pattern": 2, "duration_seconds": 80, "hard_scenarios_per_pattern": 1}
    frame = generate_dataset(config, "small")
    for sensor in SENSORS:
        assert frame[sensor].between(0, 50).all()
    assert {"scenario_id", "timestamp", "pattern", "generation_seed"}.issubset(frame.columns)


def _raw_two_seconds() -> pd.DataFrame:
    values = np.arange(20, dtype=float)
    return pd.DataFrame({
        "scenario_id": "s1", "timestamp": pd.date_range("2026-01-01", periods=20, freq="100ms", tz="UTC"),
        "elapsed_ms": np.arange(20) * 100, "ground_potential_a": values,
        "ground_potential_b": values[::-1], "pattern": "unit", "generation_seed": 1, "difficulty": "normal",
    })


def test_100ms_to_1s_aggregation_is_exact_and_end_labeled():
    frame = aggregate_raw(_raw_two_seconds(), load_config())
    assert frame["interval_end_second"].tolist() == [1, 2]
    assert frame.loc[0, "ground_potential_a_mean"] == 4.5
    assert frame.loc[0, "ground_potential_a_max"] == 9
    assert frame.loc[0, "ground_potential_a_min"] == 0
    assert np.isclose(frame.loc[0, "ground_potential_a_std"], np.std(np.arange(10), ddof=1))
    assert frame.loc[0, "ground_potential_a_range"] == 9


def _aggregated_for_labels() -> tuple[pd.DataFrame, dict]:
    config = load_config(); config = copy.deepcopy(config)
    config["experimental_assumptions"]["history_seconds"] = 5
    config["experimental_assumptions"]["future_horizon_seconds"] = 10
    rows = []
    for second in range(1, 76):
        exceed = second == 70
        row = {"scenario_id": "labels", "pattern": "unit", "difficulty": "normal", "generation_seed": 1,
               "interval_end_second": second, "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(seconds=second),
               "current_exceed": exceed, "gap_from_previous": 1}
        for sensor in SENSORS:
            for stat in ("mean", "max", "min", "std", "range"):
                row[f"{sensor}_{stat}"] = 2.1 if exceed and stat in ("mean", "max") else 1.0
            row[f"{sensor}_delta_mean"] = 0.0
            row[f"{sensor}_rolling_mean"] = 1.0
            row[f"{sensor}_distance_to_threshold"] = -0.1 if exceed else 1.0
        rows.append(row)
    return pd.DataFrame(rows), config


def test_future_label_boundaries_current_exclusion_and_incomplete_tail():
    frame, config = _aggregated_for_labels()
    dataset = make_windows(frame, {"labels"}, config)
    by_end = dataset.metadata.set_index("window_end_second")
    assert by_end.loc[59, "label"] == 0
    assert by_end.loc[60, "label"] == 1  # event at the inclusive 10-second future boundary
    assert 70 not in by_end.index  # current exceedance is detection, not a new-event prediction
    assert by_end.index.max() == 65  # endpoints lacking all ten future seconds are excluded


def test_scenario_split_has_no_overlap_and_windows_never_cross_boundaries():
    config = load_config(); config = copy.deepcopy(config)
    config["generation"]["small"] = {"scenarios_per_pattern": 5, "duration_seconds": 80, "hard_scenarios_per_pattern": 1}
    aggregated = aggregate_raw(generate_dataset(config, "small"), config)
    splits = split_scenarios(aggregated, config)
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]: assert splits[left].isdisjoint(splits[right])
    config["experimental_assumptions"]["history_seconds"] = 10
    windows = make_windows(aggregated, splits["train"], config)
    assert set(windows.metadata["scenario_id"]) <= splits["train"]
    assert windows.x.shape[1] == 10


def test_scaler_is_fit_only_on_training_values():
    features = len(feature_names())
    train = WindowSet(np.zeros((2, 3, features), dtype=np.float32), np.array([0, 1]), pd.DataFrame())
    validation = WindowSet(np.full((1, 3, features), 100, dtype=np.float32), np.array([0]), pd.DataFrame())
    scaler, scaled_train, scaled = fit_and_apply_scaler(train, {"validation": validation})
    assert np.allclose(scaler.mean_, 0)
    assert np.allclose(scaled_train.x, 0)
    assert np.all(scaled["validation"].x > 0)


def test_lstm_shape_save_and_reload(tmp_path):
    model = LSTMClassifier(input_size=16, hidden_size=8)
    sample = torch.randn(4, 60, 16)
    assert model(sample).shape == (4,)
    path = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(), "input_size": 16, "hidden_size": 8,
                "num_layers": 1, "dropout": 0.0, "classification_threshold": 0.5, "history_seconds": 60}, path)
    restored, checkpoint = load_model(path)
    assert checkpoint["input_size"] == 16
    assert torch.allclose(model(sample), restored(sample))
