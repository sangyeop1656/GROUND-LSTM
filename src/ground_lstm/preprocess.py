from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SENSORS = ("ground_potential_a", "ground_potential_b")
STATS = ("mean", "max", "min", "std", "range")


def feature_names() -> list[str]:
    return [f"{sensor}_{stat}" for sensor in SENSORS for stat in STATS] + [
        item for sensor in SENSORS for item in (
            f"{sensor}_delta_mean", f"{sensor}_rolling_mean", f"{sensor}_distance_to_threshold"
        )
    ]


def aggregate_raw(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    exp, prep = config["experimental_assumptions"], config["preprocessing"]
    interval_seconds = exp["model_interval_seconds"]
    bin_ms = round(interval_seconds * 1000)
    expected = round(bin_ms / exp["raw_interval_ms"])
    minimum = int(np.ceil(expected * prep["minimum_raw_coverage"]))
    parts = []
    for scenario_id, group in raw.groupby("scenario_id", sort=False):
        group = group.sort_values("elapsed_ms").copy()
        group["bin"] = (group["elapsed_ms"] // bin_ms).astype(int)
        # A bin contains [start, end), and is labelled by its completed interval end.
        agg_map = {}
        for sensor in SENSORS:
            agg_map[sensor] = ["mean", "max", "min", "std", "count"]
        values = group.groupby("bin").agg(agg_map)
        values.columns = [f"{sensor}_{stat}" for sensor, stat in values.columns]
        valid = np.ones(len(values), dtype=bool)
        for sensor in SENSORS:
            valid &= values[f"{sensor}_count"].to_numpy() >= minimum
            values[f"{sensor}_range"] = values[f"{sensor}_max"] - values[f"{sensor}_min"]
        values = values.loc[valid].copy()
        if values.empty:
            continue
        values["scenario_id"] = scenario_id
        values["interval_end_second"] = (values.index.to_numpy() + 1) * interval_seconds
        origin = pd.to_datetime(group["timestamp"].iloc[0], utc=True)
        values["timestamp"] = origin + pd.to_timedelta(values["interval_end_second"], unit="s")
        for column in ("pattern", "generation_seed", "difficulty"):
            values[column] = group[column].iloc[0] if column in group else "unknown"
        threshold = exp["threshold_v"]
        operator = exp["threshold_operator"]
        if operator not in (">=", ">"):
            raise ValueError("threshold_operator는 '>=' 또는 '>'만 지원합니다.")
        values["current_exceed"] = False
        for sensor in SENSORS:
            comparison = values[f"{sensor}_max"] >= threshold if operator == ">=" else values[f"{sensor}_max"] > threshold
            values["current_exceed"] |= comparison
            values[f"{sensor}_delta_mean"] = values[f"{sensor}_mean"].diff()
            rolling_steps = max(1, round(prep["rolling_mean_seconds"] / interval_seconds))
            values[f"{sensor}_rolling_mean"] = values[f"{sensor}_mean"].rolling(
                rolling_steps, min_periods=1
            ).mean()
            values[f"{sensor}_distance_to_threshold"] = threshold - values[f"{sensor}_max"]
        values["gap_from_previous"] = values["interval_end_second"].diff().fillna(1)
        parts.append(values.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def split_scenarios(aggregated: pd.DataFrame, config: dict) -> dict[str, set[str]]:
    meta = aggregated[["scenario_id", "pattern", "difficulty"]].drop_duplicates()
    hard = set(meta.loc[meta["difficulty"] == "hard", "scenario_id"])
    normal = meta[meta["difficulty"] != "hard"]
    split = config["split"]
    train, temp = train_test_split(
        normal, train_size=split["train"], random_state=config["project"]["seed"],
        stratify=normal["pattern"],
    )
    relative_val = split["validation"] / (split["validation"] + split["test"])
    validation, test = train_test_split(
        temp, train_size=relative_val, random_state=config["project"]["seed"] + 1,
        stratify=temp["pattern"] if temp["pattern"].value_counts().min() >= 2 else None,
    )
    return {
        "train": set(train["scenario_id"]), "validation": set(validation["scenario_id"]),
        "test": set(test["scenario_id"]), "hard_test": hard,
    }


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


def make_windows(frame: pd.DataFrame, scenario_ids: set[str], config: dict) -> WindowSet:
    exp, prep = config["experimental_assumptions"], config["preprocessing"]
    interval = exp["model_interval_seconds"]
    history = round(exp["history_seconds"] / interval)
    horizon = round(exp["future_horizon_seconds"] / interval)
    if history * interval != exp["history_seconds"] or horizon * interval != exp["future_horizon_seconds"]:
        raise ValueError("history_seconds와 future_horizon_seconds는 model_interval_seconds의 배수여야 합니다.")
    columns = feature_names()
    xs, ys, rows = [], [], []
    for scenario_id in sorted(scenario_ids):
        group = frame[frame["scenario_id"] == scenario_id].sort_values("interval_end_second").reset_index(drop=True)
        for end in range(history - 1, len(group) - horizon):
            current = group.iloc[end]
            if bool(current["current_exceed"]):
                continue
            window = group.iloc[end - history + 1:end + 1]
            future = group.iloc[end + 1:end + horizon + 1]
            current_time = float(current["interval_end_second"])
            expected_seconds = current_time - np.arange(history - 1, -1, -1) * interval
            if not np.allclose(window["interval_end_second"].to_numpy(), expected_seconds):
                continue
            expected_future = current_time + np.arange(1, horizon + 1) * interval
            if not np.allclose(future["interval_end_second"].to_numpy(), expected_future):
                continue
            if window["gap_from_previous"].iloc[1:].max() > prep["exclude_gap_longer_than_seconds"]:
                continue
            values = window[columns].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                continue
            label = int(future["current_exceed"].any())
            slope_steps = min(5, len(window) - 1)
            xs.append(values); ys.append(label)
            rows.append({
                "scenario_id": scenario_id, "pattern": current["pattern"],
                "window_end_second": float(current["interval_end_second"]),
                "window_end_timestamp": current["timestamp"], "label": label,
                "current_exceed": False,
                "current_a_max": float(current["ground_potential_a_max"]),
                "current_b_max": float(current["ground_potential_b_max"]),
                "recent_a_slope": float((window["ground_potential_a_mean"].iloc[-1] - window["ground_potential_a_mean"].iloc[-1 - slope_steps]) / slope_steps),
                "recent_b_slope": float((window["ground_potential_b_mean"].iloc[-1] - window["ground_potential_b_mean"].iloc[-1 - slope_steps]) / slope_steps),
            })
    shape = (0, history, len(columns)) if not xs else None
    return WindowSet(np.empty(shape, dtype=np.float32) if shape else np.stack(xs), np.asarray(ys, dtype=np.int64), pd.DataFrame(rows))


def fit_and_apply_scaler(train: WindowSet, others: dict[str, WindowSet]) -> tuple[StandardScaler, WindowSet, dict[str, WindowSet]]:
    scaler = StandardScaler().fit(train.x.reshape(-1, train.x.shape[-1]))
    def transform(dataset: WindowSet) -> WindowSet:
        if len(dataset.x) == 0:
            return dataset
        shape = dataset.x.shape
        return WindowSet(scaler.transform(dataset.x.reshape(-1, shape[-1])).reshape(shape).astype(np.float32), dataset.y, dataset.metadata)
    return scaler, transform(train), {name: transform(dataset) for name, dataset in others.items()}
