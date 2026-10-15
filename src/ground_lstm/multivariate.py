from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import WindowSet

CONTINUOUS_SENSORS = (
    "ground_potential_a", "ground_potential_b", "leakage_current",
    "limiting_temperature_a", "limiting_temperature_b", "limiting_temperature_c",
    "relative_humidity", "ambient_temperature", "input_voltage",
)
GROUND_SENSORS = ("ground_potential_a", "ground_potential_b")
TARGET_COLUMN = "lightning_state"
PATTERNS = (
    "all_stable",
    "ground_rise_then_h",
    "leakage_rise_then_h",
    "humidity_cross_no_h",
    "temperature_rise_no_h",
    "input_voltage_fluctuation_no_h",
    "multi_sensor_then_h",
    "multi_sensor_approach_recover_no_h",
    "sudden_h_without_precursor",
    "transient_sensor_spike_no_h",
)
POSITIVE_PATTERNS = {
    "ground_rise_then_h", "leakage_rise_then_h", "multi_sensor_then_h", "sudden_h_without_precursor"
}


def load_all_sensor_config(path: str | Path | None = None) -> dict:
    import json
    default = Path(__file__).resolve().parents[2] / "configs" / "all_sensors.json"
    with Path(path or default).open(encoding="utf-8") as handle:
        return json.load(handle)


def _ramp_pulse(t: np.ndarray, start: float, rise: float, hold: float, amplitude: float) -> np.ndarray:
    up = np.clip((t - start) / max(rise, 0.1), 0, 1)
    down = np.clip((start + rise + hold + rise - t) / max(rise, 0.1), 0, 1)
    return amplitude * np.minimum(up, down)


def _make_latent(pattern: str, t: np.ndarray, event_time: float, rng: np.random.Generator, noise_multiplier: float, config: dict) -> dict[str, np.ndarray]:
    ambient = rng.uniform(8, 28) + 1.5 * np.sin(t / rng.uniform(35, 65))
    values = {
        "ground_potential_a": rng.uniform(0.35, 0.85) + rng.normal(0, .015 * noise_multiplier, len(t)),
        "ground_potential_b": rng.uniform(0.4, 0.95) + rng.normal(0, .018 * noise_multiplier, len(t)),
        "leakage_current": rng.uniform(.0012, .0035) + rng.normal(0, .00008 * noise_multiplier, len(t)),
        "limiting_temperature_a": ambient + rng.uniform(8, 18) + rng.normal(0, .08 * noise_multiplier, len(t)),
        "limiting_temperature_b": ambient + rng.uniform(7, 17) + rng.normal(0, .08 * noise_multiplier, len(t)),
        "limiting_temperature_c": ambient + rng.uniform(9, 19) + rng.normal(0, .08 * noise_multiplier, len(t)),
        "relative_humidity": rng.uniform(35, 55) + 2 * np.sin(t / rng.uniform(25, 50)) + rng.normal(0, .15 * noise_multiplier, len(t)),
        "ambient_temperature": ambient + rng.normal(0, .05 * noise_multiplier, len(t)),
        "input_voltage": config["experimental_assumptions"]["input_voltage_demo_center"] + rng.normal(0, 2.0 * noise_multiplier, len(t)),
    }
    state = np.zeros(len(t), dtype=np.int8)
    if pattern in POSITIVE_PATTERNS:
        h_duration = rng.uniform(2.0, 5.5)
        state[(t >= event_time) & (t < event_time + h_duration)] = 1

    precursor = event_time - rng.uniform(12, 25)
    rise = rng.uniform(7, 16)
    hold = rng.uniform(3, 10)
    lag = rng.uniform(-3, 4)
    if pattern == "ground_rise_then_h":
        values["ground_potential_a"] += _ramp_pulse(t, precursor, rise, hold, rng.uniform(1.7, 3.0))
        if rng.random() < .75:
            values["ground_potential_b"] += _ramp_pulse(t, precursor + lag, rise * 1.1, hold, rng.uniform(1.3, 2.7))
    elif pattern == "leakage_rise_then_h":
        values["leakage_current"] += _ramp_pulse(t, precursor, rise, hold, rng.uniform(.006, .025))
    elif pattern == "humidity_cross_no_h":
        values["relative_humidity"] += _ramp_pulse(t, precursor, rise, hold, rng.uniform(12, 28))
    elif pattern == "temperature_rise_no_h":
        selected = rng.choice(("limiting_temperature_a", "limiting_temperature_b", "limiting_temperature_c"), size=rng.integers(1, 4), replace=False)
        for index, sensor in enumerate(selected):
            values[sensor] += _ramp_pulse(t, precursor + index * rng.uniform(0, 3), rise, hold, rng.uniform(15, 38))
    elif pattern == "input_voltage_fluctuation_no_h":
        active = (t >= precursor) & (t <= precursor + rise + hold)
        values["input_voltage"][active] += rng.uniform(50, 180) * np.sin((t[active] - precursor) * rng.uniform(.8, 1.8))
    elif pattern == "multi_sensor_then_h":
        values["ground_potential_a"] += _ramp_pulse(t, precursor, rise, hold, rng.uniform(1.5, 2.8))
        values["leakage_current"] += _ramp_pulse(t, precursor + lag, rise, hold, rng.uniform(.005, .018))
        values["relative_humidity"] += _ramp_pulse(t, precursor - lag, rise * 1.2, hold, rng.uniform(8, 20))
        values["limiting_temperature_b"] += _ramp_pulse(t, precursor + 2, rise, hold, rng.uniform(10, 28))
    elif pattern == "multi_sensor_approach_recover_no_h":
        values["ground_potential_b"] += _ramp_pulse(t, precursor, rise, hold, max(.2, 1.85 - float(values["ground_potential_b"][0])))
        values["relative_humidity"] += _ramp_pulse(t, precursor + lag, rise, hold, max(2, 58 - float(values["relative_humidity"][0])))
        values["leakage_current"] += _ramp_pulse(t, precursor - lag, rise, hold, rng.uniform(.001, .006))
    elif pattern == "transient_sensor_spike_no_h":
        center = event_time - rng.uniform(5, 18)
        spike = np.exp(-.5 * ((t - center) / rng.uniform(.25, .8)) ** 2)
        values["ground_potential_a"] += spike * rng.uniform(2.0, 4.0)
        values["leakage_current"] += spike * rng.uniform(.005, .02)
        if rng.random() < .5:
            values["relative_humidity"] += spike * rng.uniform(8, 18)

    for sensor, series in values.items():
        low, high = config["company_provided"][sensor]["range"]
        values[sensor] = np.clip(series, low, high)
    values[TARGET_COLUMN] = state
    return values


def generate_all_sensor_dataset(config: dict, size_profile: str = "small", sampling_profile: str = "demo_profile") -> pd.DataFrame:
    settings = config["generation"][size_profile]
    intervals = config["sampling_profiles"][sampling_profile]
    base_ms = config["experimental_assumptions"]["raw_base_interval_ms"]
    master = np.random.SeedSequence(config["project"]["seed"])
    total = len(PATTERNS) * (settings["scenarios_per_pattern"] + settings["hard_scenarios_per_pattern"])
    child_seeds = master.spawn(total)
    frames, seed_index = [], 0
    for pattern in PATTERNS:
        for difficulty, count in (("normal", settings["scenarios_per_pattern"]), ("hard", settings["hard_scenarios_per_pattern"])):
            for number in range(count):
                seed = int(child_seeds[seed_index].generate_state(1)[0]); seed_index += 1
                rng = np.random.default_rng(seed)
                duration = settings["duration_seconds"]
                elapsed_ms = np.arange(0, duration * 1000, base_ms, dtype=np.int64)
                t = elapsed_ms / 1000
                event_time = rng.uniform(max(72, duration * .52), duration - 18)
                noise_range = config["generation"][f"{difficulty}_noise_multiplier"]
                latent = _make_latent(pattern, t, event_time, rng, rng.uniform(*noise_range), config)
                origin = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=seed % 3000)
                data = {
                    "scenario_id": f"{difficulty}-{pattern}-{number:03d}",
                    "timestamp": pd.to_datetime([origin + timedelta(milliseconds=int(x)) for x in elapsed_ms], utc=True),
                    "elapsed_ms": elapsed_ms,
                }
                for sensor in (*CONTINUOUS_SENSORS, TARGET_COLUMN):
                    interval = intervals[sensor]
                    observed = elapsed_ms % interval == 0
                    series = latent[sensor].astype(float)
                    data[sensor] = np.where(observed, series, np.nan)
                data.update({
                    "pattern": pattern, "generation_seed": seed, "difficulty": difficulty,
                    "sampling_profile": sampling_profile,
                    "relationship_source": config["project"]["relationship_source"],
                })
                frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def _thresholds(config: dict) -> dict[str, float]:
    company = config["company_provided"]
    return {
        "ground_potential_a": config["experimental_assumptions"]["ground_potential_threshold_v"],
        "ground_potential_b": config["experimental_assumptions"]["ground_potential_threshold_v"],
        "leakage_current": company["leakage_current"]["threshold"],
        "limiting_temperature_a": company["limiting_temperature_a"]["threshold"],
        "limiting_temperature_b": company["limiting_temperature_b"]["threshold"],
        "limiting_temperature_c": company["limiting_temperature_c"]["threshold"],
        "relative_humidity": company["relative_humidity"]["threshold"],
    }


def all_feature_names(config: dict) -> list[str]:
    names = []
    for sensor in CONTINUOUS_SENSORS:
        names.extend(f"{sensor}_{suffix}" for suffix in ("current", "mean", "max", "min", "std", "range", "delta", "rolling_mean", "slope"))
        if sensor in _thresholds(config):
            names.extend((f"{sensor}_distance_to_threshold", f"{sensor}_threshold_reached"))
    names.extend(f"{sensor}_minus_ambient_temperature" for sensor in ("limiting_temperature_a", "limiting_temperature_b", "limiting_temperature_c"))
    if config["company_provided"]["input_voltage"]["rated_voltage"] is not None:
        names.append("input_voltage_distance_to_rated")
    return names


def aggregate_all_sensors(raw: pd.DataFrame, config: dict, sampling_profile: str) -> pd.DataFrame:
    interval_ms = round(config["experimental_assumptions"]["model_interval_seconds"] * 1000)
    rolling = round(config["experimental_assumptions"]["rolling_seconds"] * 1000 / interval_ms)
    slope_steps = round(config["experimental_assumptions"]["slope_seconds"] * 1000 / interval_ms)
    thresholds = _thresholds(config)
    pieces = []
    for scenario_id, source in raw.groupby("scenario_id", sort=False):
        source = source.sort_values("elapsed_ms").copy()
        source["bin"] = (source["elapsed_ms"] // interval_ms).astype(int)
        held = source[list(CONTINUOUS_SENSORS)].ffill()
        held["bin"] = source["bin"].to_numpy()
        rows = pd.DataFrame(index=sorted(source["bin"].unique()))
        grouped = held.groupby("bin")
        for sensor in CONTINUOUS_SENSORS:
            series = grouped[sensor]
            rows[f"{sensor}_current"] = series.last()
            rows[f"{sensor}_mean"] = series.mean()
            rows[f"{sensor}_max"] = series.max()
            rows[f"{sensor}_min"] = series.min()
            rows[f"{sensor}_std"] = series.std(ddof=0)
            rows[f"{sensor}_range"] = rows[f"{sensor}_max"] - rows[f"{sensor}_min"]
            rows[f"{sensor}_delta"] = rows[f"{sensor}_current"].diff()
            rows[f"{sensor}_rolling_mean"] = rows[f"{sensor}_current"].rolling(rolling, min_periods=1).mean()
            rows[f"{sensor}_slope"] = rows[f"{sensor}_current"].diff(slope_steps) / max(slope_steps, 1)
            if sensor in thresholds:
                rows[f"{sensor}_distance_to_threshold"] = thresholds[sensor] - rows[f"{sensor}_current"]
                rows[f"{sensor}_threshold_reached"] = (rows[f"{sensor}_current"] >= thresholds[sensor]).astype(float)
        for sensor in ("limiting_temperature_a", "limiting_temperature_b", "limiting_temperature_c"):
            rows[f"{sensor}_minus_ambient_temperature"] = rows[f"{sensor}_current"] - rows["ambient_temperature_current"]
        rated = config["company_provided"]["input_voltage"]["rated_voltage"]
        if rated is not None:
            rows["input_voltage_distance_to_rated"] = rows["input_voltage_current"] - rated
        lightning = source.groupby("bin")[TARGET_COLUMN].max().reindex(rows.index)
        rows[TARGET_COLUMN] = lightning.astype(int)
        rows["lightning_transition"] = ((rows[TARGET_COLUMN] == 1) & (rows[TARGET_COLUMN].shift(fill_value=0) == 0)).astype(int)
        # Consolidate the many feature columns before adding audit metadata.
        rows = rows.copy()
        rows["scenario_id"] = scenario_id
        rows["interval_end_second"] = (rows.index.to_numpy() + 1) * interval_ms / 1000
        origin = pd.to_datetime(source["timestamp"].iloc[0], utc=True)
        rows["timestamp"] = origin + pd.to_timedelta(rows["interval_end_second"], unit="s")
        for column in ("pattern", "generation_seed", "difficulty", "relationship_source"):
            rows[column] = source[column].iloc[0]
        rows["sampling_profile"] = sampling_profile
        pieces.append(rows.reset_index(drop=True))
    return pd.concat(pieces, ignore_index=True)


def split_all_sensor_scenarios(aggregated: pd.DataFrame, config: dict) -> dict[str, set[str]]:
    rng = np.random.default_rng(config["project"]["seed"])
    meta = aggregated[["scenario_id", "pattern", "difficulty"]].drop_duplicates()
    result = {"train": set(), "validation": set(), "test": set(), "hard_test": set(meta.loc[meta["difficulty"] == "hard", "scenario_id"])}
    for pattern, group in meta[meta["difficulty"] == "normal"].groupby("pattern"):
        ids = group["scenario_id"].to_numpy().copy(); rng.shuffle(ids)
        count = len(ids); n_train = max(1, round(count * config["split"]["train"]))
        remaining = count - n_train; n_val = max(1, remaining // 2)
        if remaining - n_val < 1: n_train -= 1; remaining += 1
        result["train"].update(ids[:n_train]); result["validation"].update(ids[n_train:n_train + n_val]); result["test"].update(ids[n_train + n_val:])
    return result


def make_all_sensor_windows(frame: pd.DataFrame, scenario_ids: set[str], config: dict, features: list[str]) -> WindowSet:
    exp = config["experimental_assumptions"]
    step = exp["model_interval_seconds"]
    history = round(exp["history_seconds"] / step); horizon = round(exp["future_horizon_seconds"] / step)
    xs, ys, metadata = [], [], []
    for scenario_id in sorted(scenario_ids):
        group = frame[frame["scenario_id"] == scenario_id].sort_values("interval_end_second").reset_index(drop=True)
        for end in range(history - 1, len(group) - horizon):
            current = group.iloc[end]
            if int(current[TARGET_COLUMN]) == 1:
                continue
            window = group.iloc[end - history + 1:end + 1]
            future = group.iloc[end + 1:end + horizon + 1]
            if len(future) != horizon or not np.allclose(np.diff(window["interval_end_second"]), step) or not np.allclose(np.diff(future["interval_end_second"]), step):
                continue
            values = window[features].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                continue
            label = int(future["lightning_transition"].any())
            xs.append(values); ys.append(label)
            metadata.append({
                "scenario_id": scenario_id, "pattern": current["pattern"], "difficulty": current["difficulty"],
                "window_end_second": float(current["interval_end_second"]), "label": label,
                "current_lightning_state": int(current[TARGET_COLUMN]),
            })
    empty_shape = (0, history, len(features))
    return WindowSet(np.stack(xs) if xs else np.empty(empty_shape, dtype=np.float32), np.asarray(ys, dtype=np.int64), pd.DataFrame(metadata))


def find_constant_features(train: WindowSet, features: list[str], tolerance: float) -> list[str]:
    flat = train.x.reshape(-1, train.x.shape[-1])
    span = np.nanmax(flat, axis=0) - np.nanmin(flat, axis=0)
    return [name for name, value in zip(features, span) if value <= tolerance]


def select_features(dataset: WindowSet, all_features: list[str], selected: list[str]) -> WindowSet:
    indices = [all_features.index(name) for name in selected]
    return WindowSet(dataset.x[:, :, indices], dataset.y, dataset.metadata.copy())


def validate_split_coverage(aggregated: pd.DataFrame, splits: dict[str, set[str]]) -> dict:
    result = {}
    positive_patterns = POSITIVE_PATTERNS
    for name, ids in splits.items():
        meta = aggregated[aggregated["scenario_id"].isin(ids)][["scenario_id", "pattern"]].drop_duplicates()
        has_event = meta["pattern"].isin(positive_patterns)
        result[name] = {"patterns": sorted(meta["pattern"].unique()), "positive_scenarios": int(has_event.sum()), "negative_scenarios": int((~has_event).sum())}
        if not has_event.any() or not (~has_event).any():
            raise ValueError(f"{name} 분할에 H 발생 또는 미발생 시나리오가 없습니다.")
    return result
