from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PATTERNS = (
    "stable_below",
    "gradual_rise_exceed",
    "approach_then_fall",
    "brief_exceed_recover",
    "sustained_exceed",
    "near_threshold_oscillation",
    "sudden_exceed",
)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    pattern: str
    seed: int
    duration_seconds: int
    difficulty: str


def _event_curve(pattern: str, t: np.ndarray, start: float, duration: float, amplitude: float) -> np.ndarray:
    x = np.zeros_like(t, dtype=float)
    if pattern == "stable_below":
        return x
    if pattern == "gradual_rise_exceed":
        ramp = np.clip((t - start) / max(duration, 0.1), 0, 1)
        x = amplitude * ramp
    elif pattern == "approach_then_fall":
        center = start + duration / 2
        x = amplitude * np.maximum(0, 1 - np.abs(t - center) / max(duration / 2, 0.1))
    elif pattern == "brief_exceed_recover":
        x = amplitude * np.exp(-0.5 * ((t - start) / max(duration / 5, 0.15)) ** 2)
    elif pattern == "sustained_exceed":
        rise = np.clip((t - start) / max(duration * 0.15, 0.2), 0, 1)
        fall = np.clip((start + duration - t) / max(duration * 0.15, 0.2), 0, 1)
        x = amplitude * np.minimum(rise, fall)
    elif pattern == "near_threshold_oscillation":
        active = (t >= start) & (t <= start + duration)
        x[active] = amplitude * (0.75 + 0.25 * np.sin((t[active] - start) * 2.1))
    elif pattern == "sudden_exceed":
        x[(t >= start) & (t < start + duration)] = amplitude
    return x


def generate_scenario(spec: ScenarioSpec, config: dict) -> pd.DataFrame:
    exp = config["experimental_assumptions"]
    gen = config["generation"]
    rng = np.random.default_rng(spec.seed)
    interval = exp["raw_interval_ms"] / 1000
    t = np.arange(0, spec.duration_seconds, interval)
    threshold = exp["threshold_v"]
    noise_range = gen[f"{spec.difficulty}_noise_range"]
    slope_range = gen[f"{spec.difficulty}_slope_range"]
    noise = rng.uniform(*noise_range)
    slope = rng.uniform(*slope_range)
    baseline_a = rng.uniform(0.35, 1.05)
    baseline_b = np.clip(baseline_a + rng.uniform(-0.25, 0.25), 0.2, 1.25)
    earliest = max(exp["history_seconds"] + 8, int(spec.duration_seconds * 0.42))
    latest = max(earliest + 1, spec.duration_seconds - exp["future_horizon_seconds"] - 12)
    start = rng.uniform(earliest, latest)
    duration = rng.uniform(3, min(32, max(4, spec.duration_seconds - start - 3)))
    target_amp = threshold - min(baseline_a, baseline_b)
    if spec.pattern == "gradual_rise_exceed":
        duration = np.clip(target_amp / slope, 18, 45)
        amplitude = target_amp + rng.uniform(0.25, 0.8)
    elif spec.pattern == "approach_then_fall":
        amplitude = max(0.1, threshold - max(baseline_a, baseline_b) - rng.uniform(0.08, 0.25))
    elif spec.pattern == "near_threshold_oscillation":
        amplitude = max(0.1, threshold - max(baseline_a, baseline_b) - rng.uniform(0.03, 0.12))
        duration = rng.uniform(18, 38)
    elif spec.pattern == "stable_below":
        amplitude = 0.0
    else:
        amplitude = target_amp + rng.uniform(0.35, 1.2)

    # Sometimes only one channel changes; otherwise B starts with an independent lag/amplitude.
    mode = rng.choice(("a_only", "b_only", "both"), p=(0.22, 0.22, 0.56))
    lag = rng.uniform(-3.5, 4.5)
    factor_b = rng.uniform(0.72, 1.16)
    event_a = _event_curve(spec.pattern, t, start, duration, amplitude) if mode != "b_only" else 0.0
    event_b = _event_curve(spec.pattern, t, start + lag, duration * rng.uniform(0.85, 1.2), amplitude * factor_b) if mode != "a_only" else 0.0
    drift_a = rng.normal(0, noise * 0.035, len(t)).cumsum()
    drift_b = rng.normal(0, noise * 0.035, len(t)).cumsum()
    a = np.clip(baseline_a + event_a + drift_a + rng.normal(0, noise, len(t)), 0, 50)
    b = np.clip(baseline_b + event_b + drift_b + rng.normal(0, noise * rng.uniform(0.8, 1.25), len(t)), 0, 50)
    origin = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=spec.seed % 3000)
    timestamps = [origin + timedelta(seconds=float(value)) for value in t]
    return pd.DataFrame({
        "scenario_id": spec.scenario_id,
        "timestamp": pd.to_datetime(timestamps, utc=True),
        "elapsed_ms": np.rint(t * 1000).astype(int),
        "ground_potential_a": a,
        "ground_potential_b": b,
        "pattern": spec.pattern,
        "generation_seed": spec.seed,
        "difficulty": spec.difficulty,
    })


def generate_dataset(config: dict, profile: str = "small") -> pd.DataFrame:
    settings = config["generation"][profile]
    master = np.random.SeedSequence(config["project"]["seed"])
    total = len(PATTERNS) * (settings["scenarios_per_pattern"] + settings["hard_scenarios_per_pattern"])
    child_seeds = master.spawn(total)
    frames, index = [], 0
    for pattern in PATTERNS:
        for difficulty, count in (("normal", settings["scenarios_per_pattern"]), ("hard", settings["hard_scenarios_per_pattern"])):
            for number in range(count):
                seed = int(child_seeds[index].generate_state(1)[0])
                spec = ScenarioSpec(
                    f"{difficulty}-{pattern}-{number:03d}", pattern, seed,
                    settings["duration_seconds"], difficulty,
                )
                frames.append(generate_scenario(spec, config))
                index += 1
    return pd.concat(frames, ignore_index=True)


def save_dataset(frame: pd.DataFrame, output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
