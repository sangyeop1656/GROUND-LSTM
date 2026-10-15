from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.json"


def load_config(path: str | Path | None = None) -> dict:
    selected = Path(path) if path else DEFAULT_CONFIG
    with selected.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(selected.resolve())
    return config


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value
