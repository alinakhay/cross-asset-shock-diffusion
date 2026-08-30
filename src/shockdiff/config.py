"""Typed configuration loading with deterministic inheritance and hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass(frozen=True)
class ResearchConfig:
    values: dict[str, Any]
    path: Path

    def section(self, name: str) -> dict[str, Any]:
        value = self.values.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"Configuration section {name!r} must be a mapping")
        return value

    @property
    def hash(self) -> str:
        payload = json.dumps(self.values, sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def load_config(path: str | Path) -> ResearchConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent:
        parent_path = path.parent / parent
        if not parent_path.exists():
            parent_path = path.parent / "default.yaml"
        values = _merge(load_config(parent_path).values, raw)
    else:
        values = raw
    required = {"project", "data", "universe", "factor_model", "signal", "portfolio", "costs"}
    missing = required - values.keys()
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    return ResearchConfig(values=values, path=path)
