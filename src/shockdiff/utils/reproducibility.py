from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shockdiff.config import ResearchConfig


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def write_manifest(
    config: ResearchConfig,
    tickers: list[str],
    date_range: tuple[str, str],
    parameters: dict[str, Any],
    output: str | Path,
) -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "pandas", "scikit-learn", "statsmodels", "yfinance"]:
        with suppress(importlib.metadata.PackageNotFoundError):
            packages[name] = importlib.metadata.version(name)
    manifest = {
        "execution_timestamp": datetime.now(UTC).isoformat(),
        "git_sha": git_sha(),
        "config_path": str(config.path),
        "config_hash": config.hash,
        "tickers": tickers,
        "dataset_range": list(date_range),
        "random_seed": config.section("project").get("seed", 42),
        "parameters": parameters,
        "python": platform.python_version(),
        "packages": packages,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
