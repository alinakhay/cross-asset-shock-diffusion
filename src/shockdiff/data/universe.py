from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd


class Universe(ABC):
    @abstractmethod
    def members(self, date: pd.Timestamp | None = None) -> list[str]: ...


class StaticUniverse(Universe):
    def __init__(self, tickers: list[str]) -> None:
        self.tickers = list(dict.fromkeys(tickers))

    def members(self, date: pd.Timestamp | None = None) -> list[str]:
        return self.tickers.copy()

    @classmethod
    def from_csv(cls, path: str | Path) -> StaticUniverse:
        frame = pd.read_csv(path)
        enabled = frame["enabled"].astype(str).str.lower().isin(["true", "1", "yes"])
        return cls(frame.loc[enabled, "ticker"].astype(str).tolist())


class PointInTimeUniverse(Universe):
    """Membership table must contain ticker, start_date, and end_date (nullable)."""

    def __init__(self, membership: pd.DataFrame) -> None:
        required = {"ticker", "start_date", "end_date"}
        if not required.issubset(membership.columns):
            raise ValueError(f"Point-in-time membership needs {sorted(required)}")
        self.membership = membership.copy()
        self.membership["start_date"] = pd.to_datetime(self.membership["start_date"])
        self.membership["end_date"] = pd.to_datetime(self.membership["end_date"])

    def members(self, date: pd.Timestamp | None = None) -> list[str]:
        if date is None:
            raise ValueError("PointInTimeUniverse requires a query date")
        active = (self.membership.start_date <= date) & (
            self.membership.end_date.isna() | (self.membership.end_date >= date)
        )
        return self.membership.loc[active, "ticker"].astype(str).tolist()


def configured_universe(
    values: dict[str, Any], config_path: Path | None = None
) -> tuple[list[str], list[str]]:
    """Resolve traded assets and factor proxies from a repository configuration."""
    universe = values["universe"]
    factors = list(dict.fromkeys(universe.get("factor_tickers", ["SPY"])))
    mode = str(universe.get("mode", "etf"))
    if mode == "etf":
        assets = list(dict.fromkeys(universe["tickers"]))
    elif mode == "equities":
        raw_path = Path(universe["csv"])
        candidates = [raw_path]
        if config_path is not None:
            candidates.extend([config_path.parent / raw_path, config_path.parent / raw_path.name])
        csv_path = next((path for path in candidates if path.exists()), None)
        if csv_path is None:
            raise FileNotFoundError(f"Configured equity universe not found: {raw_path}")
        assets = StaticUniverse.from_csv(csv_path).members()
    else:
        raise ValueError("universe.mode must be 'etf' or 'equities'")
    if len(assets) < 4:
        raise ValueError("The traded universe must contain at least four enabled assets")
    return assets, factors
