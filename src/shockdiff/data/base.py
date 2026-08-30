from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class DownloadMetadata:
    ticker: str
    requested_start: str
    requested_end: str | None
    actual_start: str
    actual_end: str
    rows: int
    downloaded_at: str
    adjustment_mode: str
    missing_pct: float

    @classmethod
    def from_frame(
        cls,
        ticker: str,
        frame: pd.DataFrame,
        start: str,
        end: str | None,
        auto_adjust: bool = True,
    ) -> DownloadMetadata:
        return cls(
            ticker=ticker,
            requested_start=start,
            requested_end=end,
            actual_start=str(frame.index.min().date()),
            actual_end=str(frame.index.max().date()),
            rows=len(frame),
            downloaded_at=datetime.now(UTC).isoformat(),
            adjustment_mode=f"auto_adjust={auto_adjust}",
            missing_pct=float(frame.isna().mean().mean()),
        )


class DataProvider(ABC):
    @abstractmethod
    def fetch(self, tickers: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]: ...
