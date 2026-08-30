from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from shockdiff.data.base import DownloadMetadata


class ParquetCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str) -> Path:
        return self.root / f"{ticker.upper()}.parquet"

    def get(self, ticker: str) -> pd.DataFrame | None:
        path = self._path(ticker)
        return pd.read_parquet(path) if path.exists() else None

    def metadata(self, ticker: str) -> dict[str, object] | None:
        path = self.root / f"{ticker.upper()}.metadata.json"
        return json.loads(path.read_text()) if path.exists() else None

    def matches_request(
        self, ticker: str, start: str, end: str | None, auto_adjust: bool
    ) -> bool:
        metadata = self.metadata(ticker)
        if metadata is None:
            return False
        return (
            metadata.get("requested_start") == start
            and metadata.get("requested_end") == end
            and metadata.get("adjustment_mode") == f"auto_adjust={auto_adjust}"
        )

    def put(self, ticker: str, frame: pd.DataFrame, metadata: DownloadMetadata) -> None:
        frame.to_parquet(self._path(ticker))
        (self.root / f"{ticker.upper()}.metadata.json").write_text(
            json.dumps(asdict(metadata), indent=2, sort_keys=True)
        )
