from __future__ import annotations

import logging

import pandas as pd

from shockdiff.data.base import REQUIRED_COLUMNS, DataProvider, DownloadMetadata
from shockdiff.data.cache import ParquetCache

LOG = logging.getLogger(__name__)


class YahooFinanceProvider(DataProvider):
    def __init__(
        self, cache: ParquetCache, auto_adjust: bool = True, refresh: bool = False
    ) -> None:
        self.cache, self.auto_adjust, self.refresh = cache, auto_adjust, refresh

    def fetch(self, tickers: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
        import yfinance as yf

        output: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            cached = None if self.refresh else self.cache.get(ticker)
            if cached is not None and self.cache.matches_request(
                ticker, start, end, self.auto_adjust
            ):
                LOG.info("cache hit: %s", ticker)
                output[ticker] = cached
                continue
            if cached is not None:
                LOG.info("cache request mismatch; refreshing: %s", ticker)
            LOG.info("downloading %s", ticker)
            raw = yf.download(
                ticker, start=start, end=end, auto_adjust=self.auto_adjust, progress=False
            )
            if raw.empty:
                raise RuntimeError(f"Yahoo returned no data for required symbol {ticker}")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            frame = raw.rename(columns=str.lower).loc[:, list(REQUIRED_COLUMNS)]
            frame.index = pd.DatetimeIndex(frame.index).tz_localize(None)
            frame.index.name = "date"
            metadata = DownloadMetadata.from_frame(
                ticker, frame, start, end, auto_adjust=self.auto_adjust
            )
            self.cache.put(ticker, frame, metadata)
            output[ticker] = frame
        return output
