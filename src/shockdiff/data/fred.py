from __future__ import annotations

import os

import pandas as pd


class FredProvider:
    """Optional macro adapter; callers must explicitly lag or use vintage-aware observations."""

    def fetch_series(self, series_id: str, start: str, lag_days: int = 1) -> pd.Series:
        key = os.getenv("FRED_API_KEY")
        if not key:
            raise RuntimeError("FRED_API_KEY is required for optional FRED features")
        from fredapi import Fred

        series = Fred(api_key=key).get_series(series_id, observation_start=start)
        return series.shift(lag_days).rename(series_id)
