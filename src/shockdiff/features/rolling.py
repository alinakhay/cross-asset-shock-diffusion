from __future__ import annotations

import numpy as np
import pandas as pd


def historical_robust_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Median/MAD standardization ending at t-1, so today's observation cannot scale itself."""
    history = series.shift(1)
    median = history.rolling(window, min_periods=min_periods).median()
    mad = history.rolling(window, min_periods=min_periods).apply(
        lambda x: np.median(np.abs(x - np.median(x))), raw=True
    )
    robust_scale = 1.4826 * mad
    fallback_scale = history.rolling(window, min_periods=min_periods).std(ddof=1)
    scale = robust_scale.where(robust_scale > 0, fallback_scale)
    centered = series - median
    result = centered / scale.where(scale > 0)
    # A completely constant trailing history contains no standardized surprise.
    result = result.mask(scale.eq(0) & centered.eq(0), 0.0)
    return result.replace([np.inf, -np.inf], np.nan)


def panel_robust_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    return (
        series.groupby(level="ticker", group_keys=False)
        .apply(lambda x: historical_robust_zscore(x.droplevel("ticker"), window, min_periods))
        .reorder_levels(["date", "ticker"])
        .sort_index()
    )


def winsorize_cross_section(
    series: pd.Series, lower: float = 0.01, upper: float = 0.99
) -> pd.Series:
    def clip(x: pd.Series) -> pd.Series:
        return x.clip(x.quantile(lower), x.quantile(upper)) if x.notna().sum() > 2 else x

    return series.groupby(level="date", group_keys=False).apply(clip)
