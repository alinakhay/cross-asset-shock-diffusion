from __future__ import annotations

from bisect import bisect_right, insort

import numpy as np
import pandas as pd


def historical_percentile_rank(series: pd.Series, min_periods: int = 20) -> pd.Series:
    """Percentile of each value using only observations available through that row."""
    ranked = pd.Series(np.nan, index=series.index, dtype=float)
    history: list[float] = []
    for position, value in enumerate(series.to_numpy()):
        if pd.isna(value):
            continue
        numeric = float(value)
        insort(history, numeric)
        if len(history) >= min_periods:
            ranked.iloc[position] = bisect_right(history, numeric) / len(history)
    return ranked


def historical_quintile(series: pd.Series, min_periods: int = 20) -> pd.Series:
    percentile = historical_percentile_rank(series, min_periods)
    return (np.floor(percentile.mul(5).clip(upper=4.999)) + 1).astype("Int64")


def ex_ante_regimes(
    market_return: pd.Series, cross_sectional_returns: pd.DataFrame
) -> pd.DataFrame:
    """Regime values at t are based on observations through t-1."""
    market = market_return.shift(1)
    vol = market.rolling(63, min_periods=30).std()
    trend = market.rolling(126, min_periods=60).sum()
    dispersion = cross_sectional_returns.std(axis=1).shift(1).rolling(20, min_periods=10).mean()
    result = pd.DataFrame(
        {"realized_vol": vol, "market_trend": trend, "dispersion_regime": dispersion}
    )
    for col in result:
        result[f"{col}_quintile"] = historical_quintile(result[col])
    return result
