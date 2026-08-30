from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_market(
    tickers: list[str], periods: int = 900, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Deterministic correlated OHLCV with delayed-response structure for pipeline tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=periods)
    market = rng.normal(0.0002, 0.011, periods)
    data: dict[str, pd.DataFrame] = {}
    for j, ticker in enumerate(tickers):
        beta = 0.4 + (j % 8) * 0.12
        lag = np.roll(market, 1) * (0.16 if j % 3 == 0 else 0.0)
        lag[0] = 0.0
        cc = beta * market + lag + rng.normal(0, 0.006 + j * 0.00005, periods)
        overnight = 0.35 * cc + rng.normal(0, 0.0025, periods)
        intraday = cc - overnight
        close = 100 * np.exp(np.cumsum(cc))
        previous = np.r_[100.0, close[:-1]]
        open_ = previous * (1 + overnight)
        close = open_ * (1 + intraday)
        wiggle = np.abs(rng.normal(0.004, 0.002, periods))
        high = np.maximum(open_, close) * (1 + wiggle)
        low = np.minimum(open_, close) * (1 - wiggle)
        volume = rng.lognormal(16.0, 0.45, periods) * (1 + np.abs(cc) * 15)
        data[ticker] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates
        ).rename_axis("date")
    return data
