from __future__ import annotations

import numpy as np
import pandas as pd


def decompose_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Add returns known by close t; no missing value is filled from the future."""
    out = panel.copy().sort_index()
    grouped = out.groupby(level="ticker", sort=False)
    previous_close = grouped.close.shift(1)
    out["return_cc"] = out.close / previous_close - 1
    out["return_on"] = out.open / previous_close - 1
    out["return_id"] = out.close / out.open - 1
    span = out.high - out.low
    out["range_pct"] = span / out.open
    out["clv"] = np.where(span > 0, (out.close - out.low) / span, 0.5)
    out["dollar_volume"] = out.close * out.volume
    return out.replace([np.inf, -np.inf], np.nan)


def forward_open_returns(panel: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Return earned from open t+1 to open t+1+h, aligned to signal date t."""
    grouped = panel.sort_index().groupby(level="ticker", sort=False).open
    entry = grouped.shift(-1)
    exit_ = grouped.shift(-(1 + horizon))
    return (exit_ / entry - 1).rename(f"forward_open_{horizon}d")
