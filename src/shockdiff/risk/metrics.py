from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def performance_metrics(
    returns: pd.Series, turnover: pd.Series | None = None, annualization: int = 252
) -> dict[str, float]:
    r = returns.dropna()
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    ann_return = (
        wealth.iloc[-1] ** (annualization / len(r)) - 1
        if len(r) and wealth.iloc[-1] > 0
        else np.nan
    )
    ann_vol = r.std(ddof=1) * np.sqrt(annualization)
    downside = r[r < 0].std(ddof=1) * np.sqrt(annualization)
    return {
        "annualized_return": float(ann_return),
        "annualized_volatility": float(ann_vol),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(annualization))
        if r.std(ddof=1) > 0
        else np.nan,
        "sortino": float(r.mean() * annualization / downside) if downside > 0 else np.nan,
        "maximum_drawdown": float(drawdown.min()),
        "calmar": float(ann_return / abs(drawdown.min())) if drawdown.min() < 0 else np.nan,
        "win_rate": float((r > 0).mean()),
        "average_daily_return": float(r.mean()),
        "skew": float(skew(r)),
        "kurtosis": float(kurtosis(r, fisher=True)),
        "observations": float(len(r)),
        "average_turnover": float(turnover.mean()) if turnover is not None else np.nan,
    }
