from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RollingFactorResult:
    expected: pd.DataFrame
    residual: pd.DataFrame
    r_squared: pd.DataFrame
    betas: dict[str, pd.DataFrame]
    residual_vol: pd.DataFrame


def rolling_factor_model(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    window: int = 126,
    min_periods: int = 60,
    ridge_alpha: float = 1e-3,
    method: str = "ridge",
) -> RollingFactorResult:
    """Estimate at t from [t-window,t-1], then apply betas to factor return at t."""
    if method not in {"ridge", "ols"}:
        raise ValueError("method must be 'ridge' or 'ols'")
    idx = asset_returns.index.intersection(factor_returns.index)
    assets, factors = asset_returns.loc[idx], factor_returns.loc[idx]
    expected = pd.DataFrame(np.nan, index=idx, columns=assets.columns)
    r2 = expected.copy()
    beta_frames = {factor: expected.copy() for factor in factors.columns}
    x_all = factors.to_numpy(dtype=float)
    for col_idx, ticker in enumerate(assets.columns):
        y_all = assets[ticker].to_numpy(dtype=float)
        for t in range(1, len(idx)):
            start = max(0, t - window)
            x, y = x_all[start:t], y_all[start:t]
            valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
            if valid.sum() < min_periods or not np.isfinite(x_all[t]).all():
                continue
            design = np.column_stack([np.ones(valid.sum()), x[valid]])
            if method == "ridge":
                penalty = np.eye(design.shape[1]) * ridge_alpha
                penalty[0, 0] = 0.0
                coef = np.linalg.solve(design.T @ design + penalty, design.T @ y[valid])
            else:
                # OLS factor proxies can be collinear; least squares remains defined
                # without pretending that an exactly singular Gram matrix is invertible.
                coef = np.linalg.lstsq(design, y[valid], rcond=None)[0]
            expected.iloc[t, col_idx] = coef[0] + x_all[t] @ coef[1:]
            fitted = design @ coef
            denom = np.sum((y[valid] - y[valid].mean()) ** 2)
            r2.iloc[t, col_idx] = (
                1 - np.sum((y[valid] - fitted) ** 2) / denom if denom > 0 else np.nan
            )
            for k, factor in enumerate(factors.columns):
                beta_frames[factor].iloc[t, col_idx] = coef[k + 1]
    residual = assets - expected
    residual_vol = residual.shift(1).rolling(window, min_periods=min_periods).std()
    return RollingFactorResult(expected, residual, r2, beta_frames, residual_vol)
