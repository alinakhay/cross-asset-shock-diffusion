from __future__ import annotations

import numpy as np
import pandas as pd


def constrained_portfolio(
    scores: pd.Series,
    covariance: pd.DataFrame,
    previous: pd.Series | None = None,
    beta: pd.Series | None = None,
    gross_target: float = 1.0,
    max_position: float = 0.15,
    risk_aversion: float = 5.0,
    turnover_penalty: float = 0.001,
) -> pd.Series:
    """Convex diagnostic constructor; the simple portfolio remains the research baseline."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise RuntimeError("Install the 'opt' extra to use constrained portfolios") from exc
    tickers = scores.dropna().index.intersection(covariance.index).intersection(covariance.columns)
    diagonal = pd.Series(np.diag(covariance.loc[tickers, tickers]), index=tickers)
    tickers = tickers[diagonal.notna() & diagonal.gt(0)]
    if beta is not None:
        tickers = tickers.intersection(beta.dropna().index)
    if len(tickers) < 2:
        return pd.Series(0.0, index=scores.index)
    alpha_series = scores.loc[tickers].astype(float)
    alpha_scale = alpha_series.std(ddof=1)
    alpha = (
        ((alpha_series - alpha_series.mean()) / alpha_scale).to_numpy()
        if alpha_scale > 0
        else np.zeros(len(alpha_series))
    )
    sigma = covariance.loc[tickers, tickers].fillna(0).to_numpy()
    sigma = (sigma + sigma.T) / 2
    minimum_eigenvalue = np.linalg.eigvalsh(sigma).min()
    sigma += np.eye(len(tickers)) * max(1e-8, -minimum_eigenvalue + 1e-8)
    prev = (
        pd.Series(0.0, index=tickers) if previous is None else previous.reindex(tickers).fillna(0)
    )
    w = cp.Variable(len(tickers))
    objective = cp.Maximize(
        alpha @ w
        - risk_aversion * cp.quad_form(w, sigma)
        - turnover_penalty * cp.norm1(w - prev.to_numpy())
    )
    constraints = [cp.sum(w) == 0, cp.norm1(w) <= gross_target, cp.abs(w) <= max_position]
    if beta is not None:
        constraints.append(cp.abs(beta.reindex(tickers).to_numpy() @ w) <= 0.02)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError(f"Portfolio optimization failed: {problem.status}")
    out = pd.Series(0.0, index=scores.index, name="weight")
    out.loc[tickers] = w.value
    return out
