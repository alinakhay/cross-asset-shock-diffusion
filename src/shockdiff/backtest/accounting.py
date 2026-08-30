from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from shockdiff.backtest.costs import linear_costs, turnover


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.DataFrame
    weights: pd.DataFrame
    contributions: pd.DataFrame


def account_open_to_open(
    weights: pd.DataFrame, open_returns: pd.DataFrame, cost_bps: float
) -> BacktestResult:
    """Account forward open-to-open returns aligned to effective-position dates.

    Row t contains the weight held from open t and the return from open t to open t+1.
    """
    w, r = weights.align(open_returns, join="inner", axis=0)
    r = r.reindex(columns=w.columns)
    # The shifted forward-return panel has no realizable outcome on its final row.
    # Do not silently convert an unavailable holding-period return into cash P&L.
    realizable = r.notna().any(axis=1)
    w, r = w.loc[realizable], r.loc[realizable]
    missing_held = w.ne(0) & r.isna()
    if missing_held.any().any():
        row, column = np.argwhere(missing_held.to_numpy())[0]
        first = (missing_held.index[row], missing_held.columns[column])
        raise ValueError(f"Missing return for a nonzero position at {first}")
    contributions = (w * r).fillna(0.0)
    gross_return = contributions.sum(axis=1).rename("gross_return")
    turn = turnover(w)
    costs = linear_costs(turn, cost_bps)
    net = (gross_return - costs).rename("net_return")
    detail = pd.concat(
        [
            gross_return,
            costs,
            net,
            turn,
            w.abs().sum(axis=1).rename("gross_exposure"),
            w.sum(axis=1).rename("net_exposure"),
        ],
        axis=1,
    )
    return BacktestResult(detail, w, contributions)
