from __future__ import annotations

import numpy as np
import pandas as pd


def turnover(weights: pd.DataFrame) -> pd.Series:
    return weights.diff().abs().sum(axis=1).fillna(weights.abs().sum(axis=1)).rename("turnover")


def linear_costs(turnover_series: pd.Series, cost_bps: float) -> pd.Series:
    return (turnover_series * cost_bps / 10_000).rename("linear_cost")


def liquidity_impact(
    trades: pd.DataFrame,
    adv: pd.DataFrame,
    capital: float,
    coefficient: float,
) -> pd.Series:
    participation = trades.abs().mul(capital).div(adv.replace(0, np.nan))
    return (
        (coefficient * np.sqrt(participation).mul(trades.abs()).sum(axis=1))
        .fillna(0)
        .rename("impact_cost")
    )


def participation_proxy(weights: pd.DataFrame, adv: pd.DataFrame, capital: float) -> pd.DataFrame:
    return weights.diff().abs().mul(capital).div(adv.replace(0, np.nan))
