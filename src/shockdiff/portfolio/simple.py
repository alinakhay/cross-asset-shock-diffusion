from __future__ import annotations

import pandas as pd

from shockdiff.portfolio.sizing import normalize_sides


def simple_long_short(
    scores: pd.Series,
    long_quantile: float = 0.8,
    short_quantile: float = 0.2,
    gross_target: float = 1.0,
    max_position: float = 0.15,
    sizing: str = "signal",
) -> pd.Series:
    valid = scores.dropna()
    out = pd.Series(0.0, index=scores.index, name="weight")
    if len(valid) < 4:
        return out
    low, high = valid.quantile(short_quantile), valid.quantile(long_quantile)
    selected = valid[(valid <= low) | (valid >= high)]
    if sizing == "equal":
        raw = selected.apply(lambda x: 1.0 if x >= high else -1.0)
    elif sizing == "signal":
        centered = selected - valid.median()
        raw = centered.where((selected <= low) | (selected >= high), 0.0)
    else:
        raise ValueError("sizing must be equal or signal")
    weights = normalize_sides(raw, gross_target, max_position=max_position)
    out.loc[weights.index] = weights
    return out


def construct_weight_panel(
    scores: pd.DataFrame, rebalance_every: int = 1, **kwargs: float | str
) -> pd.DataFrame:
    """Construct daily targets, optionally updating them every N signal dates.

    Periodic rebalancing is an implementation diagnostic, not a source of alpha.
    The default of one preserves daily close-to-next-open decisions.
    """
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1")
    targets = scores.apply(lambda row: simple_long_short(row, **kwargs), axis=1)
    if rebalance_every == 1:
        return targets
    scheduled = targets.copy()
    scheduled.iloc[[i % rebalance_every != 0 for i in range(len(scheduled))]] = float("nan")
    return scheduled.ffill().fillna(0.0)
