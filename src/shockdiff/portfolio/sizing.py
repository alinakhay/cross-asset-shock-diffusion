from __future__ import annotations

import pandas as pd


def _capped_side(values: pd.Series, target: float, max_position: float) -> pd.Series:
    """Allocate one positive side proportionally subject to a hard position cap."""
    values = values[values > 0].astype(float)
    result = pd.Series(0.0, index=values.index)
    remaining = min(float(target), max_position * len(values))
    active = values.copy()
    while len(active) and remaining > 1e-14:
        proposal = active / active.sum() * remaining
        capped = proposal >= max_position - 1e-14
        if not capped.any():
            result.loc[active.index] = proposal
            break
        names = active.index[capped]
        result.loc[names] = max_position
        remaining -= max_position * len(names)
        active = active.drop(names)
    return result


def normalize_sides(
    raw: pd.Series,
    gross_target: float = 1.0,
    max_position: float | None = None,
    require_both_sides: bool = True,
) -> pd.Series:
    long, short = raw.clip(lower=0), (-raw.clip(upper=0))
    result = pd.Series(0.0, index=raw.index)
    if require_both_sides and (long.sum() <= 0 or short.sum() <= 0):
        return result
    side_target = gross_target / 2
    if long.sum() > 0:
        long_weights = (
            long / long.sum() * side_target
            if max_position is None
            else _capped_side(long, side_target, max_position)
        )
        result.loc[long_weights.index] += long_weights
    if short.sum() > 0:
        short_weights = (
            short / short.sum() * side_target
            if max_position is None
            else _capped_side(short, side_target, max_position)
        )
        result.loc[short_weights.index] -= short_weights
    return result


def volatility_scale(scores: pd.Series, volatility: pd.Series) -> pd.Series:
    return scores / volatility.replace(0, float("nan"))
