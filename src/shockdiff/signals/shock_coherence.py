from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from shockdiff.features.rolling import historical_robust_zscore


@dataclass(frozen=True)
class ShockCoherenceResult:
    components: pd.DataFrame
    score: pd.Series


def compute_shock_coherence(
    factor_return: pd.Series,
    asset_returns: pd.DataFrame,
    residuals: pd.DataFrame,
    abnormal_volume: pd.DataFrame,
    intraday_returns: pd.DataFrame,
    clv: pd.DataFrame,
    related_factors: pd.DataFrame | None = None,
    lookback: int = 63,
    normalization_lookback: int = 126,
    normalization_min_periods: int = 40,
    component_clip: float = 5.0,
) -> ShockCoherenceResult:
    direction = np.sign(factor_return).replace(0, np.nan)
    lagged_vol = factor_return.shift(1).rolling(lookback, min_periods=max(20, lookback // 2)).std()
    magnitude = (factor_return.abs() / lagged_vol).clip(0, 8)
    breadth_denominator = asset_returns.notna().sum(axis=1).replace(0, np.nan)
    breadth = asset_returns.mul(direction, axis=0).gt(0).sum(axis=1) / breadth_denominator
    dispersion = residuals.std(axis=1)
    dispersion_score = -historical_robust_zscore(
        dispersion, normalization_lookback, normalization_min_periods
    )
    volume = abnormal_volume.median(axis=1).clip(0, 5)
    intraday = intraday_returns.mul(direction, axis=0).median(axis=1)
    close_location = ((clv - 0.5).mul(direction, axis=0)).median(axis=1)
    if related_factors is None:
        confirmation = pd.Series(0.0, index=factor_return.index)
    else:
        confirmation = related_factors.mul(direction, axis=0).gt(0).mean(axis=1)
    raw = pd.DataFrame(
        {
            "shock_magnitude": magnitude,
            "breadth": breadth,
            "dispersion_consistency": dispersion_score,
            "abnormal_volume": volume,
            "intraday_confirmation": intraday,
            "close_location": close_location,
            "cross_asset_confirmation": confirmation,
        }
    )
    normalized = raw.apply(
        lambda x: historical_robust_zscore(
            x, normalization_lookback, normalization_min_periods
        )
    ).clip(-component_clip, component_clip)
    # Fixed ex-ante equal weights keep the public score interpretable and avoid test tuning.
    score = normalized.mean(axis=1, skipna=False).rename("shock_coherence")
    return ShockCoherenceResult(raw.join(normalized.add_suffix("_z")), score)
