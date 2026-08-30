import numpy as np
import pandas as pd

from shockdiff.features.rolling import historical_robust_zscore
from shockdiff.signals.shock_coherence import compute_shock_coherence


def test_coherent_positive_shock_has_positive_breadth(date_index):
    rng = np.random.default_rng(1)
    factor = pd.Series(rng.normal(0, 0.01, len(date_index)), index=date_index)
    cols = list("ABCDE")
    assets = pd.DataFrame(
        rng.normal(0, 0.005, (len(date_index), 5)), index=date_index, columns=cols
    )
    residual = assets.copy()
    volume = pd.DataFrame(1.0, index=date_index, columns=cols)
    intraday = assets.copy()
    clv = pd.DataFrame(0.5, index=date_index, columns=cols)
    factor.iloc[-1] = 0.08
    assets.iloc[-1] = 0.04
    intraday.iloc[-1] = 0.02
    clv.iloc[-1] = 0.9
    result = compute_shock_coherence(factor, assets, residual, volume, intraday, clv)
    assert result.components.breadth.iloc[-1] == 1.0
    assert result.components.intraday_confirmation.iloc[-1] > 0


def test_robust_zscore_uses_std_fallback_when_mad_is_zero():
    index = pd.bdate_range("2024-01-01", periods=8)
    series = pd.Series([0, 0, 0, 0, 0, 1, 0, 1], index=index, dtype=float)
    result = historical_robust_zscore(series, window=5, min_periods=4)
    assert np.isfinite(result.iloc[-1])
