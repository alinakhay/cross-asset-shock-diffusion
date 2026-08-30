import numpy as np
import pandas as pd

from shockdiff.features.regimes import historical_quintile
from shockdiff.features.rolling import historical_robust_zscore


def test_future_mutation_does_not_change_past_feature(date_index):
    series = pd.Series(np.arange(len(date_index), dtype=float), index=date_index)
    base = historical_robust_zscore(series, 30, 10)
    mutated = series.copy()
    mutated.iloc[90:] = 1e9
    result = historical_robust_zscore(mutated, 30, 10)
    pd.testing.assert_series_equal(base.iloc[:90], result.iloc[:90])


def test_current_observation_does_not_scale_itself(date_index):
    series = pd.Series(np.sin(np.arange(len(date_index))), index=date_index)
    historical_robust_zscore(series, 30, 10)
    series.iloc[60] = 1000
    b = historical_robust_zscore(series, 30, 10)
    assert np.isfinite(b.iloc[60]) and b.iloc[60] > 100


def test_future_regime_mutation_does_not_change_past_buckets(date_index):
    series = pd.Series(np.sin(np.arange(len(date_index)) / 7), index=date_index)
    baseline = historical_quintile(series)
    mutated = series.copy()
    mutated.iloc[90:] = 1e6
    result = historical_quintile(mutated)
    pd.testing.assert_series_equal(baseline.iloc[:90], result.iloc[:90])
