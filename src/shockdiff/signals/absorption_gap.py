from __future__ import annotations

import numpy as np
import pandas as pd

from shockdiff.features.rolling import historical_robust_zscore


def absorption_gap(expected: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Positive means the observed move fell short of the model-implied response."""
    return (expected - observed).rename_axis(index="date", columns="ticker")


def standardized_absorption_gap(
    gap: pd.DataFrame, window: int = 126, min_periods: int = 40
) -> pd.DataFrame:
    return gap.apply(lambda x: historical_robust_zscore(x, window, min_periods))


def signed_propagation_gap(gap_z: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Positive means underreaction in the direction of the expected common move.

    For a positive shock, expected-observed is already positive for a laggard. For a
    negative shock, observed-expected must be positive; multiplying by sign(expected)
    makes the convention uniform.
    """
    direction = np.sign(expected)
    return (gap_z * direction).rename_axis(index="date", columns="ticker")
