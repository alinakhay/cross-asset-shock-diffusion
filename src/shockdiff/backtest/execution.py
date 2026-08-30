from __future__ import annotations

import pandas as pd


def executable_weights(signal_date_weights: pd.DataFrame) -> pd.DataFrame:
    """Close-t decisions become positions at open t+1."""
    return signal_date_weights.shift(1).fillna(0.0)
