from __future__ import annotations

import pandas as pd


def add_volume_features(panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = panel.copy()
    group = out.groupby(level="ticker", sort=False)
    median_volume = group.volume.transform(
        lambda x: x.shift(1).rolling(window, min_periods=max(5, window // 2)).median()
    )
    out["abnormal_volume"] = (out.volume / median_volume).clip(0, 10)
    out["adv20"] = group.dollar_volume.transform(
        lambda x: x.shift(1).rolling(window, min_periods=max(5, window // 2)).median()
    )
    return out
