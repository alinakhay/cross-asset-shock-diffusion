from __future__ import annotations

import pandas as pd


def purge_overlapping_labels(
    train_dates: pd.DatetimeIndex, evaluation_dates: pd.DatetimeIndex, horizon: int
) -> pd.DatetimeIndex:
    if len(evaluation_dates) == 0:
        return train_dates
    cutoff = evaluation_dates.min()
    ordered = pd.DatetimeIndex(sorted(set(train_dates).union(evaluation_dates)))
    position = ordered.get_indexer([cutoff])[0]
    safe_cutoff = ordered[max(0, position - horizon)]
    return train_dates[train_dates < safe_cutoff]


def assert_disjoint(train: pd.DatetimeIndex, evaluation: pd.DatetimeIndex) -> None:
    if len(train.intersection(evaluation)):
        raise AssertionError("Training and evaluation dates overlap")
