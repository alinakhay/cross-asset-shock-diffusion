from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    test: pd.DatetimeIndex


def chronological_split(
    dates: pd.DatetimeIndex,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    embargo: int = 0,
) -> ChronologicalSplit:
    unique = pd.DatetimeIndex(sorted(dates.unique()))
    if (
        not 0 < train_fraction < 1
        or not 0 < validation_fraction < 1
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError("Fractions must leave a nonempty holdout")
    a, b = (
        int(len(unique) * train_fraction),
        int(len(unique) * (train_fraction + validation_fraction)),
    )
    return ChronologicalSplit(unique[:a], unique[a + embargo : b], unique[b + embargo :])


def expanding_walk_forward(
    dates: pd.DatetimeIndex,
    min_train: int,
    validation_size: int,
    step: int | None = None,
    embargo: int = 0,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    unique, step = pd.DatetimeIndex(sorted(dates.unique())), step or validation_size
    folds = []
    for end_train in range(min_train, len(unique) - embargo - validation_size + 1, step):
        folds.append(
            (
                unique[:end_train],
                unique[end_train + embargo : end_train + embargo + validation_size],
            )
        )
    return [(train, val) for train, val in folds if len(val)]
