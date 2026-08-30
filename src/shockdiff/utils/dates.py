from __future__ import annotations

import pandas as pd


def assert_feature_available_before_execution(
    feature_dates: pd.DatetimeIndex, execution_dates: pd.DatetimeIndex
) -> None:
    if len(feature_dates) != len(execution_dates) or not (feature_dates < execution_dates).all():
        raise AssertionError("Every feature date must precede its execution date")
