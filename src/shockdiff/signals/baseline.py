from __future__ import annotations

from typing import Any

import pandas as pd

from shockdiff.signals.base import AlphaModel


class BaselineAlphaModel(AlphaModel):
    """Transparent propagation score: signed gap active only in positive-SC states."""

    required_columns = ("signed_absorption_gap", "shock_coherence")

    def fit(self, features: pd.DataFrame, target: pd.Series | None = None) -> BaselineAlphaModel:
        missing = set(self.required_columns) - set(features.columns)
        if missing:
            raise ValueError(f"Baseline features missing: {sorted(missing)}")
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        gap = features["signed_absorption_gap"]
        active = features["shock_coherence"].gt(0) & features["shock_coherence"].notna()
        return gap.where(active, 0.0).rename("signal")

    def metadata(self) -> dict[str, Any]:
        return {
            "name": type(self).__name__,
            "version": "2",
            "formula": "signed_gap if coherence > 0 else 0",
            "fitted": False,
        }
