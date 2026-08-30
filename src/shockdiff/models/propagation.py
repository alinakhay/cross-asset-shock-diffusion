from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class PropagationClassifier:
    kind: str = "logistic"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.kind == "logistic":
            self.model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=self.seed)),
                ]
            )
        elif self.kind == "hist_gradient_boosting":
            self.model = HistGradientBoostingClassifier(max_depth=3, random_state=self.seed)
        else:
            raise ValueError("Unknown classifier kind")

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> PropagationClassifier:
        valid = features.notna().all(axis=1) & labels.notna()
        self.model.fit(features.loc[valid], labels.loc[valid].astype(int))
        return self

    def predict_probability(self, features: pd.DataFrame) -> pd.Series:
        valid = features.notna().all(axis=1)
        result = pd.Series(float("nan"), index=features.index, name="propagation_probability")
        result.loc[valid] = self.model.predict_proba(features.loc[valid])[:, 1]
        return result


def propagation_label(signed_gap: pd.Series, future_residual: pd.Series) -> pd.Series:
    return ((signed_gap * future_residual) > 0).astype("Int64").where(future_residual.notna())
