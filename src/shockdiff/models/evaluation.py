from __future__ import annotations

import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def classification_metrics(y_true: pd.Series, probability: pd.Series) -> dict[str, float]:
    valid = y_true.notna() & probability.notna()
    y, p = y_true[valid].astype(int), probability[valid]
    if y.nunique() < 2:
        return {"auc": float("nan"), "log_loss": float("nan"), "n": float(len(y))}
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "n": float(len(y)),
    }
