import pandas as pd


def residual_dispersion(residuals: pd.DataFrame) -> pd.Series:
    return residuals.std(axis=1, ddof=1).rename("dispersion")
