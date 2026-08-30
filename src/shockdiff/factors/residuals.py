import pandas as pd


def forward_residual_return(residuals: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Sum future residuals t+1..t+h and align the label to t."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    return sum(residuals.shift(-step) for step in range(1, horizon + 1)).rename_axis(index="date")
