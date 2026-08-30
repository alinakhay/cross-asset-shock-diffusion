import pandas as pd


def directional_breadth(returns: pd.DataFrame, shock: pd.Series) -> pd.Series:
    direction = shock.apply(lambda x: 1.0 if x > 0 else (-1.0 if x < 0 else float("nan")))
    aligned = returns.mul(direction, axis=0)
    denominator = aligned.notna().sum(axis=1).replace(0, float("nan"))
    return aligned.gt(0).sum(axis=1).div(denominator).rename("breadth")
