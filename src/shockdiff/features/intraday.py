import pandas as pd


def intraday_confirmation(intraday_return: pd.Series, shock_direction: pd.Series) -> pd.Series:
    direction = shock_direction.reindex(intraday_return.index)
    return (direction * intraday_return).rename("intraday_confirmation")
