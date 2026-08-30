import numpy as np
import pandas as pd

from shockdiff.backtest.accounting import account_open_to_open


def test_costs_reduce_pnl_exactly(date_index):
    w = pd.DataFrame({"A": [0, 0.5, -0.5], "B": [0, -0.5, 0.5]}, index=date_index[:3])
    r = pd.DataFrame(0.01, index=date_index[:3], columns=w.columns)
    result = account_open_to_open(w, r, 10)
    np.testing.assert_allclose(
        result.returns.net_return, result.returns.gross_return - result.returns.turnover * 0.001
    )
