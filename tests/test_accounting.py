import numpy as np
import pandas as pd

from shockdiff.backtest.engine import run_backtest
from shockdiff.backtest.execution import executable_weights


def test_close_signal_executes_next_open(date_index):
    target = pd.DataFrame({"A": [1, 2, 3]}, index=date_index[:3])
    effective = executable_weights(target)
    assert effective.A.tolist() == [0, 1, 2]


def test_backtest_earns_return_after_next_open_execution():
    dates = pd.bdate_range("2024-01-01", periods=4)
    targets = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=dates)
    opens = pd.DataFrame({"A": [100.0, 110.0, 121.0, 145.2]}, index=dates)

    result = run_backtest(targets, opens, cost_bps=0)

    # The close-Jan-1 decision executes at open Jan-2 (110) and exits at the next
    # open (121), earning 10%. It must not earn the Jan-1-to-Jan-2 return.
    assert result.weights.A.tolist() == [0.0, 1.0, 0.0]
    assert np.isclose(result.returns.loc[dates[1], "gross_return"], 0.10)
    assert result.returns.loc[dates[0], "gross_return"] == 0.0
    assert result.returns.loc[dates[2], "gross_return"] == 0.0
    assert dates[3] not in result.returns.index


def test_missing_return_for_held_position_fails():
    dates = pd.bdate_range("2024-01-01", periods=2)
    weights = pd.DataFrame({"A": [0.5, 0.5], "B": [-0.5, -0.5]}, index=dates)
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [-0.01, np.nan]}, index=dates)
    from shockdiff.backtest.accounting import account_open_to_open

    try:
        account_open_to_open(weights, returns, 0)
    except ValueError as exc:
        assert "Missing return" in str(exc)
    else:
        raise AssertionError("missing held returns must not be treated as zero")
