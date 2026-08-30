from __future__ import annotations

import pandas as pd

from shockdiff.backtest.accounting import BacktestResult, account_open_to_open
from shockdiff.backtest.execution import executable_weights


def run_backtest(
    target_weights_after_close: pd.DataFrame, open_prices: pd.DataFrame, cost_bps: float = 5.0
) -> BacktestResult:
    """Execute close-t targets at open t+1 and earn the following open-to-open return."""
    weights = executable_weights(target_weights_after_close)
    # A weight effective at open t cannot earn the return that ended at that open.
    open_returns = open_prices.pct_change(fill_method=None).shift(-1)
    return account_open_to_open(weights, open_returns, cost_bps)
