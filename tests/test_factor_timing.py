import numpy as np
import pandas as pd

from shockdiff.factors.models import rolling_factor_model


def test_beta_at_t_does_not_use_return_t(date_index):
    rng = np.random.default_rng(2)
    factor = pd.DataFrame({"MKT": rng.normal(size=len(date_index)) / 100}, index=date_index)
    assets = pd.DataFrame(
        {"A": 1.2 * factor.MKT + rng.normal(size=len(date_index)) / 1000}, index=date_index
    )
    base = rolling_factor_model(assets, factor, 60, 30)
    shocked = assets.copy()
    shocked.iloc[80] = 10
    changed = rolling_factor_model(shocked, factor, 60, 30)
    assert base.betas["MKT"].iloc[80, 0] == changed.betas["MKT"].iloc[80, 0]
    assert base.betas["MKT"].iloc[81, 0] != changed.betas["MKT"].iloc[81, 0]


def test_ols_handles_collinear_factor_proxies(date_index):
    rng = np.random.default_rng(3)
    market = pd.Series(rng.normal(size=len(date_index)) / 100, index=date_index)
    factors = pd.DataFrame({"MKT": market, "DUPLICATE": market}, index=date_index)
    assets = pd.DataFrame({"A": market + rng.normal(size=len(date_index)) / 1000})
    result = rolling_factor_model(assets, factors, 60, 30, method="ols")
    assert result.expected.A.notna().sum() > 0
