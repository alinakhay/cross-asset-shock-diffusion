from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import ConstantInputWarning


def information_coefficient(
    signal: pd.DataFrame, forward: pd.DataFrame, method: str = "spearman"
) -> pd.Series:
    left, right = signal.align(forward, join="inner")
    # Inactive state-gated dates legitimately contain a constant zero signal.
    # Their correlation is undefined; retain NaN without emitting thousands of warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        return left.corrwith(right, axis=1, method=method).rename(f"{method}_ic")


def ic_summary(ic: pd.Series) -> dict[str, float]:
    clean = ic.dropna()
    return {
        "mean_ic": float(clean.mean()),
        "ic_ir": float(clean.mean() / clean.std(ddof=1) * np.sqrt(252))
        if clean.std(ddof=1) > 0
        else np.nan,
        "ic_positive_rate": float((clean > 0).mean()),
        "n": float(len(clean)),
    }


def hac_mean_tstat(series: pd.Series, maxlags: int = 5) -> dict[str, float]:
    clean = series.dropna()
    if clean.empty:
        return {"mean": np.nan, "hac_tstat": np.nan, "n": 0.0}
    model = sm.OLS(clean.to_numpy(), np.ones((len(clean), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return {
        "mean": float(model.params[0]),
        "hac_tstat": float(model.tvalues[0]),
        "n": float(len(clean)),
    }


def factor_attribution(
    strategy: pd.Series, factors: pd.DataFrame, maxlags: int = 5
) -> dict[str, float]:
    frame = pd.concat([strategy.rename("strategy"), factors], axis=1).dropna()
    if frame.empty:
        output = {"alpha_daily": np.nan, "alpha_hac_tstat": np.nan, "r_squared": np.nan}
        output.update({f"beta_{name}": np.nan for name in factors.columns})
        return output
    result = sm.OLS(frame.strategy, sm.add_constant(frame[factors.columns])).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    output = {
        "alpha_daily": float(result.params["const"]),
        "alpha_hac_tstat": float(result.tvalues["const"]),
        "r_squared": float(result.rsquared),
    }
    output.update({f"beta_{name}": float(result.params[name]) for name in factors.columns})
    return output
