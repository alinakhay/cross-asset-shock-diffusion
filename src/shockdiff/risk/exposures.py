from __future__ import annotations

import pandas as pd


def exposure_diagnostics(
    weights: pd.DataFrame, betas: pd.DataFrame | None = None, sectors: pd.Series | None = None
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "gross": weights.abs().sum(axis=1),
            "net": weights.sum(axis=1),
            "concentration_hhi": weights.pow(2).sum(axis=1),
        }
    )
    if betas is not None:
        out["market_beta"] = (weights * betas.reindex_like(weights)).sum(axis=1)
    if sectors is not None:
        for sector in sectors.dropna().unique():
            members = sectors.index[sectors == sector]
            out[f"sector_{sector}"] = weights.reindex(columns=members).sum(axis=1)
    return out
