from __future__ import annotations

import numpy as np
import pandas as pd


def block_bootstrap_ci(
    series: pd.Series,
    statistic: str = "mean",
    block_size: int = 20,
    samples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    if statistic not in {"mean", "sharpe"}:
        raise ValueError("statistic must be 'mean' or 'sharpe'")
    if block_size < 1 or samples < 1:
        raise ValueError("block_size and samples must be positive")
    values = series.dropna().to_numpy()
    if len(values) < block_size:
        return (float("nan"), float("nan"))
    rng, estimates = np.random.default_rng(seed), []
    blocks_needed = int(np.ceil(len(values) / block_size))
    for _ in range(samples):
        starts = rng.integers(0, len(values) - block_size + 1, blocks_needed)
        draw = np.concatenate([values[s : s + block_size] for s in starts])[: len(values)]
        if statistic == "mean":
            estimates.append(np.mean(draw))
        else:
            volatility = np.std(draw, ddof=1)
            estimates.append(np.mean(draw) / volatility * np.sqrt(252) if volatility > 0 else np.nan)
    estimates = [value for value in estimates if np.isfinite(value)]
    if not estimates:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.quantile(estimates, [alpha / 2, 1 - alpha / 2]))
