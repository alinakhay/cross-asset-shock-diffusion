from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from shockdiff.data.base import REQUIRED_COLUMNS


@dataclass(frozen=True)
class ValidationIssue:
    ticker: str
    severity: str
    code: str
    detail: str


def validate_ohlcv(ticker: str, frame: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        return [ValidationIssue(ticker, "error", "missing_columns", str(sorted(missing)))]
    checks = {
        "duplicate_timestamp": frame.index.duplicated().any(),
        "non_monotonic_time": not frame.index.is_monotonic_increasing,
        "nonpositive_price": (frame[["open", "high", "low", "close"]] <= 0).any().any(),
        "high_below_low": (frame.high < frame.low).any(),
        # Vendor adjustment arithmetic can differ at machine precision.
        "open_outside_range": (
            ((frame.open > frame.high) & ~np.isclose(frame.open, frame.high))
            | ((frame.open < frame.low) & ~np.isclose(frame.open, frame.low))
        ).any(),
        "close_outside_range": (
            ((frame.close > frame.high) & ~np.isclose(frame.close, frame.high))
            | ((frame.close < frame.low) & ~np.isclose(frame.close, frame.low))
        ).any(),
        "negative_volume": (frame.volume < 0).any(),
    }
    issues.extend(
        ValidationIssue(ticker, "error", code, "one or more rows failed")
        for code, failed in checks.items()
        if failed
    )
    returns = frame.close.pct_change(fill_method=None)
    if (returns.abs() > 0.50).any():
        issues.append(
            ValidationIssue(
                ticker, "warning", "corporate_action_jump", "absolute adjusted return > 50%"
            )
        )
    if not isinstance(frame.index, pd.DatetimeIndex):
        issues.append(
            ValidationIssue(ticker, "error", "invalid_index", "index is not DatetimeIndex")
        )
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        issues.append(ValidationIssue(ticker, "warning", "timezone", str(frame.index.tz)))
    return issues


def coverage_table(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    union = pd.DatetimeIndex(sorted(set().union(*(set(x.index) for x in data.values()))))
    for ticker, frame in data.items():
        rows.append(
            {
                "ticker": ticker,
                "start": frame.index.min(),
                "end": frame.index.max(),
                "rows": len(frame),
                "coverage": len(frame.index.intersection(union)) / max(len(union), 1),
                "missing_pct": float(frame[list(REQUIRED_COLUMNS)].isna().mean().mean()),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def align_panel(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for ticker, frame in data.items():
        tmp = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
        tmp["ticker"] = ticker
        tmp["date"] = tmp.index
        frames.append(tmp.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    return panel.replace([np.inf, -np.inf], np.nan)
