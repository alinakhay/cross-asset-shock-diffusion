from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from shockdiff.config import ResearchConfig


def build_report(config: ResearchConfig, results: dict[str, Any] | None = None) -> Path:
    output = Path(config.section("project").get("output_dir", "reports"))
    output.mkdir(parents=True, exist_ok=True)
    if results is None:
        latest = output / "latest_results.json"
        results = json.loads(latest.read_text()) if latest.exists() else None
    if results:
        status = results["empirical_status"]
        rows = "\n".join(
            f"| {k} | {v:.6g} |"
            for k, v in results["metrics"].items()
            if isinstance(v, (int, float))
        )
    else:
        status, rows = "Pending pipeline execution; no results are claimed.", "| status | pending |"
    markdown = f"""# Cross-Asset Shock Diffusion — Research Report

## Abstract

This report evaluates whether heterogeneous response to common traded-asset shocks predicts subsequent market-neutral residual returns. Result status: **{status}**.

## Research question and economic mechanism

The factor model estimates each asset's common-shock response using only observations through t−1. The difference between that response and the close-t observation is the Absorption Gap. Shock Coherence separates broad, confirmed information events from isolated residual noise. A positive signed gap is a propagation candidate; incoherent residuals are more plausibly reversal candidates.

## Data

Source: {results["data_source"] if results else "not yet loaded"}. Adjusted OHLCV is cached as Parquet. The ETF universe reduces, but does not eliminate, historical selection concerns.

## Methodology and timing

Signals formed with information through close t execute no earlier than open t+1 and earn open-to-open returns. Rolling betas and all time-series normalizers end at t−1. No same-close execution is permitted.

## Validation protocol

Model evaluation uses chronological walk-forward folds with purging and embargo for overlapping labels. Once the aggregate history has been inspected, those folds are temporal diagnostics rather than a genuinely untouched holdout.

## Empirical results

| Metric | Value |
|---|---:|
{rows}

Synthetic runs verify mechanics and must not be interpreted as evidence of alpha. A public-data run is required before answering the substantive research questions.

![Core alpha surface](figures/alpha_surface.png)

![Gross and net portfolio](figures/equity_drawdown.png)

## Portfolio, costs, and risk

The diagnostic baseline ranks assets cross-sectionally, builds dollar-balanced long and short books, caps positions, and reports a simple portfolio before optimization. Default cost is 5 bps per unit turnover, with explicit scenario support. Yahoo volume supports only a liquidity/capacity proxy—not institutional capacity or exchange-level execution claims.

## Robustness, regimes, alpha decay, and ablation

The code exposes chronological validation, block bootstrap inference, regime features, forward residual horizons, alternative baseline components, and parameterized research settings. New variants should be specified and timestamped before evaluation on future or independently sourced data.

## Statistical significance and factor attribution

Daily mean inference uses HAC standard errors; dependence-aware confidence intervals use block bootstrap. Strategy returns can be attributed to traded factor proxies to distinguish residual evidence from disguised beta.

## Limitations

Public Yahoo OHLCV lacks point-in-time constituents, quotes, spreads, queue position, borrow availability, and institutional execution data. ETF histories can contain product-selection effects. Cost and impact estimates are proxies. Results can be unstable across regimes, and multiple research comparisons reduce confidence in isolated findings.

## Conclusions and future research

The framework implements the research design without assuming a positive finding. Next steps are prospective public-data tests, stronger point-in-time equity membership, quote-level costs, borrow data, and timestamped tests of nonlinear interactions.
"""
    md_path = output / "research_report.md"
    md_path.write_text(markdown)
    body = (
        "<html><head><meta charset='utf-8'><style>body{max-width:900px;margin:40px auto;font:16px/1.55 system-ui;color:#172b3a}table{border-collapse:collapse}td,th{padding:6px 14px;border-bottom:1px solid #ddd}img{max-width:100%}code{background:#f3f5f6;padding:2px 4px}</style></head><body><pre style='white-space:pre-wrap;font:inherit'>"
        + html.escape(markdown)
        + "</pre></body></html>"
    )
    (output / "research_report.html").write_text(body)
    return md_path
