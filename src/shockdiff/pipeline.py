from __future__ import annotations

import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from shockdiff.backtest.engine import run_backtest
from shockdiff.config import ResearchConfig
from shockdiff.data.cache import ParquetCache
from shockdiff.data.synthetic import make_synthetic_market
from shockdiff.data.universe import configured_universe
from shockdiff.data.validation import align_panel, coverage_table, validate_ohlcv
from shockdiff.data.yahoo import YahooFinanceProvider
from shockdiff.factors.models import rolling_factor_model
from shockdiff.features.returns import decompose_returns, forward_open_returns
from shockdiff.features.volume import add_volume_features
from shockdiff.portfolio.simple import construct_weight_panel
from shockdiff.reporting.plots import (
    alpha_surface,
    cost_sensitivity,
    distribution,
    equity_and_drawdown,
    ic_through_time,
    strategy_diagnostics,
)
from shockdiff.reporting.report import build_report
from shockdiff.risk.metrics import performance_metrics
from shockdiff.signals.absorption_gap import (
    absorption_gap,
    signed_propagation_gap,
    standardized_absorption_gap,
)
from shockdiff.signals.loader import load_alpha_model
from shockdiff.signals.shock_coherence import compute_shock_coherence
from shockdiff.utils.reproducibility import write_manifest
from shockdiff.validation.statistics import hac_mean_tstat, ic_summary, information_coefficient

LOG = logging.getLogger(__name__)


def _wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    return panel[column].unstack("ticker").sort_index()


def _register_experiment(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_pipeline(config: ResearchConfig, synthetic: bool = False) -> dict[str, Any]:
    values = config.values
    assets, factors = configured_universe(values, config.path)
    tickers = list(dict.fromkeys(assets + factors))
    if synthetic:
        data = make_synthetic_market(tickers, seed=int(values["project"].get("seed", 42)))
        data_source = "deterministic synthetic fixture"
    else:
        dcfg = values["data"]
        provider = YahooFinanceProvider(
            ParquetCache(dcfg["cache_dir"]), auto_adjust=dcfg.get("auto_adjust", True)
        )
        data = provider.fetch(tickers, dcfg["start"], dcfg.get("end"))
        data_source = "Yahoo Finance adjusted OHLCV"
    issues = [issue for ticker, frame in data.items() for issue in validate_ohlcv(ticker, frame)]
    errors = [x for x in issues if x.severity == "error"]
    if errors:
        raise RuntimeError(f"Data validation failed: {errors[:5]}")
    LOG.info("%d/%d instruments valid", len(data), len(tickers))
    output = Path(values["project"].get("output_dir", "reports"))
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    coverage = coverage_table(data)
    coverage.to_csv(tables / "data_coverage.csv")
    panel = add_volume_features(
        decompose_returns(align_panel(data)), int(values["features"]["volume_lookback"])
    )
    returns, opens = _wide(panel, "return_cc"), _wide(panel, "open")
    assets = [x for x in assets if x not in factors]
    if len(assets) < 4:
        raise ValueError("At least four non-factor assets are required")
    fcfg = values["factor_model"]
    factor_result = rolling_factor_model(
        returns[assets],
        returns[factors],
        window=int(fcfg["window"]),
        min_periods=int(fcfg["min_periods"]),
        ridge_alpha=float(fcfg["ridge_alpha"]),
        method=str(fcfg["method"]),
    )
    gap = absorption_gap(factor_result.expected, returns[assets])
    gap_z = standardized_absorption_gap(
        gap, int(values["features"]["z_lookback"]), int(values["features"]["min_history"])
    )
    signed_gap = signed_propagation_gap(gap_z, factor_result.expected)
    scfg = values["signal"]
    coherence_market = str(scfg.get("coherence_market", "SPY"))
    market = returns[coherence_market] if coherence_market in returns else returns[factors[0]]
    coherence = compute_shock_coherence(
        market,
        returns[assets],
        factor_result.residual,
        _wide(panel, "abnormal_volume")[assets],
        _wide(panel, "return_id")[assets],
        _wide(panel, "clv")[assets],
        returns[factors],
        lookback=int(scfg.get("coherence_volatility_lookback", 63)),
        normalization_lookback=int(scfg.get("coherence_normalization_lookback", 126)),
        normalization_min_periods=int(scfg.get("coherence_min_history", 40)),
        component_clip=float(scfg.get("coherence_component_clip", 5.0)),
    )
    long_features = pd.DataFrame(
        {
            "signed_absorption_gap": signed_gap.stack(future_stack=True),
            "shock_coherence": coherence.score.reindex(signed_gap.index)
            .repeat(len(assets))
            .to_numpy(),
        }
    )
    model = load_alpha_model(str(values["signal"]["model"]))
    model.fit(long_features)
    scores = model.predict(long_features).unstack("ticker").reindex(columns=assets)
    pcfg = values["portfolio"]
    weights = construct_weight_panel(
        scores,
        long_quantile=float(pcfg["long_quantile"]),
        short_quantile=float(pcfg["short_quantile"]),
        gross_target=float(pcfg["gross_target"]),
        max_position=float(pcfg["max_position"]),
        sizing=str(pcfg["sizing"]),
        rebalance_every=int(pcfg.get("rebalance_every", 1)),
    )
    backtest = run_backtest(weights, opens[assets], float(values["costs"]["cost_bps"]))
    horizon = int(values["validation"]["target_horizon"])
    executable_forward = forward_open_returns(panel, horizon).unstack("ticker")[assets]
    rank_ic = information_coefficient(scores, executable_forward, "spearman")
    metrics = performance_metrics(backtest.returns.net_return, backtest.returns.turnover)
    metrics.update({f"ic_{k}": v for k, v in ic_summary(rank_ic).items()})
    metrics.update(
        {f"return_{k}": v for k, v in hac_mean_tstat(backtest.returns.net_return).items()}
    )
    pd.Series(metrics, name="value").to_csv(tables / "headline_metrics.csv")
    backtest.returns.to_csv(tables / "daily_returns.csv")
    rank_ic.to_csv(tables / "rank_ic.csv")
    distribution(
        gap_z.stack(), "Standardized Absorption Gap", figures / "absorption_gap_distribution.png"
    )
    distribution(coherence.score, "Shock Coherence", figures / "shock_coherence_distribution.png")
    equity_and_drawdown(backtest.returns, figures / "equity_drawdown.png")
    strategy_diagnostics(backtest.returns, figures)
    cost_table = cost_sensitivity(
        backtest.returns,
        [float(x) for x in values["costs"]["scenarios_bps"]],
        figures / "cost_sensitivity.png",
    )
    cost_table.to_csv(tables / "cost_sensitivity.csv", index=False)
    ic_through_time(rank_ic, figures / "rank_ic_through_time.png")
    surface = alpha_surface(
        signed_gap, coherence.score, executable_forward, figures / "alpha_surface.png"
    )
    surface.to_csv(tables / "alpha_surface.csv")
    manifest = write_manifest(
        config,
        tickers,
        (
            str(panel.index.get_level_values("date").min().date()),
            str(panel.index.get_level_values("date").max().date()),
        ),
        {
            "factor_model": fcfg,
            "signal": model.metadata(),
            "costs": values["costs"],
            "portfolio": pcfg,
            "synthetic": synthetic,
        },
        output / "run_manifest.json",
    )
    result = {
        "metrics": metrics,
        "manifest": manifest,
        "data_source": data_source,
        "issues": [x.__dict__ for x in issues],
        "empirical_status": "illustrative synthetic validation — not empirical evidence"
        if synthetic
        else "public-data empirical run",
        "artifacts": {"figures": str(figures), "tables": str(tables)},
    }
    (output / "latest_results.json").write_text(
        json.dumps(result, indent=2, default=str, sort_keys=True)
    )
    _register_experiment(
        output / "experiments.csv",
        {
            "experiment_id": f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{config.hash}",
            "timestamp": datetime.now(UTC).isoformat(),
            "config_hash": config.hash,
            "git_sha": manifest["git_sha"],
            "data_source": data_source,
            "sharpe": metrics["sharpe"],
            "rank_ic": metrics["ic_mean_ic"],
            "cost_bps": values["costs"]["cost_bps"],
        },
    )
    build_report(config, result)
    LOG.info("portfolio backtest and report complete")
    return result
