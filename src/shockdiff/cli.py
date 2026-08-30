from __future__ import annotations

import json
from pathlib import Path

import typer

from shockdiff.config import load_config
from shockdiff.data.cache import ParquetCache
from shockdiff.data.universe import configured_universe
from shockdiff.data.validation import validate_ohlcv
from shockdiff.data.yahoo import YahooFinanceProvider
from shockdiff.logging import configure_logging
from shockdiff.pipeline import run_pipeline
from shockdiff.reporting.report import build_report

app = typer.Typer(help="Cross-Asset Shock Diffusion research platform.")
data_app = typer.Typer()
pipeline_app = typer.Typer()
report_app = typer.Typer()
research_app = typer.Typer()
backtest_app = typer.Typer()
features_app = typer.Typer()
app.add_typer(data_app, name="data")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(report_app, name="report")
app.add_typer(research_app, name="research")
app.add_typer(backtest_app, name="backtest")
app.add_typer(features_app, name="features")


@data_app.command("download")
def download(config: Path = typer.Option(..., exists=True)) -> None:
    cfg = load_config(config)
    d = cfg.section("data")
    assets, factors = configured_universe(cfg.values, cfg.path)
    tickers = list(dict.fromkeys(assets + factors))
    YahooFinanceProvider(ParquetCache(d["cache_dir"]), d.get("auto_adjust", True)).fetch(
        tickers, d["start"], d.get("end")
    )
    typer.echo(f"Cached {len(tickers)} instruments")


@data_app.command("validate")
def validate(config: Path = typer.Option(..., exists=True)) -> None:
    cfg = load_config(config)
    d = cfg.section("data")
    assets, factors = configured_universe(cfg.values, cfg.path)
    tickers = list(dict.fromkeys(assets + factors))
    cache = ParquetCache(d["cache_dir"])
    output = {
        t: [x.__dict__ for x in validate_ohlcv(t, cache.get(t))]
        if cache.get(t) is not None
        else [{"severity": "error", "code": "missing_cache"}]
        for t in tickers
    }
    typer.echo(json.dumps(output, indent=2))


def _pipeline(config: Path, synthetic: bool) -> None:
    configure_logging()
    result = run_pipeline(load_config(config), synthetic)
    typer.echo(
        json.dumps({"status": result["empirical_status"], "metrics": result["metrics"]}, indent=2)
    )


@pipeline_app.command("run")
def pipeline_run(
    config: Path = typer.Option(..., exists=True),
    synthetic: bool = typer.Option(False, help="Use deterministic offline data."),
) -> None:
    _pipeline(config, synthetic)


@research_app.command("run")
def research_run(
    config: Path = typer.Option(..., exists=True), synthetic: bool = typer.Option(False)
) -> None:
    _pipeline(config, synthetic)


@backtest_app.command("run")
def backtest_run(
    config: Path = typer.Option(..., exists=True), synthetic: bool = typer.Option(False)
) -> None:
    _pipeline(config, synthetic)


@features_app.command("build")
def features_build(
    config: Path = typer.Option(..., exists=True), synthetic: bool = typer.Option(False)
) -> None:
    _pipeline(config, synthetic)


@report_app.command("build")
def report_build(config: Path = typer.Option(..., exists=True)) -> None:
    typer.echo(build_report(load_config(config)))


if __name__ == "__main__":
    app()
