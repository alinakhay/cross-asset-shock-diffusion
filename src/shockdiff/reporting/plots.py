from __future__ import annotations

from pathlib import Path

import matplotlib

# Reports are generated in CI/headless research jobs, never an interactive GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from shockdiff.features.regimes import historical_quintile

COLORS = {
    "navy": "#17324D",
    "blue": "#2878B5",
    "orange": "#E07A2D",
    "gray": "#697680",
    "red": "#B33A3A",
}


def set_research_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.18,
            "figure.dpi": 140,
            "savefig.dpi": 220,
        },
    )


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def distribution(series: pd.Series, title: str, path: str | Path) -> None:
    set_research_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(series.dropna(), bins=60, stat="density", color=COLORS["blue"], ax=ax)
    ax.axvline(0, color=COLORS["gray"], lw=1)
    ax.set_title(title)
    ax.set_ylabel("Density")
    _save(fig, path)


def equity_and_drawdown(returns: pd.DataFrame, path: str | Path) -> None:
    set_research_style()
    equity = (1 + returns[["gross_return", "net_return"]]).cumprod()
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    equity.plot(ax=axes[0], color=[COLORS["blue"], COLORS["orange"]])
    axes[0].set_title("Gross and net cumulative wealth")
    axes[0].set_ylabel("Growth of 1.0")
    drawdown = equity.net_return / equity.net_return.cummax() - 1
    axes[1].fill_between(drawdown.index, drawdown, 0, color=COLORS["red"], alpha=0.65)
    axes[1].set_title("Net drawdown")
    axes[1].set_ylabel("Drawdown")
    _save(fig, path)


def strategy_diagnostics(returns: pd.DataFrame, output_dir: str | Path) -> None:
    set_research_style()
    output = Path(output_dir)
    rolling = returns.net_return.rolling(126, min_periods=63)
    series = {
        "rolling_sharpe.png": (
            rolling.mean() / rolling.std() * np.sqrt(252),
            "126-day rolling net Sharpe",
            "Sharpe",
        ),
        "turnover.png": (
            returns.turnover.rolling(20).mean(),
            "20-day average turnover",
            "Weight turnover",
        ),
    }
    for filename, (values, title, ylabel) in series.items():
        fig, ax = plt.subplots(figsize=(10, 4.5))
        values.plot(ax=ax, color=COLORS["blue"])
        ax.axhline(0, color=COLORS["gray"], lw=1)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _save(fig, output / filename)
    annual = returns.net_return.groupby(returns.index.year).apply(lambda x: (1 + x).prod() - 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    annual.plot.bar(ax=ax, color=np.where(annual >= 0, COLORS["blue"], COLORS["red"]))
    ax.axhline(0, color=COLORS["gray"], lw=1)
    ax.set_title("Net performance by calendar year")
    ax.set_ylabel("Return")
    _save(fig, output / "performance_by_year.png")


def cost_sensitivity(
    returns: pd.DataFrame, scenarios_bps: list[float], path: str | Path
) -> pd.DataFrame:
    rows = []
    for bps in scenarios_bps:
        net = returns.gross_return - returns.turnover * bps / 10_000
        vol = net.std(ddof=1)
        rows.append(
            {
                "cost_bps": bps,
                "annualized_return": (1 + net).prod() ** (252 / len(net)) - 1,
                "sharpe": net.mean() / vol * np.sqrt(252) if vol > 0 else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    set_research_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(frame.cost_bps, frame.sharpe, marker="o", color=COLORS["orange"])
    ax.axhline(0, color=COLORS["gray"], lw=1)
    ax.set_title("Transaction-cost sensitivity")
    ax.set_xlabel("Cost per unit turnover (bps)")
    ax.set_ylabel("Net annualized Sharpe")
    _save(fig, path)
    return frame


def ic_through_time(ic: pd.Series, path: str | Path) -> None:
    set_research_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ic.rolling(63, min_periods=30).mean().plot(ax=ax, color=COLORS["blue"])
    ax.axhline(0, color=COLORS["gray"], lw=1)
    ax.set_title("63-day rolling Spearman rank IC")
    ax.set_ylabel("Rank IC")
    _save(fig, path)


def alpha_surface(
    gap: pd.DataFrame, coherence: pd.Series, forward: pd.DataFrame, path: str | Path
) -> pd.DataFrame:
    records = []
    coherence_groups = historical_quintile(coherence)
    for date in gap.index.intersection(forward.index).intersection(coherence.index):
        g, f = gap.loc[date], forward.loc[date]
        try:
            gap_q = pd.qcut(g.rank(method="first"), 5, labels=False) + 1
        except ValueError:
            continue
        coh_q = int(coherence_groups.loc[date]) if pd.notna(coherence_groups.loc[date]) else None
        if coh_q is not None:
            records.extend(
                {"gap_q": int(gap_q[t]), "coherence_q": coh_q, "forward": f[t]}
                for t in g.index
                if pd.notna(gap_q[t]) and pd.notna(f[t])
            )
    frame = pd.DataFrame(records)
    pivot = (
        frame.pivot_table(index="coherence_q", columns="gap_q", values="forward", aggfunc="mean")
        if len(frame)
        else pd.DataFrame()
    )
    set_research_style()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot * 10_000,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".1f",
        ax=ax,
        cbar_kws={"label": "Forward residual return (bps)"},
    )
    ax.set_title("Absorption Gap × Shock Coherence")
    ax.set_xlabel("Absorption Gap quantile")
    ax.set_ylabel("Shock Coherence quantile")
    _save(fig, path)
    return pivot
