"""Plotting utilities for Phase 5 evaluation and Phase 6 ablation diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval.phase5 import compute_rolling_sharpe


def plot_cumulative_wealth(
    series_map: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: str | Path,
    title: str = "OOS Cumulative Net Wealth (5 bps, 2005-2025)",
) -> Path:
    """Plot cumulative wealth (base 1.0) across models."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for label, (dates, net_ret) in series_map.items():
        dt = pd.to_datetime(dates)
        wealth = np.cumprod(1.0 + np.clip(np.asarray(net_ret, dtype=np.float64), -0.99, None))
        ax.plot(dt, wealth, label=label, linewidth=1.6)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Wealth (Start = 1.0)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_rolling_sharpe(
    series_map: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: str | Path,
    window: int = 252,
    title: str = "Rolling 1-Year (252-Day) OOS Sharpe Ratio (5 bps)",
) -> Path:
    """Plot trailing 252-day annualised Sharpe across models."""
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for label, (dates, net_ret) in series_map.items():
        dt = pd.to_datetime(dates)
        rs = compute_rolling_sharpe(net_ret, window=window)
        ax.plot(dt, rs, label=label, linewidth=1.3, alpha=0.9)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling 252-Day Sharpe")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_subperiod_sharpes(
    sub_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "Subperiod Sharpe Comparison (5 bps, 2005-2025)",
) -> Path:
    """Grouped bar chart of Sharpe across calendar subperiods."""
    piv = sub_df.pivot(index="subperiod", columns="model", values="sharpe")
    ax = piv.plot(kind="bar", figsize=(11, 5.0), width=0.8)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Subperiod")
    ax.set_ylabel("Annualised Sharpe")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_india_variants(
    var_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "India Realism Variants (Sharpe / Info Ratio at 5 bps)",
) -> Path:
    """Bar chart comparing Idealised L/S, F&O-Restricted L/S, Capacity Caps, and Long-Only."""
    piv = var_df.pivot(index="variant", columns="model", values="sharpe")
    ax = piv.plot(kind="bar", figsize=(11, 5.0), width=0.78)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Portfolio / Realism Variant")
    ax.set_ylabel("Sharpe / Info Ratio")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right")
    plt.legend(fontsize=8)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    return out
