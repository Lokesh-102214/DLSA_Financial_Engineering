"""Phase 5 evaluation: factor-adjusted alpha, subperiods, bootstrap CIs, and India-specific variants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats

from portfolio.core import BacktestReport, backtest_signals, compute_portfolio_returns_torch, normalise_weights


@dataclass
class AlphaRegressionResult:
    """Newey-West HAC factor regression summary."""

    alpha_daily: float
    alpha_ann: float
    t_stat_nw: float
    p_value: float
    r2: float
    n_obs: int
    betas: dict[str, float]


@dataclass
class BootstrapDiffResult:
    """Block-bootstrap Sharpe difference test result."""

    sharpe_a: float
    sharpe_b: float
    sharpe_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot: int
    block_size: int


@dataclass
class IndiaCostBreakdown:
    """One-way realistic Indian equity / F&O cost breakdown (in bps)."""

    delivery_one_way_bps: float
    futures_one_way_bps: float
    blended_ls_one_way_bps: float


def compute_performance_summary(
    daily_returns: np.ndarray,
    daily_turnover: np.ndarray | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute annualised mean, vol, Sharpe, max drawdown, and hit rate from a daily return array."""
    r = np.asarray(daily_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return {
            "ann_mean": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
            "avg_turnover": 0.0,
            "n_days": float(len(r)),
        }
    mean_d = float(r.mean())
    std_d = float(r.std(ddof=0))
    ann_mean = mean_d * periods_per_year
    ann_vol = std_d * np.sqrt(periods_per_year)
    sharpe = (ann_mean / ann_vol) if ann_vol > 1e-12 else 0.0
    cum_eq = np.cumprod(1.0 + np.clip(r, -0.99, None))
    peak = np.maximum.accumulate(cum_eq)
    mdd = float(np.min((cum_eq / peak) - 1.0))
    hit_rate = float((r > 0.0).mean())
    avg_to = float(np.mean(daily_turnover)) if daily_turnover is not None and len(daily_turnover) > 0 else 0.0
    return {
        "ann_mean": ann_mean,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "hit_rate": hit_rate,
        "avg_turnover": avg_to,
        "n_days": float(len(r)),
    }


def compute_factor_alpha(
    strategy_returns: np.ndarray,
    factors: np.ndarray,
    factor_names: list[str] | tuple[str, ...],
    nw_lags: int = 5,
    periods_per_year: float = 252.0,
) -> AlphaRegressionResult:
    """Regress daily strategy returns on factors with Newey-West HAC standard errors."""
    y = np.asarray(strategy_returns, dtype=np.float64)
    F = np.asarray(factors, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]

    valid = np.isfinite(y) & np.all(np.isfinite(F), axis=1)
    y = y[valid]
    F = F[valid]
    T, K = F.shape
    if T <= K + 2:
        return AlphaRegressionResult(0.0, 0.0, 0.0, 1.0, 0.0, int(T), {n: 0.0 for n in factor_names})

    X = np.column_stack([np.ones(T, dtype=np.float64), F])  # (T, K+1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    theta = XtX_inv @ (X.T @ y)
    resid = y - X @ theta

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-16 else 0.0

    # Newey-West HAC covariance matrix with Bartlett kernel
    Xe = X * resid[:, None]
    S = Xe.T @ Xe
    L = min(max(int(nw_lags), 0), T - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = Xe[lag:].T @ Xe[:-lag]
        S = S + w * (gamma_l + gamma_l.T)

    # Small-sample DOF correction T / (T - K - 1)
    dof_corr = T / max(T - K - 1, 1)
    cov_nw = dof_corr * (XtX_inv @ S @ XtX_inv)
    se_alpha = float(np.sqrt(max(cov_nw[0, 0], 1e-18)))

    alpha_daily = float(theta[0])
    alpha_ann = alpha_daily * periods_per_year
    t_stat = alpha_daily / se_alpha if se_alpha > 1e-16 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(T - K - 1, 1)))
    betas = {str(name): float(theta[idx + 1]) for idx, name in enumerate(factor_names)}

    return AlphaRegressionResult(
        alpha_daily=alpha_daily,
        alpha_ann=alpha_ann,
        t_stat_nw=t_stat,
        p_value=p_val,
        r2=r2,
        n_obs=int(T),
        betas=betas,
    )


def compute_rolling_sharpe(
    daily_returns: np.ndarray,
    window: int = 252,
    periods_per_year: float = 252.0,
) -> np.ndarray:
    """Compute rolling annualised Sharpe ratio over a trailing window."""
    r = pd.Series(np.asarray(daily_returns, dtype=np.float64))
    mean = r.rolling(window, min_periods=window).mean()
    std = r.rolling(window, min_periods=window).std(ddof=0)
    sr = (mean / std.replace(0.0, np.nan)) * np.sqrt(periods_per_year)
    return sr.to_numpy(dtype=np.float64)


def compute_subperiod_metrics(
    dates: np.ndarray,
    daily_returns: np.ndarray,
    subperiods: list[tuple[str, str, str]] | None = None,
) -> list[dict]:
    """Compute performance metrics across calendar subperiods."""
    if subperiods is None:
        subperiods = [
            ("2005-2007 (Pre-GFC)", "2005-01-01", "2007-12-31"),
            ("2008-2009 (GFC)", "2008-01-01", "2009-12-31"),
            ("2010-2014 (Post-GFC)", "2010-01-01", "2014-12-31"),
            ("2015-2019 (Pre-COVID)", "2015-01-01", "2019-12-31"),
            ("2020-2025 (COVID & After)", "2020-01-01", "2025-12-31"),
        ]
    dt = pd.to_datetime(dates)
    r = np.asarray(daily_returns, dtype=np.float64)
    rows: list[dict] = []
    for label, start_s, end_s in subperiods:
        mask = (dt >= pd.Timestamp(start_s)) & (dt <= pd.Timestamp(end_s))
        if int(mask.sum()) < 20:
            continue
        stats_d = compute_performance_summary(r[mask])
        rows.append({"subperiod": label, **stats_d})
    return rows


def compute_vol_regime_metrics(
    daily_returns: np.ndarray,
    market_returns: np.ndarray,
    vol_window: int = 20,
) -> list[dict]:
    """Split strategy performance into Low / Medium / High lagged market-volatility terciles."""
    r = np.asarray(daily_returns, dtype=np.float64)
    mkt = pd.Series(np.asarray(market_returns, dtype=np.float64))
    lagged_vol = mkt.rolling(vol_window, min_periods=vol_window).std(ddof=0).shift(1).to_numpy()

    valid = np.isfinite(r) & np.isfinite(lagged_vol)
    if int(valid.sum()) < 60:
        return []

    v_vals = lagged_vol[valid]
    q33, q67 = np.quantile(v_vals, [1.0 / 3.0, 2.0 / 3.0])

    regimes = [
        ("Low Vol", valid & (lagged_vol <= q33)),
        ("Medium Vol", valid & (lagged_vol > q33) & (lagged_vol <= q67)),
        ("High Vol", valid & (lagged_vol > q67)),
    ]
    rows: list[dict] = []
    for label, m in regimes:
        stats_d = compute_performance_summary(r[m])
        rows.append({"regime": label, **stats_d})
    return rows


def block_bootstrap_sharpe_diff(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    block_size: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
    periods_per_year: float = 252.0,
) -> BootstrapDiffResult:
    """Paired circular block-bootstrap confidence interval for Sharpe(A) - Sharpe(B)."""
    a = np.asarray(ret_a, dtype=np.float64)
    b = np.asarray(ret_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    T = len(a)

    def _sr(x: np.ndarray) -> float:
        s = float(x.std(ddof=0))
        return float((x.mean() / s) * np.sqrt(periods_per_year)) if s > 1e-12 else 0.0

    sr_a = _sr(a)
    sr_b = _sr(b)
    diff_obs = sr_a - sr_b
    if T < block_size + 5:
        return BootstrapDiffResult(sr_a, sr_b, diff_obs, diff_obs, diff_obs, 1.0, 0, block_size)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_size))
    offsets = np.arange(block_size)[None, :]

    # Vectorised circular block sampling in chunks for speed
    diffs = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)[:, None]
        sample_idx = ((starts + offsets) % T).reshape(-1)[:T]
        sa = a[sample_idx]
        sb = b[sample_idx]
        diffs[idx] = _sr(sa) - _sr(sb)

    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    # Centered bootstrap p-value under H0: diff == 0
    centered = diffs - diffs.mean()
    p_val = float(np.mean(np.abs(centered) >= abs(diff_obs)))
    return BootstrapDiffResult(
        sharpe_a=sr_a,
        sharpe_b=sr_b,
        sharpe_diff=diff_obs,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_val,
        n_boot=n_boot,
        block_size=block_size,
    )


def compute_india_cost_bps(cost_cfg: dict) -> IndiaCostBreakdown:
    """Compute realistic one-way Indian cash delivery, futures, and blended L/S costs (bps)."""
    brok = float(cost_cfg.get("brokerage_bps", 1.0))
    stt_del = float(cost_cfg.get("stt_delivery_bps", 10.0))
    stt_fut_sell = float(cost_cfg.get("stt_futures_sell_bps", 2.0))
    exch = float(cost_cfg.get("exchange_txn_bps", 0.32))
    stamp_buy = float(cost_cfg.get("stamp_duty_buy_bps", 1.5))
    sebi = float(cost_cfg.get("sebi_turnover_bps", 0.01))
    gst = float(cost_cfg.get("gst_rate_on_services", 0.18))

    services_tax = gst * (brok + exch + sebi)
    # Average one-way stamp duty is half of buy-only stamp duty (0.75 bps)
    delivery_one_way = brok + stt_del + exch + sebi + 0.5 * stamp_buy + services_tax
    # Single-stock futures: no delivery STT, sell-side STT averaged one-way (~1.0 bps), negligible stamp (0.1 bps avg)
    futures_one_way = brok + 0.5 * stt_fut_sell + (0.5 * exch) + sebi + 0.1 + gst * (brok + 0.5 * exch + sebi)
    # Long cash delivery (50% gross) + Short futures (50% gross)
    blended_ls = 0.5 * delivery_one_way + 0.5 * futures_one_way
    return IndiaCostBreakdown(
        delivery_one_way_bps=float(delivery_one_way),
        futures_one_way_bps=float(futures_one_way),
        blended_ls_one_way_bps=float(blended_ls),
    )


def apply_fno_short_restriction(
    raw_signals: np.ndarray,
    valid_mask: np.ndarray,
    is_fno: np.ndarray,
    dollar_neutral: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict short signals (< 0) strictly to F&O-eligible stocks, keeping longs across full universe.

    If dollar_neutral=True, performs iterative projection so that non-F&O stocks never become net short
    while total net exposure stays near zero.
    """
    sig = np.where(valid_mask, raw_signals, 0.0).astype(np.float32)
    allow_short = valid_mask & is_fno
    restricted = np.where((sig < 0.0) & (~allow_short), 0.0, sig).astype(np.float32)
    eff_mask = valid_mask & ((restricted >= 0.0) | allow_short)

    if dollar_neutral:
        # Scale positive and negative legs independently to sum to +0.5 and -0.5 where both exist
        pos = np.maximum(restricted, 0.0)
        neg = np.minimum(restricted, 0.0)
        pos_sum = pos.sum(axis=1, keepdims=True)
        neg_sum = np.abs(neg).sum(axis=1, keepdims=True)
        has_both = (pos_sum > 1e-8) & (neg_sum > 1e-8)
        w_pos = np.where(has_both, 0.5 * pos / np.maximum(pos_sum, 1e-8), 0.0)
        w_neg = np.where(has_both, 0.5 * neg / np.maximum(neg_sum, 1e-8), 0.0)
        restricted = (w_pos + w_neg).astype(np.float32)

    return restricted, eff_mask


def apply_capacity_cap(
    weights: np.ndarray,
    med_traded_val_lag1: np.ndarray,
    aum_inr: float,
    max_adv_frac: float = 0.05,
) -> np.ndarray:
    """Cap |w_{i,t}| <= (max_adv_frac * ADV_{i,t}) / AUM and re-normalise L1=1 per day."""
    adv = np.nan_to_num(med_traded_val_lag1, nan=0.0, posinf=0.0, neginf=0.0)
    cap = np.maximum((max_adv_frac * adv) / max(float(aum_inr), 1.0), 0.0)
    capped = np.clip(weights, -cap, cap)
    l1 = np.abs(capped).sum(axis=1, keepdims=True)
    return np.where(l1 > 1e-8, capped / np.maximum(l1, 1e-8), 0.0).astype(np.float32)


def evaluate_long_only_leg(
    raw_signals: np.ndarray,
    valid_mask: np.ndarray,
    forward_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    cost_bps: float = 5.0,
) -> dict[str, float]:
    """Evaluate the long-only leg (w >= 0, sum w = 1) both absolute and benchmark-relative."""
    pos_sig = np.where(valid_mask & (raw_signals > 0.0), raw_signals, 0.0).astype(np.float32)
    pos_mask = valid_mask & (pos_sig > 0.0)
    rep_abs = backtest_signals(pos_sig, pos_mask, forward_returns, cost_bps=cost_bps, dollar_neutral=False)

    bm = np.asarray(benchmark_returns, dtype=np.float64)
    active = np.abs(rep_abs.daily_net_returns) > 0.0
    if int(active.sum()) < 2:
        return {
            "abs_ann_mean": 0.0,
            "abs_ann_vol": 0.0,
            "abs_sharpe": 0.0,
            "rel_ann_mean": 0.0,
            "tracking_error": 0.0,
            "info_ratio": 0.0,
            "avg_turnover": 0.0,
            "avg_positions": 0.0,
        }
    rel_ret = rep_abs.daily_net_returns[active] - bm[active]
    rel_stats = compute_performance_summary(rel_ret)
    return {
        "abs_ann_mean": rep_abs.ann_mean,
        "abs_ann_vol": rep_abs.ann_vol,
        "abs_sharpe": rep_abs.sharpe,
        "rel_ann_mean": rel_stats["ann_mean"],
        "tracking_error": rel_stats["ann_vol"],
        "info_ratio": rel_stats["sharpe"],
        "avg_turnover": rep_abs.avg_daily_turnover,
        "avg_positions": rep_abs.avg_active_positions,
    }


@torch.no_grad()
def evaluate_india_variants(
    raw_signals: np.ndarray,
    valid_mask: np.ndarray,
    forward_returns: np.ndarray,
    is_fno: np.ndarray,
    med_traded_val_lag1: np.ndarray,
    benchmark_returns: np.ndarray,
    cost_schedule: IndiaCostBreakdown,
    cost_bps: float = 5.0,
) -> list[dict]:
    """Run all Slide-12 India realism variants for one signal matrix (T_oos, N)."""
    rows: list[dict] = []

    def _add_rep(variant: str, rep: BacktestReport, eval_bps: float) -> None:
        rows.append({
            "variant": variant,
            "cost_bps": float(eval_bps),
            "ann_mean": rep.ann_mean,
            "ann_vol": rep.ann_vol,
            "sharpe": rep.sharpe,
            "max_drawdown": rep.max_drawdown,
            "hit_rate": rep.hit_rate,
            "avg_turnover": rep.avg_daily_turnover,
            "avg_positions": rep.avg_active_positions,
        })

    # 1. Idealised long-short (at base cost and realistic blended cost)
    rep_ideal = backtest_signals(raw_signals, valid_mask, forward_returns, cost_bps=cost_bps)
    _add_rep("idealised_ls", rep_ideal, cost_bps)
    rep_ideal_real = backtest_signals(
        raw_signals, valid_mask, forward_returns, cost_bps=cost_schedule.blended_ls_one_way_bps
    )
    _add_rep("idealised_ls_india_cost", rep_ideal_real, cost_schedule.blended_ls_one_way_bps)

    # 2. F&O-restricted long-short (shorts only in is_fno)
    fno_sig, fno_mask = apply_fno_short_restriction(raw_signals, valid_mask, is_fno, dollar_neutral=True)
    rep_fno = backtest_signals(fno_sig, fno_mask, forward_returns, cost_bps=cost_bps)
    _add_rep("fno_restricted_ls", rep_fno, cost_bps)
    rep_fno_real = backtest_signals(
        fno_sig, fno_mask, forward_returns, cost_bps=cost_schedule.blended_ls_one_way_bps
    )
    _add_rep("fno_restricted_ls_india_cost", rep_fno_real, cost_schedule.blended_ls_one_way_bps)

    # 3. Long-only leg (benchmark-relative)
    lo = evaluate_long_only_leg(raw_signals, valid_mask, forward_returns, benchmark_returns, cost_bps=cost_bps)
    rows.append({
        "variant": "long_only_vs_benchmark",
        "cost_bps": float(cost_bps),
        "ann_mean": lo["rel_ann_mean"],
        "ann_vol": lo["tracking_error"],
        "sharpe": lo["info_ratio"],
        "max_drawdown": np.nan,
        "hit_rate": np.nan,
        "avg_turnover": lo["avg_turnover"],
        "avg_positions": lo["avg_positions"],
    })
    rows.append({
        "variant": "long_only_absolute",
        "cost_bps": float(cost_bps),
        "ann_mean": lo["abs_ann_mean"],
        "ann_vol": lo["abs_ann_vol"],
        "sharpe": lo["abs_sharpe"],
        "max_drawdown": np.nan,
        "hit_rate": np.nan,
        "avg_turnover": lo["avg_turnover"],
        "avg_positions": lo["avg_positions"],
    })

    # 4. Capacity-capped long-short (5% of 20-day median ADV at INR 50 Cr and INR 250 Cr AUM)
    w_base = normalise_weights(
        torch.from_numpy(raw_signals.astype(np.float32)),
        torch.from_numpy(valid_mask.astype(bool)),
    ).numpy()
    for aum_label, aum_inr in [("cap_50cr_5pct_adv", 5e8), ("cap_250cr_5pct_adv", 2.5e9)]:
        w_cap = apply_capacity_cap(w_base, med_traded_val_lag1, aum_inr=aum_inr, max_adv_frac=0.05)
        r_t = torch.from_numpy(forward_returns.astype(np.float32))
        _, net_t, turn_t = compute_portfolio_returns_torch(
            torch.from_numpy(w_cap), r_t, cost_bps=cost_bps, use_drifted_turnover=True
        )
        active = np.abs(w_cap).sum(axis=1) > 1e-6
        s = compute_performance_summary(net_t.numpy()[active], turn_t.numpy()[active])
        rows.append({
            "variant": aum_label,
            "cost_bps": float(cost_bps),
            "ann_mean": s["ann_mean"],
            "ann_vol": s["ann_vol"],
            "sharpe": s["sharpe"],
            "max_drawdown": s["max_drawdown"],
            "hit_rate": s["hit_rate"],
            "avg_turnover": s["avg_turnover"],
            "avg_positions": float((np.abs(w_cap[active]) > 1e-6).sum(axis=1).mean()) if active.any() else 0.0,
        })

    return rows


def evaluate_liquidity_buckets(
    raw_signals: np.ndarray,
    valid_mask: np.ndarray,
    forward_returns: np.ndarray,
    med_traded_val_lag1: np.ndarray,
    cost_bps: float = 5.0,
) -> list[dict]:
    """Evaluate signal performance separately inside Top 300, 301-500, and 501-1000 liquidity buckets."""
    T, N = raw_signals.shape
    adv = np.where(valid_mask & np.isfinite(med_traded_val_lag1), med_traded_val_lag1, -1.0)
    # Daily descending rank among valid stocks (0 = most liquid)
    order = np.argsort(-adv, axis=1)
    ranks = np.empty_like(order)
    rows_idx = np.arange(T)[:, None]
    ranks[rows_idx, order] = np.arange(N)[None, :]

    buckets = [
        ("Top 1-300", valid_mask & (ranks < 300)),
        ("Rank 301-500", valid_mask & (ranks >= 300) & (ranks < 500)),
        ("Rank 501-1000", valid_mask & (ranks >= 500) & (ranks < 1000)),
    ]
    out: list[dict] = []
    for label, b_mask in buckets:
        rep = backtest_signals(raw_signals, b_mask, forward_returns, cost_bps=cost_bps)
        out.append({
            "bucket": label,
            "cost_bps": float(cost_bps),
            "ann_mean": rep.ann_mean,
            "ann_vol": rep.ann_vol,
            "sharpe": rep.sharpe,
            "max_drawdown": rep.max_drawdown,
            "avg_turnover": rep.avg_daily_turnover,
            "avg_positions": rep.avg_active_positions,
        })
    return out
