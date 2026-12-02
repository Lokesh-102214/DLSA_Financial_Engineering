"""Cross-sectional L1 weight normalisation, cost accounting, and Sharpe backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def normalise_weights(
    raw_signals: torch.Tensor,
    valid_mask: torch.Tensor,
    dollar_neutral: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply cross-sectional L1 normalisation sum_i |w_{i,t}| = 1 over valid stocks.

    Invalid stocks receive exactly 0 weight. If dollar_neutral=True, subtracts the
    cross-sectional mean over valid stocks before L1 normalisation.
    """
    masked = torch.where(valid_mask, raw_signals, torch.zeros_like(raw_signals))
    if dollar_neutral:
        counts = valid_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        mean = masked.sum(dim=-1, keepdim=True) / counts
        masked = torch.where(valid_mask, masked - mean, torch.zeros_like(masked))

    l1 = masked.abs().sum(dim=-1, keepdim=True)
    return torch.where(l1 > eps, masked / l1.clamp(min=eps), torch.zeros_like(masked))


def compute_portfolio_returns_torch(
    weights: torch.Tensor,
    next_returns: torch.Tensor,
    cost_bps: float = 0.0,
    prev_weights: torch.Tensor | None = None,
    prev_returns: torch.Tensor | None = None,
    use_drifted_turnover: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute gross returns, net returns, and daily turnover along consecutive days (B, N).

    Note: ``weights[t]`` are formed using information up to day t and earn ``next_returns[t]``
    (which is the return from t to t+1). Drifted weight entering day t rebalancing is:
        w_drifted[t] = w[t-1] * (1 + next_returns[t-1]) / (1 + R_p_gross[t-1])
    """
    clean_ret = torch.nan_to_num(next_returns, nan=0.0)
    gross_ret = (weights * clean_ret).sum(dim=-1)  # (B,)

    B, N = weights.shape
    c = float(cost_bps) / 10_000.0

    if prev_weights is None:
        init_prev = torch.zeros((1, N), dtype=weights.dtype, device=weights.device)
        w_prev = torch.cat([init_prev, weights[:-1]], dim=0)
        if use_drifted_turnover and B > 1:
            r_prev = torch.cat([torch.zeros((1, N), dtype=weights.dtype, device=weights.device), clean_ret[:-1]], dim=0)
            rp_prev = torch.cat([torch.zeros((1,), dtype=weights.dtype, device=weights.device), gross_ret[:-1]], dim=0)
            denom = (1.0 + rp_prev).clamp(min=0.1).unsqueeze(-1)
            w_drifted = w_prev * (1.0 + r_prev) / denom
        else:
            w_drifted = w_prev
    else:
        w_prev = torch.cat([prev_weights.unsqueeze(0), weights[:-1]], dim=0)
        if use_drifted_turnover:
            if prev_returns is not None:
                r0 = torch.nan_to_num(prev_returns, nan=0.0)
                rp0 = (prev_weights * r0).sum().unsqueeze(0)
            else:
                r0 = torch.zeros((N,), dtype=weights.dtype, device=weights.device)
                rp0 = torch.zeros((1,), dtype=weights.dtype, device=weights.device)
            r_prev = torch.cat([r0.unsqueeze(0), clean_ret[:-1]], dim=0)
            rp_prev = torch.cat([rp0, gross_ret[:-1]], dim=0)
            denom = (1.0 + rp_prev).clamp(min=0.1).unsqueeze(-1)
            w_drifted = w_prev * (1.0 + r_prev) / denom
        else:
            w_drifted = w_prev

    turnover = (weights - w_drifted).abs().sum(dim=-1)  # (B,)
    net_ret = gross_ret - c * turnover
    return gross_ret, net_ret, turnover


def negative_sharpe_loss(
    net_returns: torch.Tensor,
    periods_per_year: float = 252.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable negative annualised Sharpe ratio loss."""
    mean = net_returns.mean()
    std = net_returns.std(unbiased=False).clamp(min=eps)
    return -(mean / std) * (float(periods_per_year) ** 0.5)


def mean_variance_loss(
    net_returns: torch.Tensor,
    risk_aversion: float = 1.0,
    periods_per_year: float = 252.0,
) -> torch.Tensor:
    """Differentiable negative annualised mean-variance utility loss."""
    ann_mean = net_returns.mean() * float(periods_per_year)
    ann_var = net_returns.var(unbiased=False) * float(periods_per_year)
    return -(ann_mean - 0.5 * float(risk_aversion) * ann_var)


def compute_portfolio_loss(
    net_returns: torch.Tensor,
    turnover: torch.Tensor,
    loss_type: str = "sharpe",
    turnover_lambda: float = 0.0,
    risk_aversion: float = 1.0,
    periods_per_year: float = 252.0,
) -> torch.Tensor:
    """Unified Phase 3 portfolio training objective (Sharpe or mean-variance + turnover penalty)."""
    if loss_type == "sharpe":
        base = negative_sharpe_loss(net_returns, periods_per_year=periods_per_year)
    elif loss_type == "mean_variance":
        base = mean_variance_loss(net_returns, risk_aversion=risk_aversion, periods_per_year=periods_per_year)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    if turnover_lambda > 0.0:
        base = base + float(turnover_lambda) * turnover.mean()
    return base


@dataclass
class BacktestReport:
    """Summary performance and trading profile metrics."""

    ann_mean: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    hit_rate: float
    avg_daily_turnover: float
    avg_gross_exposure: float
    avg_net_exposure: float
    avg_active_positions: float
    n_days: int
    daily_gross_returns: np.ndarray
    daily_net_returns: np.ndarray
    daily_turnover: np.ndarray


@torch.no_grad()
def backtest_signals(
    raw_signals: np.ndarray,
    valid_mask: np.ndarray,
    forward_returns: np.ndarray,
    cost_bps: float = 0.0,
    dollar_neutral: bool = False,
    periods_per_year: float = 252.0,
) -> BacktestReport:
    """Evaluate raw signals (T, N) against forward returns (T, N) = R_{t+1}."""
    w_t = normalise_weights(
        torch.from_numpy(raw_signals.astype(np.float32)),
        torch.from_numpy(valid_mask.astype(bool)),
        dollar_neutral=dollar_neutral,
    )
    r_t = torch.from_numpy(forward_returns.astype(np.float32))

    gross_t, net_t, turn_t = compute_portfolio_returns_torch(w_t, r_t, cost_bps=cost_bps, use_drifted_turnover=True)

    w_np = w_t.numpy()
    gross = gross_t.numpy()
    net = net_t.numpy()
    turn = turn_t.numpy()

    active_days = (np.abs(w_np).sum(axis=1) > 1e-6)
    n_days = int(active_days.sum())
    if n_days == 0:
        return BacktestReport(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, gross, net, turn)

    net_active = net[active_days]
    mean_d = float(net_active.mean())
    std_d = float(net_active.std(ddof=0))
    ann_mean = mean_d * periods_per_year
    ann_vol = std_d * np.sqrt(periods_per_year)
    sharpe = (ann_mean / ann_vol) if ann_vol > 1e-12 else 0.0

    cum_eq = np.cumprod(1.0 + net_active)
    peak = np.maximum.accumulate(cum_eq)
    mdd = float(np.min((cum_eq / peak) - 1.0))
    hit_rate = float((net_active > 0).mean())

    avg_turn = float(turn[active_days].mean())
    avg_gross = float(np.abs(w_np[active_days]).sum(axis=1).mean())
    avg_net = float(w_np[active_days].sum(axis=1).mean())
    avg_pos = float((np.abs(w_np[active_days]) > 1e-6).sum(axis=1).mean())

    return BacktestReport(
        ann_mean=ann_mean,
        ann_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=mdd,
        hit_rate=hit_rate,
        avg_daily_turnover=avg_turn,
        avg_gross_exposure=avg_gross,
        avg_net_exposure=avg_net,
        avg_active_positions=avg_pos,
        n_days=n_days,
        daily_gross_returns=gross,
        daily_net_returns=net,
        daily_turnover=turn,
    )
