"""Avellaneda-Lee style Ornstein-Uhlenbeck (AR(1)) parametric mean-reversion signal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class OUParams:
    """Estimated AR(1) / OU parameters over cumulative residual paths."""

    a: np.ndarray          # (T, N) intercept
    b: np.ndarray          # (T, N) AR(1) slope
    kappa_annual: np.ndarray  # (T, N) annualised mean-reversion speed
    mu: np.ndarray         # (T, N) equilibrium level
    sigma_eq: np.ndarray   # (T, N) equilibrium std
    s_score: np.ndarray    # (T, N) standardised mispricing score


@torch.no_grad()
def fit_ou_ar1(
    cum_paths: np.ndarray,
    path_valid: np.ndarray,
    max_b: float = 0.99,
    min_b: float = 0.01,
    periods_per_year: float = 252.0,
    batch_days: int = 256,
    device: str | torch.device = "cpu",
) -> OUParams:
    """Fit AR(1) X_{l+1} = a + b X_l + eps on each (T, N, L) cumulative residual path."""
    dev = torch.device(device)
    T, N, L = cum_paths.shape
    if L < 4:
        raise ValueError(f"Lookback L={L} is too short to fit AR(1)")

    a_out = np.full((T, N), np.nan, dtype=np.float32)
    b_out = np.full((T, N), np.nan, dtype=np.float32)
    kappa_out = np.full((T, N), np.nan, dtype=np.float32)
    mu_out = np.full((T, N), np.nan, dtype=np.float32)
    sig_out = np.full((T, N), np.nan, dtype=np.float32)
    s_out = np.full((T, N), np.nan, dtype=np.float32)

    m_steps = float(L - 1)
    for start in range(0, T, batch_days):
        end = min(start + batch_days, T)
        p_t = torch.from_numpy(cum_paths[start:end]).to(dev, dtype=torch.float64)
        v_t = torch.from_numpy(path_valid[start:end]).to(dev)

        x = p_t[:, :, :-1]   # (B, N, L-1)
        y = p_t[:, :, 1:]    # (B, N, L-1)

        mx = x.mean(dim=-1, keepdim=True)
        my = y.mean(dim=-1, keepdim=True)
        dx = x - mx
        dy = y - my

        var_x = (dx ** 2).sum(dim=-1)
        cov_xy = (dx * dy).sum(dim=-1)

        b = torch.where(var_x > 1e-16, cov_xy / var_x.clamp(min=1e-16), torch.zeros_like(var_x))
        a = my.squeeze(-1) - b * mx.squeeze(-1)

        resid = y - (a.unsqueeze(-1) + b.unsqueeze(-1) * x)
        var_eta = (resid ** 2).sum(dim=-1) / max(m_steps - 2.0, 1.0)

        mean_rev = v_t & (b > min_b) & (b < max_b)
        one_minus_b = (1.0 - b).clamp(min=1e-4)
        one_minus_b2 = (1.0 - b ** 2).clamp(min=1e-4)

        mu = a / one_minus_b
        sigma_eq = torch.sqrt(var_eta / one_minus_b2).clamp(min=1e-8)
        kappa = -torch.log(b.clamp(min=1e-6, max=0.9999)) * periods_per_year

        x_last = p_t[:, :, -1]
        s_score = (x_last - mu) / sigma_eq

        nan_t = torch.full_like(s_score, float("nan"))
        a_out[start:end] = torch.where(v_t, a, nan_t).float().cpu().numpy()
        b_out[start:end] = torch.where(v_t, b, nan_t).float().cpu().numpy()
        kappa_out[start:end] = torch.where(mean_rev, kappa, nan_t).float().cpu().numpy()
        mu_out[start:end] = torch.where(mean_rev, mu, nan_t).float().cpu().numpy()
        sig_out[start:end] = torch.where(mean_rev, sigma_eq, nan_t).float().cpu().numpy()
        s_out[start:end] = torch.where(mean_rev, s_score, nan_t).float().cpu().numpy()

    return OUParams(a=a_out, b=b_out, kappa_annual=kappa_out, mu=mu_out, sigma_eq=sig_out, s_score=s_out)


def compute_ou_signals(
    cum_paths: np.ndarray,
    path_valid: np.ndarray,
    mode: str = "stateful_threshold",
    enter_threshold: float = 1.25,
    exit_threshold: float = 0.50,
    min_kappa_annual: float = 8.4,   # Half-life <= ~30 days (252 / 30 = 8.4)
    clip_s: float = 4.0,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, OUParams]:
    """Generate unnormalised OU portfolio signals from cumulative residual paths.

    Modes:
        - 'linear': smooth mean-reversion signal -clip(s_score, -clip_s, clip_s) when kappa >= min_kappa_annual.
        - 'threshold': stateless -sign(s_score) * 1.0 when |s_score| >= enter_threshold.
        - 'stateful_threshold': Avellaneda-Lee entry/exit hysteresis across time per stock.
    """
    ou = fit_ou_ar1(cum_paths, path_valid, device=device)
    T, N = ou.s_score.shape
    raw_sig = np.zeros((T, N), dtype=np.float32)

    valid_mr = (
        path_valid
        & np.isfinite(ou.s_score)
        & np.isfinite(ou.kappa_annual)
        & (ou.kappa_annual >= min_kappa_annual)
    )

    if mode == "linear":
        s_clip = np.clip(np.where(valid_mr, ou.s_score, 0.0), -clip_s, clip_s)
        raw_sig = np.where(valid_mr, -s_clip, 0.0).astype(np.float32)
    elif mode == "threshold":
        long_entry = valid_mr & (ou.s_score <= -enter_threshold)
        short_entry = valid_mr & (ou.s_score >= enter_threshold)
        raw_sig[long_entry] = 1.0
        raw_sig[short_entry] = -1.0
    elif mode == "stateful_threshold":
        pos = np.zeros(N, dtype=np.float32)
        for t in range(T):
            v = path_valid[t]
            mr = valid_mr[t]
            s = ou.s_score[t]

            # Exit invalid paths immediately
            pos[~v] = 0.0
            # Exit existing positions upon reversion (or if mean-reversion breaks)
            exit_long = (pos > 0) & ((~mr) | (s >= -exit_threshold))
            exit_short = (pos < 0) & ((~mr) | (s <= exit_threshold))
            pos[exit_long | exit_short] = 0.0

            # Enter new positions
            enter_long = (pos == 0) & mr & (s <= -enter_threshold)
            enter_short = (pos == 0) & mr & (s >= enter_threshold)
            pos[enter_long] = 1.0
            pos[enter_short] = -1.0

            raw_sig[t] = pos
    else:
        raise ValueError(f"Unknown OU signal mode: {mode}")

    return raw_sig, ou
