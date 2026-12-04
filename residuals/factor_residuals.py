"""GPU-batched rolling OLS factor residuals, rolling OOS PCA residuals, and cumulative paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class ResidualResult:
    """Output of rolling factor/PCA residual extraction."""

    residuals: np.ndarray      # (T, N) float32, NaN where invalid
    betas: np.ndarray | None   # (T, N, K) float32 or None
    r2: np.ndarray | None      # (T, N) float32 or None
    valid_mask: np.ndarray     # (T, N) bool


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def compute_rolling_ols_residuals(
    ret_excess: np.ndarray,
    valid_mask: np.ndarray,
    factors: np.ndarray,
    window: int = 60,
    min_obs: int = 45,
    ridge_reg: float = 1e-6,
    subtract_alpha: bool = False,
    batch_days: int = 32,
    device: str | torch.device = "auto",
) -> ResidualResult:
    """Estimate rolling factor betas over [t-window, t-1] and compute day-t residuals.

    Regresses R_{i,s} - r_{f,s} = alpha_i + beta_i^T F_s + eps_{i,s} over valid observations
    in [t-window, t-1] using batched masked normal equations in PyTorch, then evaluates:
        eps_{i,t} = R_{i,t} - r_{f,t} - beta_hat_i^T F_t   (or also - alpha_hat_i if subtract_alpha)
    Strictly zero look-ahead: day t uses only parameters estimated from [t-window, t-1].
    """
    dev = _resolve_device(device)
    T, N = ret_excess.shape
    K = factors.shape[1]

    y_clean = np.where(valid_mask & np.isfinite(ret_excess), ret_excess, 0.0).astype(np.float32)
    m_np = (valid_mask & np.isfinite(ret_excess)).astype(np.float32)

    y_t = torch.from_numpy(y_clean).to(dev)
    m_t = torch.from_numpy(m_np).to(dev)
    f_t = torch.from_numpy(factors.astype(np.float32)).to(dev)

    # Design matrix with intercept: X = [1, F] of shape (T, K+1)
    ones = torch.ones((T, 1), dtype=torch.float32, device=dev)
    X_full = torch.cat([ones, f_t], dim=1)  # (T, P)
    P = K + 1
    reg_eye = ridge_reg * torch.eye(P, dtype=torch.float32, device=dev)

    eps_out = np.full((T, N), np.nan, dtype=np.float32)
    betas_out = np.full((T, N, K), np.nan, dtype=np.float32)
    r2_out = np.full((T, N), np.nan, dtype=np.float32)
    out_valid = np.zeros((T, N), dtype=bool)

    if T <= window:
        return ResidualResult(eps_out, betas_out, r2_out, out_valid)

    m_f64 = m_t.double()
    y_f64 = y_t.double()
    ym_f64 = y_f64 * m_f64
    X_f64 = X_full.double()
    XX_flat = (X_f64.unsqueeze(2) * X_f64.unsqueeze(1)).reshape(T, P * P)

    t_indices = torch.arange(window, T, device=dev)
    for start in range(0, len(t_indices), batch_days):
        batch_t = t_indices[start : start + batch_days]
        B = len(batch_t)

        # Unfold windows [t-window, t-1] for batch_t: indices (B, W)
        offsets = torch.arange(-window, 0, device=dev).unsqueeze(0)
        win_idx = batch_t.unsqueeze(1) + offsets  # (B, W)

        m_win = m_f64[win_idx]          # (B, W, N)
        y_win = ym_f64[win_idx]         # (B, W, N)
        X_win = X_f64[win_idx]          # (B, W, P)
        XX_win = XX_flat[win_idx]       # (B, W, P*P)

        # Fast batched normal equations via bmm: (B, N, W) @ (B, W, P*P)
        A = torch.bmm(m_win.transpose(1, 2), XX_win).reshape(B, N, P, P) + reg_eye.double()
        rhs = torch.bmm(y_win.transpose(1, 2), X_win)  # (B, N, P)

        theta = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)  # (B, N, P)
        alpha_hat = theta[:, :, 0]                                    # (B, N)
        beta_hat = theta[:, :, 1:]                                    # (B, N, K)

        obs_cnt = m_win.sum(dim=1)                                    # (B, N)
        enough_obs = obs_cnt >= float(min_obs)

        # Window R^2 = 1 - SSE / SST
        y_hat_win = torch.bmm(X_win, theta.transpose(1, 2))           # (B, W, N)
        sse = (((y_win - y_hat_win) * m_win) ** 2).sum(dim=1)
        y_mean = y_win.sum(dim=1) / obs_cnt.clamp(min=1.0)
        sst = (((y_win - y_mean.unsqueeze(1)) * m_win) ** 2).sum(dim=1)
        r2_batch = torch.where(sst > 1e-12, 1.0 - (sse / sst), torch.zeros_like(sst))

        # Day-t residual
        F_cur = f_t[batch_t].double()                                 # (B, K)
        pred_cur = torch.einsum("bnk,bk->bn", beta_hat, F_cur)
        if subtract_alpha:
            pred_cur = pred_cur + alpha_hat

        y_cur = y_f64[batch_t]
        m_cur = m_t[batch_t] > 0.5
        ok = enough_obs & m_cur

        eps_batch = torch.where(ok, y_cur - pred_cur, torch.full_like(y_cur, float("nan")))
        beta_masked = torch.where(enough_obs.unsqueeze(-1), beta_hat, torch.full_like(beta_hat, float("nan")))
        r2_masked = torch.where(enough_obs, r2_batch, torch.full_like(r2_batch, float("nan")))

        b_np = batch_t.cpu().numpy()
        eps_out[b_np] = eps_batch.float().cpu().numpy()
        betas_out[b_np] = beta_masked.float().cpu().numpy()
        r2_out[b_np] = r2_masked.float().cpu().numpy()
        out_valid[b_np] = ok.cpu().numpy()

    return ResidualResult(eps_out, betas_out, r2_out, out_valid)


@torch.no_grad()
def compute_rolling_pca_residuals(
    ret_excess: np.ndarray,
    valid_mask: np.ndarray,
    n_components: int = 5,
    window: int = 60,
    min_obs: int = 45,
    standardize: bool = True,
    device: str | torch.device = "auto",
) -> ResidualResult:
    """Extract strictly out-of-sample rolling PCA factor residuals over [t-window, t-1].

    At each day t >= window:
    1. Identify stocks with >= min_obs valid days in [t-window, t-1] and valid on day t.
    2. Demean (and optionally standardize) trailing returns on [t-window, t-1].
    3. Compute top-k right singular vectors V_k of the trailing panel via dual (W x W) SVD.
    4. Project day-t returns onto the trailing eigenportfolios V_k: eps_t = r_t - V_k (V_k^T r_t).
    """
    dev = _resolve_device(device)
    T, N = ret_excess.shape

    y_np = np.where(valid_mask & np.isfinite(ret_excess), ret_excess, 0.0).astype(np.float32)
    m_np = (valid_mask & np.isfinite(ret_excess)).astype(np.float32)

    y_t = torch.from_numpy(y_np).to(dev)
    m_t = torch.from_numpy(m_np).to(dev)

    eps_out = np.full((T, N), np.nan, dtype=np.float32)
    r2_out = np.full((T, N), np.nan, dtype=np.float32)
    out_valid = np.zeros((T, N), dtype=bool)

    for t in range(window, T):
        m_win = m_t[t - window : t]                      # (W, N)
        obs_cnt = m_win.sum(dim=0)                       # (N,)
        eligible = (obs_cnt >= float(min_obs)) & (m_t[t] > 0.5)
        n_elig = int(eligible.sum().item())
        if n_elig <= n_components:
            continue

        y_win = y_t[t - window : t, eligible]            # (W, M)
        m_sub = m_win[:, eligible]                       # (W, M)
        cnt_sub = obs_cnt[eligible].clamp(min=1.0)       # (M,)

        mean = (y_win * m_sub).sum(dim=0) / cnt_sub
        centered = (y_win - mean.unsqueeze(0)) * m_sub

        if standardize:
            var = (centered ** 2).sum(dim=0) / (cnt_sub - 1.0).clamp(min=1.0)
            std = torch.sqrt(var).clamp(min=1e-6)
            Z_win = centered / std.unsqueeze(0)
            # Do NOT subtract trailing mean from day-t return (matches OLS subtract_alpha=False)
            r_cur = y_t[t, eligible] / std
        else:
            std = torch.ones_like(mean)
            Z_win = centered
            r_cur = y_t[t, eligible]

        # Dual SVD on (W x W) Gram matrix: Z_win @ Z_win^T
        gram = Z_win @ Z_win.T                           # (W, W)
        eigvals, eigvecs_u = torch.linalg.eigh(gram)
        top_idx = torch.argsort(eigvals, descending=True)[:n_components]
        lam = eigvals[top_idx].clamp(min=1e-12)
        U_k = eigvecs_u[:, top_idx]                      # (W, k)
        # V_k = Z_win^T U_k / sqrt(lam) -> shape (M, k) with orthonormal columns
        V_k = (Z_win.T @ U_k) / torch.sqrt(lam).unsqueeze(0)

        # Project day-t returns onto top-k trailing eigenportfolios
        proj = V_k @ (V_k.T @ r_cur)
        eps_sub = (r_cur - proj) * std

        # Trailing window R^2 per stock
        Z_hat = (Z_win @ V_k) @ V_k.T
        sse = (((Z_win - Z_hat) * m_sub) ** 2).sum(dim=0)
        sst = ((Z_win * m_sub) ** 2).sum(dim=0)
        r2_sub = torch.where(sst > 1e-12, 1.0 - (sse / sst), torch.zeros_like(sst))

        elig_np = eligible.cpu().numpy()
        eps_out[t, elig_np] = eps_sub.cpu().numpy()
        r2_out[t, elig_np] = r2_sub.cpu().numpy()
        out_valid[t, elig_np] = True

    return ResidualResult(eps_out, None, r2_out, out_valid)


@torch.no_grad()
def extract_pca_factor_returns(
    ret_excess: np.ndarray,
    valid_mask: np.ndarray,
    n_components: int = 5,
    window: int = 60,
    min_obs: int = 45,
    min_stocks: int = 20,
    device: str | torch.device = "auto",
) -> np.ndarray:
    """Extract strictly OOS daily PCA eigenportfolio factor returns (T, n_components)."""
    dev = _resolve_device(device)
    T, N = ret_excess.shape
    f_out = np.full((T, n_components), np.nan, dtype=np.float32)
    if T <= window:
        return f_out

    m_np = (valid_mask & np.isfinite(ret_excess)).astype(np.float32)
    y_np = np.where(m_np > 0.5, ret_excess, 0.0).astype(np.float32)
    y_t = torch.from_numpy(y_np).to(dev)
    m_t = torch.from_numpy(m_np).to(dev)

    for t in range(window, T):
        m_win = m_t[t - window : t]
        y_win = y_t[t - window : t]
        cnt = m_win.sum(dim=0)
        eligible = (cnt >= min_obs) & (m_t[t] > 0.5)
        if int(eligible.sum().item()) < max(min_stocks, n_components + 2):
            continue

        m_sub = m_win[:, eligible]
        y_sub = y_win[:, eligible]
        cnt_sub = cnt[eligible]
        mean = (y_sub * m_sub).sum(dim=0) / cnt_sub
        centered = (y_sub - mean.unsqueeze(0)) * m_sub
        var = (centered ** 2).sum(dim=0) / (cnt_sub - 1.0).clamp(min=1.0)
        std = torch.sqrt(var).clamp(min=1e-6)
        Z_win = centered / std.unsqueeze(0)
        r_cur = y_t[t, eligible] / std

        gram = Z_win @ Z_win.T
        eigvals, eigvecs_u = torch.linalg.eigh(gram)
        top_idx = torch.argsort(eigvals, descending=True)[:n_components]
        lam = eigvals[top_idx].clamp(min=1e-12)
        U_k = eigvecs_u[:, top_idx]
        V_k = (Z_win.T @ U_k) / torch.sqrt(lam).unsqueeze(0)
        # Scale by 1 / sqrt(M) so eigenportfolio factor returns are O(daily return)
        f_t = (V_k.T @ r_cur) / np.sqrt(float(Z_win.shape[1]))
        f_out[t] = f_t.cpu().numpy()

    return f_out


def build_cumulative_paths_slice(
    residuals: np.ndarray,
    valid_mask: np.ndarray,
    t_start: int,
    t_end: int,
    lookback: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cumulative residual paths (B, N, L) strictly for days [t_start, t_end)."""
    B = max(0, t_end - t_start)
    N = residuals.shape[1]
    paths = np.zeros((B, N, lookback), dtype=np.float32)
    path_valid = np.zeros((B, N), dtype=bool)
    if B == 0:
        return paths, path_valid

    win_start = max(0, t_start - lookback + 1)
    res_sub = residuals[win_start:t_end]
    val_sub = valid_mask[win_start:t_end]
    ok_mat = val_sub & np.isfinite(res_sub)
    clean_eps = np.where(ok_mat, res_sub, 0.0).astype(np.float32)

    for idx, t in enumerate(range(t_start, t_end)):
        if t < lookback - 1:
            continue
        rel_end = t - win_start + 1
        rel_start = rel_end - lookback
        win_ok = ok_mat[rel_start:rel_end].all(axis=0)
        if not win_ok.any():
            continue
        win_eps = clean_eps[rel_start:rel_end, win_ok]
        paths[idx, win_ok, :] = np.cumsum(win_eps, axis=0).T
        path_valid[idx, win_ok] = True

    return paths, path_valid


def build_cumulative_paths(
    residuals: np.ndarray,
    valid_mask: np.ndarray,
    lookback: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct cumulative residual paths X_{t,i} of shape (T, N, L).

    At day t >= lookback - 1, X[t, i, l] = sum_{k=t-L+1}^{t-L+1+l} residuals[k, i].
    Strictly masked: if ANY day in [t-L+1, t] is invalid/NaN for stock i,
    path_valid[t, i] is False and X[t, i, :] is zeroed out.
    """
    return build_cumulative_paths_slice(residuals, valid_mask, 0, residuals.shape[0], lookback=lookback)


def compute_residual_diagnostics(
    dates: np.ndarray,
    raw_excess: np.ndarray,
    res_result: ResidualResult,
    universe_mask: np.ndarray,
    sample_days: int = 200,
) -> dict:
    """Compute cross-correlation shrinkage, yearly R^2, and beta stability diagnostics (Slide 9)."""
    T, N = raw_excess.shape
    mask = universe_mask & res_result.valid_mask & np.isfinite(res_result.residuals) & np.isfinite(raw_excess)

    # Sample evenly spaced dates with >= 50 valid stocks for pairwise correlation comparison
    eligible_t = np.where(mask.sum(axis=1) >= 50)[0]
    if len(eligible_t) > sample_days:
        step = max(1, len(eligible_t) // sample_days)
        eval_t = eligible_t[::step][:sample_days]
    else:
        eval_t = eligible_t

    def _mean_abs_offdiag_corr(mat: np.ndarray, m_sub: np.ndarray) -> float:
        # Restrict to stocks valid on >= 80% of sampled days
        keep = m_sub.mean(axis=0) >= 0.8
        if keep.sum() < 10:
            return float("nan")
        sub = mat[:, keep].copy()
        valid_sub = m_sub[:, keep]
        col_means = np.where(valid_sub.sum(axis=0) > 0, np.nansum(np.where(valid_sub, sub, 0.0), axis=0) / np.maximum(valid_sub.sum(axis=0), 1), 0.0)
        sub = np.where(valid_sub, sub - col_means[None, :], 0.0)
        corr = np.corrcoef(sub, rowvar=False)
        off = ~np.eye(corr.shape[0], dtype=bool)
        vals = np.abs(corr[off])
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if len(vals) else float("nan")

    if len(eval_t) >= 20:
        raw_corr = _mean_abs_offdiag_corr(raw_excess[eval_t], mask[eval_t])
        res_corr = _mean_abs_offdiag_corr(res_result.residuals[eval_t], mask[eval_t])
    else:
        raw_corr, res_corr = float("nan"), float("nan")

    # Average R^2 overall and by calendar year
    yearly_r2: dict[str, float] = {}
    if res_result.r2 is not None:
        r2_vals = np.where(mask, res_result.r2, np.nan)
        mean_r2 = float(np.nanmean(r2_vals)) if np.isfinite(r2_vals).any() else float("nan")
        years = pd.to_datetime(dates).year
        for yr in sorted(np.unique(years)):
            yr_slice = r2_vals[years == yr]
            if np.isfinite(yr_slice).any():
                yearly_r2[str(int(yr))] = float(np.nanmean(yr_slice))
    else:
        mean_r2 = float("nan")

    # Beta stability: median daily absolute change in market/first beta
    beta_daily_abs_change = float("nan")
    if res_result.betas is not None and T > 2:
        b0 = res_result.betas[:, :, 0]
        both_ok = mask[1:] & mask[:-1] & np.isfinite(b0[1:]) & np.isfinite(b0[:-1])
        if both_ok.any():
            diffs = np.abs(b0[1:][both_ok] - b0[:-1][both_ok])
            beta_daily_abs_change = float(np.median(diffs))

    return {
        "mean_abs_corr_raw_excess": raw_corr,
        "mean_abs_corr_residual": res_corr,
        "mean_r2": mean_r2,
        "yearly_r2": yearly_r2,
        "median_daily_abs_beta_change": beta_daily_abs_change,
        "valid_residual_obs": int(mask.sum()),
    }
