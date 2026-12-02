"""Synthetic toy dataset generator with planted factor structure and OU mean-reversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ToyMarketData:
    dates: np.ndarray
    factors: np.ndarray        # (T, K)
    true_betas: np.ndarray     # (N, K)
    ret_excess: np.ndarray     # (T, N)
    true_eps: np.ndarray       # (T, N)
    valid_mask: np.ndarray     # (T, N)


def generate_toy_mean_reverting_market(
    n_days: int = 400,
    n_stocks: int = 60,
    n_factors: int = 3,
    theta_ou: float = 0.25,
    factor_vol: float = 0.012,
    eps_vol: float = 0.008,
    missing_prob: float = 0.0,
    seed: int = 123,
) -> ToyMarketData:
    """Generate (T x N) excess returns = beta_i^T F_t + eps_{t,i} with planted OU residuals.

    Cumulative residual level Z_{t,i} follows AR(1): Z_{t,i} = (1 - theta) Z_{t-1,i} + eps_vol * eta_{t,i},
    and daily residual return is eps_{t,i} = Z_{t,i} - Z_{t-1,i} (or pure white noise if theta_ou == 0).
    """
    rng = np.random.default_rng(seed)
    dates = np.arange("2020-01-01", n_days, dtype="datetime64[D]").astype("datetime64[ns]")
    factors = rng.normal(0.0, factor_vol, size=(n_days, n_factors)).astype(np.float32)
    true_betas = rng.uniform(0.4, 1.6, size=(n_stocks, n_factors)).astype(np.float32)

    eps = np.zeros((n_days, n_stocks), dtype=np.float32)
    if theta_ou > 0.0:
        z = np.zeros((n_days, n_stocks), dtype=np.float32)
        for t in range(1, n_days):
            shock = rng.normal(0.0, eps_vol, size=n_stocks).astype(np.float32)
            z[t] = (1.0 - theta_ou) * z[t - 1] + shock
            eps[t] = z[t] - z[t - 1]
    else:
        eps = rng.normal(0.0, eps_vol, size=(n_days, n_stocks)).astype(np.float32)

    ret_excess = factors @ true_betas.T + eps
    valid_mask = np.ones((n_days, n_stocks), dtype=bool)
    if missing_prob > 0.0:
        valid_mask = rng.random((n_days, n_stocks)) >= missing_prob
        ret_excess = np.where(valid_mask, ret_excess, np.nan)

    return ToyMarketData(
        dates=dates,
        factors=factors,
        true_betas=true_betas,
        ret_excess=ret_excess.astype(np.float32),
        true_eps=eps.astype(np.float32),
        valid_mask=valid_mask,
    )
