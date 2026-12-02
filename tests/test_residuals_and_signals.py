"""Unit tests for Phase 2: residuals (OLS + PCA), OU/Fourier signals, leakage & sanity checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from portfolio.core import backtest_signals, normalise_weights
from residuals.factor_residuals import (
    build_cumulative_paths,
    compute_residual_diagnostics,
    compute_rolling_ols_residuals,
    compute_rolling_pca_residuals,
)
from signals.fourier import FourierSignalModel, train_fourier_window
from signals.ou import compute_ou_signals
from tests.toy_data import generate_toy_mean_reverting_market


def test_rolling_ols_and_pca_shrink_correlation() -> None:
    toy = generate_toy_mean_reverting_market(n_days=220, n_stocks=50, n_factors=3, theta_ou=0.25, seed=7)
    ols_res = compute_rolling_ols_residuals(
        toy.ret_excess, toy.valid_mask, toy.factors, window=60, min_obs=45, device="cpu"
    )
    diag_ols = compute_residual_diagnostics(toy.dates, toy.ret_excess, ols_res, toy.valid_mask)
    assert diag_ols["mean_r2"] > 0.45
    assert diag_ols["mean_abs_corr_residual"] < diag_ols["mean_abs_corr_raw_excess"] * 0.4

    pca_res = compute_rolling_pca_residuals(
        toy.ret_excess, toy.valid_mask, n_components=3, window=60, min_obs=45, device="cpu"
    )
    diag_pca = compute_residual_diagnostics(toy.dates, toy.ret_excess, pca_res, toy.valid_mask)
    assert diag_pca["mean_abs_corr_residual"] < diag_pca["mean_abs_corr_raw_excess"] * 0.5


def test_zero_lookahead_residuals_paths_and_signals() -> None:
    toy = generate_toy_mean_reverting_market(n_days=160, n_stocks=30, n_factors=3, theta_ou=0.25, seed=11)
    cutoff = 110

    ret_pert = toy.ret_excess.copy()
    fac_pert = toy.factors.copy()
    ret_pert[cutoff + 1 :] += 0.25
    fac_pert[cutoff + 1 :] -= 0.15

    ols_a = compute_rolling_ols_residuals(toy.ret_excess, toy.valid_mask, toy.factors, window=60, min_obs=45, device="cpu")
    ols_b = compute_rolling_ols_residuals(ret_pert, toy.valid_mask, fac_pert, window=60, min_obs=45, device="cpu")
    np.testing.assert_array_equal(ols_a.residuals[: cutoff + 1], ols_b.residuals[: cutoff + 1])
    np.testing.assert_array_equal(ols_a.betas[: cutoff + 1], ols_b.betas[: cutoff + 1])

    pca_a = compute_rolling_pca_residuals(toy.ret_excess, toy.valid_mask, n_components=3, window=60, min_obs=45, device="cpu")
    pca_b = compute_rolling_pca_residuals(ret_pert, toy.valid_mask, n_components=3, window=60, min_obs=45, device="cpu")
    np.testing.assert_array_equal(pca_a.residuals[: cutoff + 1], pca_b.residuals[: cutoff + 1])

    paths_a, pval_a = build_cumulative_paths(ols_a.residuals, ols_a.valid_mask, lookback=30)
    paths_b, pval_b = build_cumulative_paths(ols_b.residuals, ols_b.valid_mask, lookback=30)
    np.testing.assert_array_equal(paths_a[: cutoff + 1], paths_b[: cutoff + 1])
    np.testing.assert_array_equal(pval_a[: cutoff + 1], pval_b[: cutoff + 1])

    ou_a, _ = compute_ou_signals(paths_a, pval_a, mode="stateful_threshold")
    ou_b, _ = compute_ou_signals(paths_b, pval_b, mode="stateful_threshold")
    np.testing.assert_array_equal(ou_a[: cutoff + 1], ou_b[: cutoff + 1])


def test_missing_day_in_lookback_gets_zero_weight() -> None:
    toy = generate_toy_mean_reverting_market(n_days=120, n_stocks=15, n_factors=2, theta_ou=0.25, seed=3)
    valid = toy.valid_mask.copy()
    # Knock out stock 4 on day 95 -> lookback [71..100] contains a gap at day 100
    valid[95, 4] = False

    ols = compute_rolling_ols_residuals(toy.ret_excess, valid, toy.factors, window=60, min_obs=45, device="cpu")
    paths, pval = build_cumulative_paths(ols.residuals, ols.valid_mask, lookback=30)

    assert bool(pval[100, 4]) is False
    assert np.all(paths[100, 4] == 0.0)

    sig, _ = compute_ou_signals(paths, pval, mode="linear")
    w = normalise_weights(torch.from_numpy(sig), torch.from_numpy(pval)).numpy()
    assert w[100, 4] == 0.0
    assert np.isclose(np.abs(w[100]).sum(), 1.0) or np.abs(w[100]).sum() == 0.0


def test_ou_and_fourier_succeed_on_planted_mean_reversion_and_zero_on_noise() -> None:
    # 1. Planted mean-reverting residuals -> OU and OOS Fourier should earn strong positive Sharpe
    toy = generate_toy_mean_reverting_market(n_days=450, n_stocks=60, n_factors=3, theta_ou=0.30, seed=99)
    ols = compute_rolling_ols_residuals(toy.ret_excess, toy.valid_mask, toy.factors, window=60, min_obs=45, device="cpu")
    paths, pval = build_cumulative_paths(ols.residuals, ols.valid_mask, lookback=30)

    ou_sig, _ = compute_ou_signals(paths, pval, mode="stateful_threshold", enter_threshold=1.0, exit_threshold=0.25)
    rep_ou = backtest_signals(ou_sig[90:-1], pval[90:-1], ols.residuals[91:], cost_bps=0.0)
    assert rep_ou.sharpe > 1.5

    # Train Fourier on days 90..269, evaluate OOS on 270..448
    model = train_fourier_window(
        paths[90:270],
        pval[90:270],
        ols.residuals[91:271],
        n_freqs=8,
        epochs=100,
        lr=1e-2,
        seed=42,
    )
    with torch.no_grad():
        f_sig = model(torch.from_numpy(paths[270:-1]), torch.from_numpy(pval[270:-1])).numpy()
    rep_f = backtest_signals(f_sig, pval[270:-1], ols.residuals[271:], cost_bps=0.0)
    assert rep_f.sharpe > 1.0

    # 2. Pure noise (theta_ou == 0) + shuffled-label check -> Sharpe near 0
    noise = generate_toy_mean_reverting_market(n_days=450, n_stocks=60, n_factors=3, theta_ou=0.0, seed=101)
    ols_n = compute_rolling_ols_residuals(noise.ret_excess, noise.valid_mask, noise.factors, window=60, min_obs=45, device="cpu")
    paths_n, pval_n = build_cumulative_paths(ols_n.residuals, ols_n.valid_mask, lookback=30)
    ou_noise, _ = compute_ou_signals(paths_n, pval_n, mode="stateful_threshold", enter_threshold=1.0, exit_threshold=0.25)
    rep_noise = backtest_signals(ou_noise[90:-1], pval_n[90:-1], ols_n.residuals[91:], cost_bps=0.0)
    assert abs(rep_noise.sharpe) < 1.0

    # Shuffled next-day returns on the planted mean-reverting dataset -> mean Sharpe across permutations ~ 0
    rng = np.random.default_rng(55)
    shuffled_fwd = ols.residuals[91:].copy()
    shuf_sharpes = []
    for _ in range(10):
        perm = rng.permutation(len(shuffled_fwd))
        rep_shuf = backtest_signals(ou_sig[90:-1], pval[90:-1], shuffled_fwd[perm], cost_bps=0.0)
        shuf_sharpes.append(rep_shuf.sharpe)
    assert abs(float(np.mean(shuf_sharpes))) < 0.6
