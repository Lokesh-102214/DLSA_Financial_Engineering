"""Unit tests for Phase 3: portfolio loss, drifted turnover across batches, FFN, CNN, and rolling trainer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from portfolio.core import (
    compute_portfolio_loss,
    compute_portfolio_returns_torch,
    normalise_weights,
)
from residuals.factor_residuals import compute_rolling_ols_residuals
from signals.cnn import CNNSignalModel
from signals.ffn import FFNSignalModel
from tests.toy_data import generate_toy_mean_reverting_market
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment


def test_drifted_turnover_exact_across_batch_split() -> None:
    torch.manual_seed(0)
    B, N = 10, 6
    raw = torch.randn(B, N)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[3, 2] = False
    w = normalise_weights(raw, mask)
    r = torch.randn(B, N) * 0.02

    g_full, n_full, t_full = compute_portfolio_returns_torch(w, r, cost_bps=10.0)

    # Split at day 5 and pass prev_weights + prev_returns across the batch boundary
    g1, n1, t1 = compute_portfolio_returns_torch(w[:5], r[:5], cost_bps=10.0)
    g2, n2, t2 = compute_portfolio_returns_torch(
        w[5:], r[5:], cost_bps=10.0, prev_weights=w[4], prev_returns=r[4]
    )

    torch.testing.assert_close(g_full, torch.cat([g1, g2], dim=0))
    torch.testing.assert_close(n_full, torch.cat([n1, n2], dim=0))
    torch.testing.assert_close(t_full, torch.cat([t1, t2], dim=0))


def test_ffn_and_cnn_masking_and_gradients() -> None:
    B, N, L = 8, 12, 30
    paths = torch.randn(B, N, L)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, 0] = False
    mask[2, 5] = False
    fwd_ret = torch.randn(B, N) * 0.01

    for model in (FFNSignalModel(lookback=L), CNNSignalModel(lookback=L)):
        sig = model(paths, mask)
        assert sig.shape == (B, N)
        assert torch.all(sig[:, 0] == 0.0)
        assert float(sig[2, 5].item()) == 0.0

        w = normalise_weights(sig, mask, dollar_neutral=True)
        assert torch.all(w[:, 0] == 0.0)
        # Active rows should sum to ~0 net (dollar neutral) and ~1 L1 gross
        torch.testing.assert_close(w.sum(dim=-1), torch.zeros(B), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w.abs().sum(dim=-1), torch.ones(B), atol=1e-5, rtol=1e-5)

        _, net_r, turn = compute_portfolio_returns_torch(w, fwd_ret, cost_bps=5.0)
        loss = compute_portfolio_loss(net_r, turn, loss_type="sharpe", turnover_lambda=0.05)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_phase3_rolling_trainer_ffn_and_cnn_on_planted_toy_market() -> None:
    # Two-year synthetic dataset: 2020-2021 (~500 trading days), first OOS year 2021
    toy = generate_toy_mean_reverting_market(n_days=520, n_stocks=40, n_factors=3, theta_ou=0.30, seed=77)
    dates = np.concatenate([
        np.arange("2020-01-01", "2020-12-31", dtype="datetime64[D]")[:260],
        np.arange("2021-01-01", "2021-12-31", dtype="datetime64[D]")[:260],
    ]).astype("datetime64[ns]")

    ols = compute_rolling_ols_residuals(toy.ret_excess, toy.valid_mask, toy.factors, window=60, min_obs=45, device="cpu")
    cfg = FoldTrainConfig(
        lookback=30,
        train_years=1,
        val_fraction=0.25,
        first_oos_year=2021,
        epochs=25,
        patience=6,
        batch_days=64,
        lr=3e-3,
        cost_bps=0.0,
        use_amp=False,
        seeds=(42, 43),
    )

    res_ffn = run_rolling_oos_experiment(
        lambda: FFNSignalModel(lookback=30, hidden_dims=(32, 16), dropout=0.1),
        dates=dates,
        residuals=ols.residuals,
        res_valid=ols.valid_mask,
        universe_mask=toy.valid_mask,
        cfg=cfg,
        device="cpu",
    )
    assert res_ffn["reports_by_cost"]["0bps"].sharpe > 1.0

    res_cnn = run_rolling_oos_experiment(
        lambda: CNNSignalModel(lookback=30, conv_channels=(16, 16), hidden_dim=16, dropout=0.1),
        dates=dates,
        residuals=ols.residuals,
        res_valid=ols.valid_mask,
        universe_mask=toy.valid_mask,
        cfg=cfg,
        device="cpu",
    )
    assert res_cnn["reports_by_cost"]["0bps"].sharpe > 1.0
