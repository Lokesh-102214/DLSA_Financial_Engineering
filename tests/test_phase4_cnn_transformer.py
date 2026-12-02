"""Unit tests for Phase 4: CNN+Transformer architecture, masking, invariance, and leakage checks."""

from __future__ import annotations

import numpy as np
import torch

from portfolio.core import (
    compute_portfolio_loss,
    compute_portfolio_returns_torch,
    normalise_weights,
)
from residuals.factor_residuals import compute_rolling_ols_residuals
from signals.cnn_transformer import CNNTransformerSignalModel
from tests.toy_data import generate_toy_mean_reverting_market
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment


def test_cnn_transformer_masking_and_cross_stock_isolation() -> None:
    torch.manual_seed(0)
    B, N, L = 6, 10, 30
    paths = torch.randn(B, N, L)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, 0] = False
    mask[3, 4] = False

    model = CNNTransformerSignalModel(lookback=L, d_model=16, kernel_size=3, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.0)
    model.eval()
    sig1 = model(paths, mask)
    assert sig1.shape == (B, N)
    assert torch.all(sig1[:, 0] == 0.0)
    assert float(sig1[3, 4].item()) == 0.0

    # Perturbing invalid entries AND perturbing another valid stock j != 1 must not alter stock 1's signal
    paths_pert = paths.clone()
    paths_pert[:, 0, :] += 100.0
    paths_pert[3, 4, :] -= 50.0
    paths_pert[:, 2, :] += 25.0
    sig2 = model(paths_pert, mask)
    torch.testing.assert_close(sig1[:, 1], sig2[:, 1], atol=1e-6, rtol=1e-6)


def test_cnn_transformer_gradients_and_multichannel_input() -> None:
    torch.manual_seed(1)
    B, N, C, L = 4, 8, 2, 30
    paths = torch.randn(B, N, C, L)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, -1] = False
    fwd_ret = torch.randn(B, N) * 0.01

    model = CNNTransformerSignalModel(lookback=L, in_channels=C, d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.1)
    sig = model(paths, mask)
    w = normalise_weights(sig, mask)
    assert torch.all(w[:, -1] == 0.0)
    _, net_r, turn = compute_portfolio_returns_torch(w, fwd_ret, cost_bps=5.0)
    loss = compute_portfolio_loss(net_r, turn, loss_type="sharpe")
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"


def test_cnn_transformer_planted_toy_market_and_pure_noise_sanity() -> None:
    toy = generate_toy_mean_reverting_market(n_days=520, n_stocks=40, n_factors=3, theta_ou=0.30, seed=99)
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

    out_toy = run_rolling_oos_experiment(
        lambda: CNNTransformerSignalModel(lookback=30, d_model=16, kernel_size=3, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.1),
        dates=dates,
        residuals=ols.residuals,
        res_valid=ols.valid_mask,
        universe_mask=toy.valid_mask,
        cfg=cfg,
        device="cpu",
    )
    assert out_toy["reports_by_cost"]["0bps"].sharpe > 1.0

    # Pure i.i.d. Gaussian noise residuals should NOT produce spurious high OOS Sharpe
    rng = np.random.default_rng(123)
    noise_res = np.where(ols.valid_mask, rng.normal(0.0, 0.015, size=ols.residuals.shape), np.nan).astype(np.float32)
    out_noise = run_rolling_oos_experiment(
        lambda: CNNTransformerSignalModel(lookback=30, d_model=16, kernel_size=3, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.1),
        dates=dates,
        residuals=noise_res,
        res_valid=ols.valid_mask,
        universe_mask=toy.valid_mask,
        cfg=FoldTrainConfig(
            lookback=30, train_years=1, val_fraction=0.25, first_oos_year=2021,
            epochs=10, patience=4, batch_days=64, lr=3e-3, cost_bps=0.0, use_amp=False, seeds=(42,),
        ),
        device="cpu",
    )
    assert abs(out_noise["reports_by_cost"]["0bps"].sharpe) < 1.5
