"""Unit tests for Phase 5 evaluation & India variants and Phase 6 ablation hooks."""

from __future__ import annotations

import numpy as np

from eval.phase5 import (
    apply_capacity_cap,
    apply_fno_short_restriction,
    block_bootstrap_sharpe_diff,
    compute_factor_alpha,
    compute_india_cost_bps,
    compute_subperiod_metrics,
    compute_vol_regime_metrics,
    evaluate_liquidity_buckets,
)
from residuals.factor_residuals import compute_rolling_ols_residuals
from signals.ffn import FFNSignalModel
from tests.toy_data import generate_toy_mean_reverting_market
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment


def test_newey_west_alpha_and_block_bootstrap() -> None:
    rng = np.random.default_rng(7)
    T = 1000
    F = rng.normal(0.0, 0.01, size=(T, 4))
    beta = np.array([0.5, -0.2, 0.3, 0.1])
    daily_alpha = 0.10 / 252.0
    eps = rng.normal(0.0, 0.002, size=T)
    y_a = daily_alpha + F @ beta + eps
    y_b = F @ beta + eps

    res = compute_factor_alpha(y_a, F, ["rm_rf", "smb", "hml", "wml"], nw_lags=5)
    assert abs(res.alpha_ann - 0.10) < 0.03
    assert res.t_stat_nw > 3.0
    assert res.r2 > 0.70

    boot = block_bootstrap_sharpe_diff(y_a, y_b, block_size=20, n_boot=400, seed=42)
    assert boot.sharpe_diff > 0.5
    assert boot.ci_low > 0.0
    assert boot.p_value < 0.05


def test_fno_restriction_capacity_cap_and_india_costs() -> None:
    raw_sig = np.array([[1.0, -2.0, -1.5, 0.5]], dtype=np.float32)
    valid = np.array([[True, True, True, True]])
    is_fno = np.array([[True, False, True, False]])

    restricted, eff_mask = apply_fno_short_restriction(raw_sig, valid, is_fno, dollar_neutral=True)
    # Stock 1 is negative and non-F&O -> must be zeroed out
    assert float(restricted[0, 1]) == 0.0
    assert float(restricted[0, 2]) < 0.0
    assert bool(eff_mask[0, 2]) is True
    assert abs(float(restricted.sum())) < 1e-6

    w = np.array([[0.50, -0.50]], dtype=np.float32)
    adv = np.array([[1e7, 1e9]], dtype=np.float32)  # Stock 0 has low ADV (1 Cr), Stock 1 high ADV (100 Cr)
    w_cap = apply_capacity_cap(w, adv, aum_inr=1e9, max_adv_frac=0.05)  # Stock 0 cap before norm = 0.0005
    assert abs(float(w_cap[0, 0])) < abs(float(w_cap[0, 1]))
    assert abs(float(np.abs(w_cap).sum()) - 1.0) < 1e-5

    cost = compute_india_cost_bps({
        "brokerage_bps": 1.0,
        "stt_delivery_bps": 10.0,
        "stt_futures_sell_bps": 2.0,
        "exchange_txn_bps": 0.32,
        "stamp_duty_buy_bps": 1.5,
        "sebi_turnover_bps": 0.01,
        "gst_rate_on_services": 0.18,
    })
    assert 11.5 < cost.delivery_one_way_bps < 13.0
    assert 2.0 < cost.futures_one_way_bps < 3.5
    assert cost.futures_one_way_bps < cost.blended_ls_one_way_bps < cost.delivery_one_way_bps


def test_subperiods_vol_regimes_and_liquidity_buckets() -> None:
    rng = np.random.default_rng(11)
    dates = np.arange("2005-01-01", "2025-12-31", dtype="datetime64[D]")[:1500]
    r = rng.normal(0.0005, 0.005, size=len(dates))
    mkt = rng.normal(0.0003, 0.012, size=len(dates))

    subs = compute_subperiod_metrics(dates, r)
    assert len(subs) >= 1
    regs = compute_vol_regime_metrics(r, mkt)
    assert len(regs) == 3

    T, N = 20, 600
    sig = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
    mask = np.ones((T, N), dtype=bool)
    fwd = rng.normal(0.0, 0.01, size=(T, N)).astype(np.float32)
    adv = np.broadcast_to(np.arange(1, N + 1, dtype=np.float32)[None, :] * 1e5, (T, N))
    buckets = evaluate_liquidity_buckets(sig, mask, fwd, adv, cost_bps=5.0)
    assert [b["bucket"] for b in buckets] == ["Top 1-300", "Rank 301-500", "Rank 501-1000"]
    assert abs(buckets[0]["avg_positions"] - 300.0) < 1.0
    assert abs(buckets[1]["avg_positions"] - 200.0) < 1.0
    assert abs(buckets[2]["avg_positions"] - 100.0) < 1.0


def test_phase6_multichannel_volume_and_custom_pnl_returns() -> None:
    toy = generate_toy_mean_reverting_market(n_days=520, n_stocks=25, n_factors=3, theta_ou=0.25, seed=55)
    dates = np.concatenate([
        np.arange("2020-01-01", "2020-12-31", dtype="datetime64[D]")[:260],
        np.arange("2021-01-01", "2021-12-31", dtype="datetime64[D]")[:260],
    ]).astype("datetime64[ns]")
    ols = compute_rolling_ols_residuals(toy.ret_excess, toy.valid_mask, toy.factors, window=60, min_obs=45, device="cpu")
    rng = np.random.default_rng(5)
    vol_ch = rng.normal(0.0, 1.0, size=ols.residuals.shape).astype(np.float32)
    custom_pnl = toy.ret_excess.astype(np.float32)

    out = run_rolling_oos_experiment(
        model_fn=lambda: FFNSignalModel(lookback=30, in_channels=2, hidden_dims=(16, 8), dropout=0.1),
        dates=dates,
        residuals=ols.residuals,
        res_valid=ols.valid_mask,
        universe_mask=toy.valid_mask,
        cfg=FoldTrainConfig(
            lookback=30, train_years=1, val_fraction=0.25, first_oos_year=2021,
            epochs=5, patience=3, batch_days=64, lr=1e-3, cost_bps=5.0,
            loss_type="mean_variance", turnover_lambda=0.05, use_amp=False, seeds=(42,),
        ),
        extra_channel=vol_ch,
        pnl_returns=custom_pnl,
        device="cpu",
    )
    assert np.isfinite(out["reports_by_cost"]["5bps"].sharpe)
