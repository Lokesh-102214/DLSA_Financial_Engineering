"""Unit tests for strict zero-look-ahead universe filtering, circuit masking, and calendar gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.panel_builder import build_equity_panel


def _make_synthetic_inputs(n_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    for stock_idx, (isin, sym, base_val) in enumerate(
        [
            ("INE000000001", "ALPHA", 5e7),
            ("INE000000002", "BETA", 2e7),
            ("INE000000003", "GAMMA", 5e6),
        ]
    ):
        for d_idx, d in enumerate(dates):
            px = 100.0 + d_idx * (0.5 + 0.2 * stock_idx)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "series": "EQ",
                    "isin": isin,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "last": px,
                    "prev_close": px,
                    "volume": 10000,
                    "traded_val": base_val + d_idx * 1000.0,
                    "total_trades": 500,
                }
            )
    cm_df = pd.DataFrame(rows)
    factors_df = pd.DataFrame(
        {
            "date": dates,
            "rm_rf": np.zeros(n_days),
            "smb": np.zeros(n_days),
            "hml": np.zeros(n_days),
            "wml": np.zeros(n_days),
            "rf": np.full(n_days, 0.0002),
        }
    )
    cfg = {
        "paths": {"logs_dir": "dataset/logs_test"},
        "universe_filters": {
            "min_listing_days": 10,
            "min_price_inr": 10.0,
            "liquidity_window_days": 5,
            "min_median_traded_val_inr": 1_000_000.0,
            "top_k_cuts": [2],
            "circuit_band_pct_tol": 0.002,
            "outlier_return_threshold": 0.25,
            "winsor_limits": [-0.25, 0.25],
        },
    }
    return cm_df, factors_df, cfg


def test_zero_lookahead_future_perturbation(tmp_path) -> None:
    cm_base, factors_df, cfg = _make_synthetic_inputs(n_days=25)
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")

    panel_base, _, _ = build_equity_panel(cm_base, factors_df, cfg)

    # Perturb ALL observations strictly after cutoff_date (including prices, volumes, traded_val)
    cutoff = pd.Timestamp("2024-01-22")
    cm_pert = cm_base.copy()
    future_mask = cm_pert["date"] > cutoff
    cm_pert.loc[future_mask, "close"] *= 5.0
    cm_pert.loc[future_mask, "traded_val"] *= 100.0
    cm_pert.loc[future_mask, "volume"] = 0

    panel_pert, _, _ = build_equity_panel(cm_pert, factors_df, cfg)

    cols_to_check = [
        "ret_price",
        "ret_total",
        "ret_excess",
        "listing_age_days",
        "raw_close_lag1",
        "med_traded_val_lag1",
        "tradable_lag1",
        "eligible_base_lag1",
        "liq_rank_lag1",
        "in_top_2",
        "is_circuit_or_suspended",
        "is_valid_t",
    ]
    sub_base = panel_base[panel_base["date"] <= cutoff].reset_index(drop=True)[cols_to_check]
    sub_pert = panel_pert[panel_pert["date"] <= cutoff].reset_index(drop=True)[cols_to_check]
    pd.testing.assert_frame_equal(sub_base, sub_pert)


def test_circuit_limit_and_calendar_gap_masking(tmp_path) -> None:
    cm_df, factors_df, cfg = _make_synthetic_inputs(n_days=20)
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")

    target_date = pd.Timestamp("2024-01-19")
    # Force BETA onto a +5% upper circuit lock (High == Low == Close)
    mask_beta = (cm_df["symbol"] == "BETA") & (cm_df["date"] == target_date)
    prev_px = float(cm_df.loc[(cm_df["symbol"] == "BETA") & (cm_df["date"] == pd.Timestamp("2024-01-18")), "close"].iloc[0])
    locked_px = prev_px * 1.05
    cm_df.loc[mask_beta, ["open", "high", "low", "close"]] = locked_px

    # Drop GAMMA entirely on 2024-01-18 to simulate a 1-day suspension / missing bar
    cm_df = cm_df[~((cm_df["symbol"] == "GAMMA") & (cm_df["date"] == pd.Timestamp("2024-01-18")))].copy()

    panel, _, _ = build_equity_panel(cm_df, factors_df, cfg)

    beta_row = panel[(panel["symbol"] == "BETA") & (panel["date"] == target_date)].iloc[0]
    assert bool(beta_row["is_circuit_or_suspended"]) is True
    assert bool(beta_row["is_valid_t"]) is False

    # GAMMA on 2024-01-19 must have NaN 1-day return (not a 2-day bridged return)
    gamma_row = panel[(panel["symbol"] == "GAMMA") & (panel["date"] == target_date)].iloc[0]
    assert bool(gamma_row["has_prev_trading_day"]) is False
    assert pd.isna(gamma_row["ret_total"])
    assert bool(gamma_row["is_valid_t"]) is False


def test_bucketed_disk_panel_matches_in_memory(tmp_path) -> None:
    from data.panel_builder import run_panel_build_from_disk

    # Cross-year synthetic panel where Year 1 has NaN total_trades and Year 2 has int total_trades
    dates = pd.bdate_range("2023-12-20", "2024-01-18")
    rows = []
    for sym, isin, val in [("AAA", "INE000000010", 5e7), ("BBB", "INE000000020", 2e7)]:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "series": "EQ",
                    "isin": isin if d.year == 2024 else pd.NA,
                    "open": 100.0 + i,
                    "high": 101.0 + i,
                    "low": 99.0 + i,
                    "close": 100.5 + i,
                    "last": 100.5 + i,
                    "prev_close": 100.0 + i,
                    "volume": 10000,
                    "traded_val": val + i * 1000.0,
                    "total_trades": np.nan if d.year == 2023 else 500,
                }
            )
    cm_df = pd.DataFrame(rows)
    factors_df = pd.DataFrame(
        {
            "date": dates,
            "rm_rf": np.zeros(len(dates)),
            "smb": np.zeros(len(dates)),
            "hml": np.zeros(len(dates)),
            "wml": np.zeros(len(dates)),
            "rf": np.full(len(dates), 0.0002),
        }
    )

    interim = tmp_path / "interim"
    proc = tmp_path / "processed"
    logs = tmp_path / "logs"
    interim.mkdir()
    proc.mkdir()
    logs.mkdir()

    cm_df[cm_df["date"].dt.year == 2023].to_parquet(interim / "cm_bhav_2023.parquet", index=False)
    cm_df[cm_df["date"].dt.year == 2024].to_parquet(interim / "cm_bhav_2024.parquet", index=False)
    factors_df.to_parquet(proc / "iima_factors.parquet", index=False)

    cfg = {
        "paths": {"interim_dir": str(interim), "processed_dir": str(proc), "logs_dir": str(logs)},
        "universe_filters": {
            "min_listing_days": 5,
            "min_price_inr": 10.0,
            "liquidity_window_days": 3,
            "min_median_traded_val_inr": 1_000_000.0,
            "top_k_cuts": [1, 2],
            "circuit_band_pct_tol": 0.002,
            "outlier_return_threshold": 0.25,
            "winsor_limits": [-0.25, 0.25],
        },
    }

    in_mem, _, mem_sum = build_equity_panel(cm_df, factors_df, cfg)
    _, _, disk_sum = run_panel_build_from_disk(cfg)
    disk_panel = pd.read_parquet(proc / "india_equity_panel.parquet")

    assert disk_sum["panel_rows"] == mem_sum["panel_rows"]
    assert disk_sum["valid_t_rows"] == mem_sum["valid_t_rows"]
    pd.testing.assert_frame_equal(
        in_mem[["date", "isin", "ret_total", "ret_excess", "liq_rank_lag1", "in_top_1", "is_valid_t"]],
        disk_panel[["date", "isin", "ret_total", "ret_excess", "liq_rank_lag1", "in_top_1", "is_valid_t"]],
    )
