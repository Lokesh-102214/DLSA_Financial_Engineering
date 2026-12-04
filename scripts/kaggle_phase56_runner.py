"""Self-contained dual-GPU Kaggle runner for Phase 5 neural India variants and Phase 6 ablations."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval.phase5 import compute_india_cost_bps, evaluate_india_variants, evaluate_liquidity_buckets
from portfolio.core import backtest_signals
from residuals.factor_residuals import (
    build_cumulative_paths_slice,
    compute_rolling_ols_residuals,
    compute_rolling_pca_residuals,
)
from signals.cnn import CNNSignalModel
from signals.cnn_transformer import CNNTransformerSignalModel
from signals.ffn import FFNSignalModel
from signals.fourier import train_fourier_window
from signals.ou import compute_ou_signals
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("kaggle_p56")

DATA_URL = (
    "https://www.kaggleusercontent.com/kf/376659367/"
    "eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..AaBsL1igUi7XvAdTyqtRGw."
    "FVRAoXEs-ktetDzyWd3EjPYBA6XOPEhYkIlM682Myg7Kaj_3ZlWLpBMRlEdEtyTtHGSHzf68h9WNGDfvM4gkvwIBNP3uT-"
    "qP94g9LHO61o9SoWl-jFLjxPpxIl0_Z1GhjShioWS0NI7BXLW6x_kc0qnrN3kkav1YwlSQxEcOmhRN_pfqVz7ZF2QGs5M5kEjx4ONhk1LuwH9gH5M9au_gFYZC5XIEyJ6S42jROwtPHmQGTMZivvuCK1sdrQdOfo6rYgOxOoW6QZlmw1IHXpuAXgZ1Pe62Jkq6DqLrxKedhnod2lI2yMfPqSiGpNkSnxGn4DE34VcquppduvNgImz5zLBpB0fFZST-WqgI-akVcfh--6uUjZ5OLLX2UcRkoeKGW-8W-aXDavjLYPDT2IdXS0EVtriVCSgEPwBIRVgv_l0."
    "RVwFfa5IXUd8NaSz25xnnA/dlsa_india_in_top_1000_residuals.npz"
)


def _find_input_file(name: str) -> Path | None:
    for root in (Path("/kaggle/input"), Path("dataset/processed")):
        if root.exists():
            hits = list(root.rglob(name))
            if hits:
                return hits[0]
    return None


def _pack_reports(out_dict: dict) -> dict[str, dict[str, float]]:
    return {
        k: {
            "ann_mean": float(rep.ann_mean),
            "ann_vol": float(rep.ann_vol),
            "sharpe": float(rep.sharpe),
            "max_drawdown": float(rep.max_drawdown),
            "avg_turnover": float(rep.avg_daily_turnover),
            "avg_positions": float(rep.avg_active_positions),
        }
        for k, rep in out_dict["reports_by_cost"].items()
    }


def _eval_ou_fast(
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    dates: np.ndarray,
    lookback: int = 30,
    first_oos_year: int = 2005,
    pnl_returns: np.ndarray | None = None,
    device: torch.device | str = "cuda",
    label: str = "",
) -> dict[str, dict[str, float]]:
    t_s = time.perf_counter()
    T, N = residuals.shape
    years = pd.to_datetime(dates).year
    oos_idx = np.where(years >= first_oos_year)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])

    paths = np.zeros((T, N, lookback), dtype=np.float32)
    pvalid = np.zeros((T, N), dtype=bool)
    for s in range(0, T, 512):
        e = min(s + 512, T)
        p_c, pv_c = build_cumulative_paths_slice(residuals, res_valid, s, e, lookback=lookback)
        pv_c = pv_c & universe_mask[s:e]
        p_c[~pv_c] = 0.0
        paths[s:e] = p_c
        pvalid[s:e] = pv_c

    raw_sig, _ = compute_ou_signals(paths, pvalid, mode="stateful_threshold", device=device)
    fwd_src = residuals if pnl_returns is None else pnl_returns
    out: dict[str, dict[str, float]] = {}
    for bps in (0.0, 5.0, 10.0):
        rep = backtest_signals(
            raw_sig[oos_start:oos_end],
            pvalid[oos_start:oos_end],
            fwd_src[oos_start + 1 : oos_end + 1],
            cost_bps=bps,
        )
        out[f"{int(bps)}bps"] = {
            "ann_mean": float(rep.ann_mean),
            "ann_vol": float(rep.ann_vol),
            "sharpe": float(rep.sharpe),
            "max_drawdown": float(rep.max_drawdown),
            "avg_turnover": float(rep.avg_daily_turnover),
            "avg_positions": float(rep.avg_active_positions),
        }
    print(f"  [{label}] OU done in {time.perf_counter() - t_s:.1f}s | SR5={out['5bps']['sharpe']:.3f}", flush=True)
    return out


def _eval_fourier_fast(
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    dates: np.ndarray,
    lookback: int = 30,
    train_years: int = 4,
    cost_bps: float = 5.0,
    loss_type: str = "sharpe",
    turnover_lambda: float = 0.0,
    first_oos_year: int = 2005,
    pnl_returns: np.ndarray | None = None,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 30,
    device: torch.device | str = "cuda",
    label: str = "",
) -> dict[str, dict[str, float]]:
    t_s = time.perf_counter()
    T, N = residuals.shape
    years = pd.to_datetime(dates).year
    oos_years = sorted(int(y) for y in np.unique(years) if y >= first_oos_year)
    fwd_src = residuals if pnl_returns is None else pnl_returns
    oos_sig = np.zeros((T, N), dtype=np.float32)
    oos_mask = np.zeros((T, N), dtype=bool)
    n_freqs = min(8, (lookback // 2) + 1)

    for yr in oos_years:
        tr_idx = np.where((years >= yr - train_years) & (years < yr))[0]
        te_idx = np.where(years == yr)[0]
        if len(tr_idx) < 200 or len(te_idx) == 0:
            continue
        usable_tr = tr_idx[:-1]
        tr_s, tr_e = int(usable_tr[0]), int(usable_tr[-1]) + 1
        te_s, te_e = int(te_idx[0]), int(te_idx[-1]) + 1

        p_tr, pv_tr = build_cumulative_paths_slice(residuals, res_valid, tr_s, tr_e, lookback=lookback)
        v_tr = pv_tr & universe_mask[tr_s:tr_e]
        r_tr = fwd_src[tr_s + 1 : tr_e + 1]
        p_te, pv_te = build_cumulative_paths_slice(residuals, res_valid, te_s, te_e, lookback=lookback)
        v_te = pv_te & universe_mask[te_s:te_e]

        seed_preds = []
        for s in seeds:
            model = train_fourier_window(
                paths_train=p_tr,
                valid_train=v_tr,
                fwd_ret_train=r_tr,
                n_freqs=n_freqs,
                epochs=epochs,
                lr=1.2e-2,
                batch_days=512,
                cost_bps=cost_bps,
                loss_type=loss_type,
                turnover_lambda=turnover_lambda,
                seed=s,
                device=device,
            )
            with torch.no_grad():
                sig = model(
                    torch.from_numpy(np.ascontiguousarray(p_te, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(v_te, dtype=bool)).to(device),
                ).cpu().numpy()
            l1 = np.abs(sig).sum(axis=1, keepdims=True)
            seed_preds.append(np.where(l1 > 1e-8, sig / np.maximum(l1, 1e-8), 0.0).astype(np.float32))
        oos_sig[te_s:te_e] = np.mean(seed_preds, axis=0)
        oos_mask[te_s:te_e] = v_te

    oos_idx = np.where(years >= first_oos_year)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])
    out: dict[str, dict[str, float]] = {}
    for bps in (0.0, 5.0, 10.0):
        rep = backtest_signals(
            oos_sig[oos_start:oos_end],
            oos_mask[oos_start:oos_end],
            fwd_src[oos_start + 1 : oos_end + 1],
            cost_bps=bps,
        )
        out[f"{int(bps)}bps"] = {
            "ann_mean": float(rep.ann_mean),
            "ann_vol": float(rep.ann_vol),
            "sharpe": float(rep.sharpe),
            "max_drawdown": float(rep.max_drawdown),
            "avg_turnover": float(rep.avg_daily_turnover),
            "avg_positions": float(rep.avg_active_positions),
        }
    print(f"  [{label}] Fourier P3 done in {time.perf_counter() - t_s:.1f}s | SR5={out['5bps']['sharpe']:.3f}", flush=True)
    return out


def _run_worker(worker: str, out_dir: Path) -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{worker}] Started | device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})", flush=True)

    npz_main = _find_input_file("dlsa_india_in_top_1000_residuals.npz")
    if npz_main is None:
        npz_main = Path("/tmp/dlsa_india_in_top_1000_residuals.npz")
        if not npz_main.exists():
            print(f"[{worker}] Downloading dlsa_india_in_top_1000_residuals.npz ...", flush=True)
            urllib.request.urlretrieve(DATA_URL, npz_main)
    npz_aux = _find_input_file("dlsa_india_phase56_aux.npz")
    fac_path = _find_input_file("iima_factors_aligned.parquet")
    assert npz_aux is not None and fac_path is not None, f"Missing aux={npz_aux} or fac={fac_path}"

    main_b = np.load(npz_main, allow_pickle=False)
    dates = main_b["dates"]
    u1000 = main_b["universe_mask"].astype(bool)
    is_valid_t = main_b["is_valid_t"].astype(bool)
    is_fno = main_b["is_fno"].astype(bool)
    ret_excess = main_b["ret_excess"].astype(np.float32)
    ret_total = main_b["ret_total"].astype(np.float32)
    res_iima = main_b["res_iima_4f"].astype(np.float32)
    val_iima = main_b["valid_iima_4f"].astype(bool) & np.isfinite(res_iima) & is_valid_t
    res_pca5 = main_b["res_pca_5"].astype(np.float32)
    val_pca5 = main_b["valid_pca_5"].astype(bool) & np.isfinite(res_pca5) & is_valid_t
    del main_b
    gc.collect()

    aux_b = np.load(npz_aux, allow_pickle=False)
    u300 = aux_b["in_top_300"].astype(bool) & is_valid_t
    u500 = aux_b["in_top_500"].astype(bool) & is_valid_t
    med_adv = aux_b["med_traded_val_lag1"].astype(np.float32)
    vol_z = aux_b["vol_z_f16"].astype(np.float32)
    open_clean = aux_b["open_clean_f16"].astype(np.float32)
    del aux_b
    gc.collect()

    fac_df = pd.read_parquet(fac_path)
    fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.normalize()
    fac_df = fac_df[fac_df["date"].isin(pd.to_datetime(dates))].sort_values("date")
    factors = fac_df[["rm_rf", "smb", "hml", "wml"]].to_numpy(dtype=np.float32)

    years = pd.to_datetime(dates).year
    oos_idx = np.where(years >= 2005)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])
    u_oos = u1000[oos_start:oos_end]
    r_tot_fwd = np.nan_to_num(ret_total[oos_start + 1 : oos_end + 1], nan=0.0)
    ew_bench_oos = np.where(u_oos, r_tot_fwd, 0.0).sum(axis=1) / np.maximum(u_oos.sum(axis=1), 1)
    fno_oos = is_fno[oos_start:oos_end]
    adv_oos = med_adv[oos_start:oos_end]

    cost_schedule = compute_india_cost_bps({
        "brokerage_bps": 1.0,
        "stt_delivery_bps": 10.0,
        "stt_futures_sell_bps": 2.0,
        "exchange_txn_bps": 0.32,
        "stamp_duty_buy_bps": 1.5,
        "sebi_turnover_bps": 0.01,
        "gst_rate_on_services": 0.18,
    })

    cum_iima, pv_iima = build_cumulative_paths_slice(res_iima, val_iima, 0, len(dates), lookback=30)
    pv_iima = pv_iima & u1000
    cum_pca5, pv_pca5 = build_cumulative_paths_slice(res_pca5, val_pca5, 0, len(dates), lookback=30)
    pv_pca5 = pv_pca5 & u1000

    p5_var_rows: list[dict] = []
    p5_liq_rows: list[dict] = []
    p6_rows: list[dict] = []
    partial_path = out_dir / f"partial_{worker}.json"

    def _save_partial() -> None:
        partial_path.write_text(
            json.dumps({"p5_var": p5_var_rows, "p5_liq": p5_liq_rows, "p6": p6_rows}, indent=2),
            encoding="utf-8",
        )

    def _rec(dim: str, var: str, sig: str, res_d: dict[str, dict[str, float]]) -> None:
        for ec, m in res_d.items():
            p6_rows.append({"dimension": dim, "variant": var, "signal_model": sig, "eval_cost": ec, **m})
        _save_partial()

    # Phase 5 branches: gpu0 handles iima_4f, gpu1 handles pca_5
    p5_branches = []
    if worker in ("all", "gpu0"):
        p5_branches.append(("iima_4f", res_iima, val_iima, cum_iima, pv_iima))
    if worker in ("all", "gpu1"):
        p5_branches.append(("pca_5", res_pca5, val_pca5, cum_pca5, pv_pca5))

    for res_name, res_arr, val_arr, c_mm, pv_mm in p5_branches:
        r_fwd_oos = res_arr[oos_start + 1 : oos_end + 1]
        for sig_name, model_fn, fcfg in [
            (
                "ffn",
                lambda: FFNSignalModel(lookback=30, hidden_dims=(64, 32), dropout=0.2),
                FoldTrainConfig(epochs=25, patience=6, batch_days=128, lr=1e-3, cost_bps=5.0, seeds=(42, 43, 44)),
            ),
            (
                "cnn_transformer",
                lambda: CNNTransformerSignalModel(lookback=30),
                FoldTrainConfig(epochs=20, patience=5, batch_days=128, lr=1.5e-3, cost_bps=5.0, seeds=(42, 43, 44)),
            ),
        ]:
            lbl = f"{worker}|P5:{res_name}:{sig_name}"
            print(f"\n>>> Starting {lbl} (wall {time.time() - t0:.1f}s)", flush=True)
            run_out = run_rolling_oos_experiment(
                model_fn=model_fn,
                dates=dates,
                residuals=res_arr,
                res_valid=val_arr,
                universe_mask=u1000,
                cfg=fcfg,
                cum_paths_memmap=c_mm,
                path_valid_memmap=pv_mm,
                device=dev,
                progress_label=lbl,
            )
            sig_oos = run_out["ensemble_signals"][oos_start:oos_end]
            mask_oos = run_out["ensemble_mask"][oos_start:oos_end]
            for r in evaluate_india_variants(
                sig_oos, mask_oos, r_fwd_oos, fno_oos, adv_oos, ew_bench_oos, cost_schedule, cost_bps=5.0
            ):
                p5_var_rows.append({"residual_model": res_name, "signal_model": sig_name, **r})
            for r in evaluate_liquidity_buckets(sig_oos, mask_oos, r_fwd_oos, adv_oos, cost_bps=5.0):
                p5_liq_rows.append({"residual_model": res_name, "signal_model": sig_name, **r})
            _save_partial()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # Phase 6 Dim 1-7 + CNN+T d64 on gpu1 (or all)
    if worker in ("all", "gpu1"):
        def _get_res(name: str, win: int = 60) -> tuple[np.ndarray, np.ndarray]:
            if win == 60 and name == "iima_4f":
                return res_iima, val_iima
            if win == 60 and name == "pca_5":
                return res_pca5, val_pca5
            m_obs = max(25, int(0.75 * win))
            if name == "iima_4f":
                r = compute_rolling_ols_residuals(ret_excess, is_valid_t, factors, window=win, min_obs=m_obs, device=dev)
            elif name == "market_only":
                r = compute_rolling_ols_residuals(ret_excess, is_valid_t, factors[:, :1], window=win, min_obs=m_obs, device=dev)
            elif name.startswith("pca_"):
                k = int(name.split("_")[1])
                r = compute_rolling_pca_residuals(ret_excess, is_valid_t, n_components=k, window=win, min_obs=m_obs, device=dev)
            elif name == "raw_none":
                return ret_excess, (is_valid_t & np.isfinite(ret_excess))
            else:
                raise ValueError(name)
            return r.residuals, r.valid_mask

        for fm in ("iima_4f", "market_only", "pca_3", "pca_5", "pca_10", "raw_none"):
            rr, vv = _get_res(fm, 60)
            _rec("factor_model", fm, "ou_stateful", _eval_ou_fast(rr, vv, u1000, dates, device=dev, label=f"{worker}|Dim1:{fm}"))
            _rec("factor_model", fm, "fourier_p3", _eval_fourier_fast(rr, vv, u1000, dates, cost_bps=5.0, device=dev, label=f"{worker}|Dim1:{fm}"))

        for L in (20, 30, 60):
            _rec("lookback_L", f"L={L}", "ou_stateful", _eval_ou_fast(res_iima, val_iima, u1000, dates, lookback=L, device=dev, label=f"{worker}|Dim2:L={L}"))
            _rec("lookback_L", f"L={L}", "fourier_p3", _eval_fourier_fast(res_iima, val_iima, u1000, dates, lookback=L, cost_bps=5.0, device=dev, label=f"{worker}|Dim2:L={L}"))

        for W in (40, 60, 120):
            rr, vv = _get_res("iima_4f", W)
            _rec("residual_window", f"W={W}", "ou_stateful", _eval_ou_fast(rr, vv, u1000, dates, device=dev, label=f"{worker}|Dim3:W={W}"))
            _rec("residual_window", f"W={W}", "fourier_p3", _eval_fourier_fast(rr, vv, u1000, dates, cost_bps=5.0, device=dev, label=f"{worker}|Dim3:W={W}"))

        for u_lbl, um in [("in_top_300", u300), ("in_top_500", u500), ("in_top_1000", u1000)]:
            _rec("universe_size", u_lbl, "ou_stateful", _eval_ou_fast(res_iima, val_iima, um, dates, device=dev, label=f"{worker}|Dim4:{u_lbl}"))
            _rec("universe_size", u_lbl, "fourier_p3", _eval_fourier_fast(res_iima, val_iima, um, dates, cost_bps=5.0, device=dev, label=f"{worker}|Dim4:{u_lbl}"))

        for lbl, lt, tl in [("sharpe_lam0", "sharpe", 0.0), ("sharpe_lam0.05", "sharpe", 0.05), ("mean_variance_lam0", "mean_variance", 0.0)]:
            _rec("objective", lbl, "fourier_p3", _eval_fourier_fast(res_iima, val_iima, u1000, dates, cost_bps=5.0, loss_type=lt, turnover_lambda=tl, device=dev, label=f"{worker}|Dim5:{lbl}"))

        for ty in (2, 4, 6):
            _rec("training_window", f"{ty}y", "fourier_p3", _eval_fourier_fast(res_iima, val_iima, u1000, dates, train_years=ty, cost_bps=5.0, device=dev, label=f"{worker}|Dim6:{ty}y"))

        for ilbl, pmat in [("residual_pnl_close", res_iima), ("excess_return_pnl_close", ret_excess), ("next_day_open_pnl", open_clean)]:
            _rec("implementation_pnl", ilbl, "ou_stateful", _eval_ou_fast(res_iima, val_iima, u1000, dates, pnl_returns=pmat, device=dev, label=f"{worker}|Dim7:{ilbl}"))
            _rec("implementation_pnl", ilbl, "fourier_p3", _eval_fourier_fast(res_iima, val_iima, u1000, dates, cost_bps=5.0, pnl_returns=pmat, device=dev, label=f"{worker}|Dim7:{ilbl}"))

        # Heavy d64 L2 CNN+Transformer runs on GPU 1 while GPU 0 runs the other neural ablations
        lbl_d64 = f"{worker}|P6:cnn_tr_d64_L2"
        print(f"\n>>> Starting {lbl_d64} (wall {time.time() - t0:.1f}s)", flush=True)
        out_d64 = run_rolling_oos_experiment(
            model_fn=lambda: CNNTransformerSignalModel(30, 1, 64, 5, 1, 4, 2, 128, 0.1),
            dates=dates,
            residuals=res_iima,
            res_valid=val_iima,
            universe_mask=u1000,
            cfg=FoldTrainConfig(epochs=18, patience=5, batch_days=64, lr=1.5e-3, cost_bps=5.0, seeds=(42, 43), use_amp=True),
            cum_paths_memmap=cum_iima,
            path_valid_memmap=pv_iima,
            device=dev,
            progress_label=lbl_d64,
        )
        _rec("neural_inputs_arch", "cnn_tr_d64_L2_res_only", "cnn_transformer", _pack_reports(out_d64))

    # Phase 6 Dim 8/9 GPU neural ablations on gpu0 (or all)
    if worker in ("all", "gpu0"):
        for lbl, sig_cls, model_fn, extra_ch, n_ep, b_days in [
            ("ffn_64_32_res_only", "ffn", lambda: FFNSignalModel(30, 1, (64, 32), 0.2), None, 22, 128),
            ("ffn_128_64_res_only", "ffn", lambda: FFNSignalModel(30, 1, (128, 64), 0.2), None, 22, 128),
            ("ffn_64_32_res_plus_vol", "ffn", lambda: FFNSignalModel(30, 2, (64, 32), 0.2), vol_z, 22, 128),
            ("cnn_res_only", "cnn", lambda: CNNSignalModel(30, 1, (16, 32), 5, 32, 0.2), None, 22, 128),
            ("cnn_tr_d32_L1_res_only", "cnn_transformer", lambda: CNNTransformerSignalModel(30, 1, 32, 5, 1, 4, 1, 64, 0.1), None, 18, 128),
            ("cnn_tr_d32_L1_res_plus_vol", "cnn_transformer", lambda: CNNTransformerSignalModel(30, 2, 32, 5, 1, 4, 1, 64, 0.1), vol_z, 18, 128),
        ]:
            plbl = f"{worker}|P6:{lbl}"
            print(f"\n>>> Starting {plbl} (wall {time.time() - t0:.1f}s)", flush=True)
            out = run_rolling_oos_experiment(
                model_fn=model_fn,
                dates=dates,
                residuals=res_iima,
                res_valid=val_iima,
                universe_mask=u1000,
                cfg=FoldTrainConfig(epochs=n_ep, patience=5, batch_days=b_days, lr=1.5e-3, cost_bps=5.0, seeds=(42, 43), use_amp=True),
                cum_paths_memmap=cum_iima,
                path_valid_memmap=pv_iima,
                extra_channel=extra_ch,
                device=dev,
                progress_label=plbl,
            )
            _rec("neural_inputs_arch", lbl, sig_cls, _pack_reports(out))
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        for lbl, lt, tl, pnl_m in [
            ("ffn_mean_variance", "mean_variance", 0.0, None),
            ("ffn_sharpe_lam0.05", "sharpe", 0.05, None),
            ("ffn_next_day_open", "sharpe", 0.0, open_clean),
        ]:
            plbl = f"{worker}|P6:{lbl}"
            print(f"\n>>> Starting {plbl} (wall {time.time() - t0:.1f}s)", flush=True)
            out = run_rolling_oos_experiment(
                model_fn=lambda: FFNSignalModel(30, 1, (64, 32), 0.2),
                dates=dates,
                residuals=res_iima,
                res_valid=val_iima,
                universe_mask=u1000,
                cfg=FoldTrainConfig(epochs=22, patience=5, batch_days=128, lr=1e-3, cost_bps=5.0, loss_type=lt, turnover_lambda=tl, seeds=(42, 43), use_amp=True),
                cum_paths_memmap=cum_iima,
                path_valid_memmap=pv_iima,
                pnl_returns=pnl_m,
                device=dev,
                progress_label=plbl,
            )
            _rec("neural_obj_exec", lbl, "ffn", _pack_reports(out))

    _save_partial()
    print(f"[{worker}] WORKER COMPLETE in {time.time() - t0:.1f}s!", flush=True)


def _write_final_outputs(out_dir: Path, p5_var: list[dict], p5_liq: list[dict], p6_rows: list[dict], elapsed: float) -> None:
    pd.DataFrame(p5_var).to_csv(out_dir / "phase5_neural_india_variants.csv", index=False)
    pd.DataFrame(p5_liq).to_csv(out_dir / "phase5_neural_liquidity_buckets.csv", index=False)
    df6 = pd.DataFrame(p6_rows)
    df6.to_csv(out_dir / "phase6_ablations.csv", index=False)
    (out_dir / "phase6_results.json").write_text(json.dumps({"elapsed_sec": elapsed, "results": p6_rows}, indent=2), encoding="utf-8")

    md = [
        "# Phase 6 Kaggle T4 x2 Ablations & Robustness (`2005-2025`)",
        "",
        f"- Total wall-clock runtime: `{elapsed:.1f}s`",
        "",
        "## Summary at 5 bps Evaluation Cost",
        "| Dimension | Variant | Signal Model | Ann Mean | Ann Vol | Sharpe | Max DD | Turnover | Avg Pos |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df6[df6["eval_cost"] == "5bps"].iterrows():
        md.append(
            f"| {r['dimension']} | {r['variant']} | {r['signal_model']} | {r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | {r['max_drawdown']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} |"
        )
    (out_dir / "phase6_summary.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["all", "gpu0", "gpu1"], default="all")
    args = parser.parse_args()

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.worker == "all" and n_gpus >= 2:
        print(f"Launching dual-GPU parallel workers across {n_gpus} GPUs ...", flush=True)
        procs = []
        for w_name, gpu_id in [("gpu0", "0"), ("gpu1", "1")]:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            p = subprocess.Popen(
                [sys.executable, "-u", "-m", "scripts.kaggle_phase56_runner", "--worker", w_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            procs.append((w_name, p))

        def _stream(proc):
            for line in proc.stdout:
                print(line, end="", flush=True)

        threads = [threading.Thread(target=_stream, args=(p,), daemon=True) for _, p in procs]
        for th in threads:
            th.start()
        for w_name, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {w_name} failed with exit code {rc}")
        for th in threads:
            th.join(timeout=5.0)

        p5_var, p5_liq, p6_rows = [], [], []
        for w_name in ("gpu0", "gpu1"):
            d = json.loads((out_dir / f"partial_{w_name}.json").read_text(encoding="utf-8"))
            p5_var.extend(d["p5_var"])
            p5_liq.extend(d["p5_liq"])
            p6_rows.extend(d["p6"])
        _write_final_outputs(out_dir, p5_var, p5_liq, p6_rows, time.time() - t0)
        print(f"DUAL-GPU PHASE 5+6 COMPLETE in {time.time() - t0:.1f}s!", flush=True)
    else:
        _run_worker(args.worker, out_dir)
        d = json.loads((out_dir / f"partial_{args.worker}.json").read_text(encoding="utf-8"))
        if args.worker == "all":
            _write_final_outputs(out_dir, d["p5_var"], d["p5_liq"], d["p6"], time.time() - t0)


if __name__ == "__main__":
    main()
