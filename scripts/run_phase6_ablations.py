"""Phase 6 runner: systematic ablations & robustness checks across all Slide-16 dimensions."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.config import load_config
from portfolio.core import backtest_signals
from residuals.factor_residuals import (
    build_cumulative_paths_slice,
    compute_rolling_ols_residuals,
    compute_rolling_pca_residuals,
)
from residuals.panel_tensors import load_dense_panel
from signals.cnn_transformer import CNNTransformerSignalModel
from signals.ffn import FFNSignalModel
from signals.fourier import train_fourier_window
from signals.ou import compute_ou_signals
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment

logger = logging.getLogger(__name__)


def _load_universe_and_volume_matrices(
    panel_path: Path,
    dates: np.ndarray,
    isins: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load top-300/500/1000 masks and strictly lagged (t-1) 20-day log-volume z-score channel."""
    df = pd.read_parquet(
        panel_path,
        columns=["date", "isin", "volume", "in_top_300", "in_top_500", "in_top_1000", "is_valid_t"],
    )
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    date_to_t = {pd.Timestamp(d): idx for idx, d in enumerate(dates)}
    isin_to_i = {isin: idx for idx, isin in enumerate(isins)}
    df = df[df["date"].isin(date_to_t) & df["isin"].isin(isin_to_i)].copy()

    T, N = len(dates), len(isins)
    t_idx = df["date"].map(date_to_t).to_numpy(dtype=np.int64)
    i_idx = df["isin"].map(isin_to_i).to_numpy(dtype=np.int64)

    masks = {}
    valid_t = np.zeros((T, N), dtype=bool)
    valid_t[t_idx, i_idx] = df["is_valid_t"].eq(True).to_numpy(dtype=bool)
    for col in ("in_top_300", "in_top_500", "in_top_1000"):
        m = np.zeros((T, N), dtype=bool)
        m[t_idx, i_idx] = df[col].eq(True).to_numpy(dtype=bool)
        masks[col] = m & valid_t

    vol_mat = np.full((T, N), np.nan, dtype=np.float32)
    vol_mat[t_idx, i_idx] = np.log1p(np.maximum(df["volume"].to_numpy(dtype=np.float32), 0.0))

    # Strictly lagged t-1 20-day rolling z-score along time axis -> zero lookahead for day t
    vol_df = pd.DataFrame(vol_mat)
    vol_lag = vol_df.shift(1)
    mu = vol_lag.rolling(20, min_periods=10).mean()
    sd = vol_lag.rolling(20, min_periods=10).std(ddof=0).clip(lower=1e-4)
    vol_z = ((vol_lag - mu) / sd).clip(-5.0, 5.0).fillna(0.0).to_numpy(dtype=np.float32)
    return masks, vol_z


def _eval_ou_ablation(
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    dates: np.ndarray,
    lookback: int = 30,
    first_oos_year: int = 2005,
    pnl_returns: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Run OU Stateful baseline for a given residual/lookback/universe/PnL configuration."""
    T, _ = residuals.shape
    years = pd.to_datetime(dates).year
    oos_idx = np.where(years >= first_oos_year)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])

    # Build paths in chunks to keep RAM modest
    paths = np.zeros((T, residuals.shape[1], lookback), dtype=np.float32)
    pvalid = np.zeros((T, residuals.shape[1]), dtype=bool)
    for s in range(0, T, 512):
        e = min(s + 512, T)
        p_c, pv_c = build_cumulative_paths_slice(residuals, res_valid, s, e, lookback=lookback)
        pv_c = pv_c & universe_mask[s:e]
        p_c[~pv_c] = 0.0
        paths[s:e] = p_c
        pvalid[s:e] = pv_c

    raw_sig, _ = compute_ou_signals(paths, pvalid, mode="stateful_threshold", device="cpu")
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
            "ann_mean": rep.ann_mean,
            "ann_vol": rep.ann_vol,
            "sharpe": rep.sharpe,
            "max_drawdown": rep.max_drawdown,
            "avg_turnover": rep.avg_daily_turnover,
            "avg_positions": rep.avg_active_positions,
        }
    return out


def _eval_fourier_ablation(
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
    seeds: tuple[int, ...] = (42,),
    epochs: int = 20,
    lr: float = 1.5e-2,
    batch_days: int = 1024,
    cum_paths_mm: np.ndarray | None = None,
    path_valid_mm: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Run rolling Fourier P3 ablation cleanly across any lookback / train_years / objective / PnL."""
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

        if cum_paths_mm is not None and path_valid_mm is not None and lookback == 30:
            p_tr = np.asarray(cum_paths_mm[tr_s:tr_e], dtype=np.float32)
            v_tr = np.asarray(path_valid_mm[tr_s:tr_e], dtype=bool) & universe_mask[tr_s:tr_e]
            p_te = np.asarray(cum_paths_mm[te_s:te_e], dtype=np.float32)
            v_te = np.asarray(path_valid_mm[te_s:te_e], dtype=bool) & universe_mask[te_s:te_e]
        else:
            p_tr, pv_tr = build_cumulative_paths_slice(residuals, res_valid, tr_s, tr_e, lookback=lookback)
            v_tr = pv_tr & universe_mask[tr_s:tr_e]
            p_te, pv_te = build_cumulative_paths_slice(residuals, res_valid, te_s, te_e, lookback=lookback)
            v_te = pv_te & universe_mask[te_s:te_e]
        r_tr = fwd_src[tr_s + 1 : tr_e + 1]

        seed_preds = []
        for s in seeds:
            model = train_fourier_window(
                paths_train=p_tr,
                valid_train=v_tr,
                fwd_ret_train=r_tr,
                n_freqs=n_freqs,
                epochs=epochs,
                lr=lr,
                batch_days=batch_days,
                cost_bps=cost_bps,
                loss_type=loss_type,
                turnover_lambda=turnover_lambda,
                seed=s,
                device="cpu",
            )
            with torch.no_grad():
                sig = model(
                    torch.from_numpy(np.ascontiguousarray(p_te, dtype=np.float32)),
                    torch.from_numpy(np.ascontiguousarray(v_te, dtype=bool)),
                ).numpy()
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
            "ann_mean": rep.ann_mean,
            "ann_vol": rep.ann_vol,
            "sharpe": rep.sharpe,
            "max_drawdown": rep.max_drawdown,
            "avg_turnover": rep.avg_daily_turnover,
            "avg_positions": rep.avg_active_positions,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 ablations & robustness checks (Slide 16)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--first-oos-year", type=int, default=2005)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-neural-ablations", action="store_true", help="Run FFN (+ GPU CNN+T) volume/arch ablations")
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    proc_dir = Path(cfg["paths"]["processed_dir"])
    rep_dir = Path(args.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    panel = load_dense_panel(
        panel_path=proc_dir / "india_equity_panel.parquet",
        factors_path=proc_dir / "iima_factors_aligned.parquet",
        universe_col="in_top_1000",
        use_winsorised=True,
    )
    univ_masks, vol_z = _load_universe_and_volume_matrices(
        proc_dir / "india_equity_panel.parquet", panel.dates, panel.isins
    )

    # Precompute / load standard 60d residuals
    res_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_residuals(model_name: str, window: int = 60) -> tuple[np.ndarray, np.ndarray]:
        key = (model_name, window)
        if key in res_cache:
            return res_cache[key]
        if window == 60 and model_name in ("iima_4f", "pca_5"):
            bdir = proc_dir / "tensors" / f"in_top_1000_{model_name}"
            if (bdir / "residuals.npy").exists():
                r_arr = np.asarray(np.load(bdir / "residuals.npy", mmap_mode="r"), dtype=np.float32)
                v_arr = np.isfinite(r_arr) & panel.is_valid_t
                res_cache[key] = (r_arr, v_arr)
                return r_arr, v_arr

        min_obs = max(25, int(0.75 * window))
        if model_name == "iima_4f":
            r = compute_rolling_ols_residuals(panel.ret_excess, panel.is_valid_t, panel.factors, window=window, min_obs=min_obs, device=args.device)
        elif model_name == "market_only":
            r = compute_rolling_ols_residuals(panel.ret_excess, panel.is_valid_t, panel.factors[:, :1], window=window, min_obs=min_obs, device=args.device)
        elif model_name.startswith("pca_"):
            k = int(model_name.split("_")[1])
            r = compute_rolling_pca_residuals(panel.ret_excess, panel.is_valid_t, n_components=k, window=window, min_obs=min_obs, device=args.device)
        elif model_name == "raw_none":
            v = panel.is_valid_t & np.isfinite(panel.ret_excess)
            res_cache[key] = (panel.ret_excess, v)
            return panel.ret_excess, v
        else:
            raise ValueError(f"Unknown residual model: {model_name}")
        res_cache[key] = (r.residuals, r.valid_mask)
        return r.residuals, r.valid_mask

    rows: list[dict] = []

    def _record(dimension: str, variant: str, signal_model: str, res_dict: dict[str, dict[str, float]]) -> None:
        for eval_cost, m in res_dict.items():
            rows.append({
                "dimension": dimension,
                "variant": variant,
                "signal_model": signal_model,
                "eval_cost": eval_cost,
                **m,
            })
        pd.DataFrame(rows).to_csv(rep_dir / "phase6_ablations.csv", index=False)

    t_start = time.perf_counter()
    r_iima, v_iima = _get_residuals("iima_4f", 60)
    u1000 = univ_masks["in_top_1000"]
    bdir_iima = proc_dir / "tensors" / "in_top_1000_iima_4f"
    cum_mm_iima = np.load(bdir_iima / "cum_paths.npy", mmap_mode="r") if (bdir_iima / "cum_paths.npy").exists() else None
    pv_mm_iima = np.load(bdir_iima / "path_valid.npy", mmap_mode="r") if (bdir_iima / "path_valid.npy").exists() else None

    # 1. Factor Model Ablation (iima_4f, market_only, pca_3, pca_5, pca_10, raw_none)
    for fm in ("iima_4f", "market_only", "pca_3", "pca_5", "pca_10", "raw_none"):
        logger.info("[Dim 1: Factor Model] %s", fm)
        rr, vv = _get_residuals(fm, 60)
        bdir_fm = proc_dir / "tensors" / f"in_top_1000_{fm}"
        cm_fm = np.load(bdir_fm / "cum_paths.npy", mmap_mode="r") if (bdir_fm / "cum_paths.npy").exists() else None
        pm_fm = np.load(bdir_fm / "path_valid.npy", mmap_mode="r") if (bdir_fm / "path_valid.npy").exists() else None
        _record("factor_model", fm, "ou_stateful", _eval_ou_ablation(rr, vv, u1000, panel.dates))
        _record("factor_model", fm, "fourier_p3", _eval_fourier_ablation(rr, vv, u1000, panel.dates, cost_bps=5.0, cum_paths_mm=cm_fm, path_valid_mm=pm_fm))

    # 2. Lookback L Ablation (20, 30, 60)
    for L in (20, 30, 60):
        logger.info("[Dim 2: Lookback L] L=%d", L)
        _record("lookback_L", f"L={L}", "ou_stateful", _eval_ou_ablation(r_iima, v_iima, u1000, panel.dates, lookback=L))
        _record("lookback_L", f"L={L}", "fourier_p3", _eval_fourier_ablation(r_iima, v_iima, u1000, panel.dates, lookback=L, cost_bps=5.0, cum_paths_mm=cum_mm_iima if L == 30 else None, path_valid_mm=pv_mm_iima if L == 30 else None))

    # 3. Residual Estimation Window Ablation (40, 60, 120)
    for W in (40, 60, 120):
        logger.info("[Dim 3: Residual Window] W=%d", W)
        rr, vv = _get_residuals("iima_4f", W)
        _record("residual_window", f"W={W}", "ou_stateful", _eval_ou_ablation(rr, vv, u1000, panel.dates))
        _record("residual_window", f"W={W}", "fourier_p3", _eval_fourier_ablation(rr, vv, u1000, panel.dates, cost_bps=5.0, cum_paths_mm=cum_mm_iima if W == 60 else None, path_valid_mm=pv_mm_iima if W == 60 else None))

    # 4. Universe Size Ablation (in_top_300, in_top_500, in_top_1000)
    for ucol in ("in_top_300", "in_top_500", "in_top_1000"):
        logger.info("[Dim 4: Universe Size] %s", ucol)
        um = univ_masks[ucol]
        _record("universe_size", ucol, "ou_stateful", _eval_ou_ablation(r_iima, v_iima, um, panel.dates))
        _record("universe_size", ucol, "fourier_p3", _eval_fourier_ablation(r_iima, v_iima, um, panel.dates, cost_bps=5.0, cum_paths_mm=cum_mm_iima, path_valid_mm=pv_mm_iima))

    # 5. Objective Ablation (Sharpe vs Mean-Variance, turnover penalty)
    for lbl, ltype, tlam in [
        ("sharpe_lam0", "sharpe", 0.0),
        ("sharpe_lam0.05", "sharpe", 0.05),
        ("mean_variance_lam0", "mean_variance", 0.0),
    ]:
        logger.info("[Dim 5: Objective] %s", lbl)
        _record("objective", lbl, "fourier_p3", _eval_fourier_ablation(r_iima, v_iima, u1000, panel.dates, cost_bps=5.0, loss_type=ltype, turnover_lambda=tlam, cum_paths_mm=cum_mm_iima, path_valid_mm=pv_mm_iima))

    # 6. Training Window Ablation (2, 4, 6 years)
    for ty in (2, 4, 6):
        logger.info("[Dim 6: Training Window] %d years", ty)
        _record("training_window", f"{ty}y", "fourier_p3", _eval_fourier_ablation(r_iima, v_iima, u1000, panel.dates, train_years=ty, cost_bps=5.0, cum_paths_mm=cum_mm_iima, path_valid_mm=pv_mm_iima))

    # 7. Implementation PnL & Execution Timing Ablation (residual vs excess vs next-day open)
    # Clean ret_open_next_open[t] = (open[t+1]/open[t] - 1) using same outlier/CA guard as ret_total
    open_clean = np.where(
        np.isfinite(panel.ret_open_next_open) & np.isfinite(panel.ret_total),
        np.clip(panel.ret_open_next_open - panel.rf[:, None], -0.25, 0.25),
        np.nan,
    ).astype(np.float32)
    for impl_lbl, pnl_mat in [
        ("residual_pnl_close", r_iima),
        ("excess_return_pnl_close", panel.ret_excess),
        ("next_day_open_pnl", open_clean),
    ]:
        logger.info("[Dim 7: Execution / PnL] %s", impl_lbl)
        _record("implementation_pnl", impl_lbl, "ou_stateful", _eval_ou_ablation(r_iima, v_iima, u1000, panel.dates, pnl_returns=pnl_mat))
        _record("implementation_pnl", impl_lbl, "fourier_p3", _eval_fourier_ablation(r_iima, v_iima, u1000, panel.dates, cost_bps=5.0, pnl_returns=pnl_mat, cum_paths_mm=cum_mm_iima, path_valid_mm=pv_mm_iima))

    # 8. Optional Neural Architecture & Residual+Volume Input Ablations (FFN on CPU or GPU; CNN+Transformer on GPU)
    if args.run_neural_ablations:
        bdir = proc_dir / "tensors" / "in_top_1000_iima_4f"
        cum_mm = np.load(bdir / "cum_paths.npy", mmap_mode="r")
        pv_mm = np.load(bdir / "path_valid.npy", mmap_mode="r")
        use_gpu = torch.cuda.is_available() and args.device != "cpu"
        epochs = 30 if use_gpu else 15
        patience = 6 if use_gpu else 4
        seeds = (42, 43) if use_gpu else (42,)
        b_days = 128 if use_gpu else 512

        for lbl, in_ch, hdims, extra_ch in [
            ("ffn_64_32_res_only", 1, (64, 32), None),
            ("ffn_128_64_res_only", 1, (128, 64), None),
            ("ffn_64_32_res_plus_vol", 2, (64, 32), vol_z),
        ]:
            logger.info("[Dim 8/9: Neural Inputs & Arch] %s", lbl)
            out = run_rolling_oos_experiment(
                model_fn=lambda ic=in_ch, hd=hdims: FFNSignalModel(lookback=30, in_channels=ic, hidden_dims=hd, dropout=0.2),
                dates=panel.dates,
                residuals=r_iima,
                res_valid=v_iima,
                universe_mask=u1000,
                cfg=FoldTrainConfig(epochs=epochs, patience=patience, batch_days=b_days, cost_bps=5.0, seeds=seeds, use_amp=use_gpu),
                cum_paths_memmap=cum_mm,
                path_valid_memmap=pv_mm,
                extra_channel=extra_ch,
                device=args.device,
            )
            res_fmt = {
                k: {
                    "ann_mean": rep.ann_mean,
                    "ann_vol": rep.ann_vol,
                    "sharpe": rep.sharpe,
                    "max_drawdown": rep.max_drawdown,
                    "avg_turnover": rep.avg_daily_turnover,
                    "avg_positions": rep.avg_active_positions,
                }
                for k, rep in out["reports_by_cost"].items()
            }
            _record("neural_inputs_arch", lbl, "ffn", res_fmt)

        if use_gpu:
            for lbl, in_ch, d_m, n_lay, extra_ch in [
                ("cnn_tr_d32_L1_res_only", 1, 32, 1, None),
                ("cnn_tr_d64_L2_res_only", 1, 64, 2, None),
                ("cnn_tr_d32_L1_res_plus_vol", 2, 32, 1, vol_z),
            ]:
                logger.info("[Dim 8/9: GPU CNN+Transformer] %s", lbl)
                out = run_rolling_oos_experiment(
                    model_fn=lambda ic=in_ch, dm=d_m, nl=n_lay: CNNTransformerSignalModel(
                        lookback=30, in_channels=ic, d_model=dm, num_layers=nl, dim_feedforward=dm * 2
                    ),
                    dates=panel.dates,
                    residuals=r_iima,
                    res_valid=v_iima,
                    universe_mask=u1000,
                    cfg=FoldTrainConfig(epochs=35, patience=7, cost_bps=5.0, seeds=(42, 43), use_amp=True),
                    cum_paths_memmap=cum_mm,
                    path_valid_memmap=pv_mm,
                    extra_channel=extra_ch,
                    device=args.device,
                )
                res_fmt = {
                    k: {
                        "ann_mean": rep.ann_mean,
                        "ann_vol": rep.ann_vol,
                        "sharpe": rep.sharpe,
                        "max_drawdown": rep.max_drawdown,
                        "avg_turnover": rep.avg_daily_turnover,
                        "avg_positions": rep.avg_active_positions,
                    }
                    for k, rep in out["reports_by_cost"].items()
                }
                _record("neural_inputs_arch", lbl, "cnn_transformer", res_fmt)

    elapsed = time.perf_counter() - t_start
    df = pd.DataFrame(rows)
    df.to_csv(rep_dir / "phase6_ablations.csv", index=False)
    (rep_dir / "phase6_results.json").write_text(
        json.dumps({"elapsed_sec": elapsed, "results": rows}, indent=2), encoding="utf-8"
    )

    md = [
        "# Phase 6 Ablations & Robustness Results (`2005-2025`)",
        "",
        f"- Total runtime: `{elapsed:.1f}s`",
        "",
        "## Summary at 5 bps Evaluation Cost",
        "| Dimension | Variant | Signal Model | Ann Mean | Ann Vol | Sharpe | Max DD | Turnover | Avg Pos |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df[df["eval_cost"] == "5bps"].iterrows():
        md.append(
            f"| {r['dimension']} | {r['variant']} | {r['signal_model']} | {r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | {r['max_drawdown']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} |"
        )
    (rep_dir / "phase6_summary.md").write_text("\n".join(md), encoding="utf-8")
    logger.info("Phase 6 ablations complete in %.1fs -> %s", elapsed, rep_dir / "phase6_summary.md")


if __name__ == "__main__":
    main()
