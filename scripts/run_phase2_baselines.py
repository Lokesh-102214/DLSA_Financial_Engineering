"""Phase 2 runner: residual diagnostics (IIMA 4F, Market, PCA, Raw) and OU/Fourier OOS baselines."""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.config import load_config
from portfolio.core import backtest_signals
from residuals.factor_residuals import (
    ResidualResult,
    build_cumulative_paths_slice,
    compute_residual_diagnostics,
    compute_rolling_ols_residuals,
    compute_rolling_pca_residuals,
)
from residuals.panel_tensors import load_dense_panel, save_memmap_bundle_streaming
from signals.fourier import train_fourier_window
from signals.ou import fit_ou_ar1

logger = logging.getLogger(__name__)


def _compute_ou_signals_streaming(
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    lookback: int = 30,
    enter_threshold: float = 1.25,
    exit_threshold: float = 0.50,
    min_kappa_annual: float = 8.4,
    clip_s: float = 4.0,
    chunk_days: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute both stateful-threshold and linear OU signals without allocating (T, N, L) in RAM."""
    T, N = residuals.shape
    sig_stateful = np.zeros((T, N), dtype=np.float32)
    sig_linear = np.zeros((T, N), dtype=np.float32)
    eff_valid_all = np.zeros((T, N), dtype=bool)
    pos = np.zeros(N, dtype=np.float32)

    for start in range(0, T, chunk_days):
        end = min(start + chunk_days, T)
        p_chunk, pv_chunk = build_cumulative_paths_slice(residuals, res_valid, start, end, lookback=lookback)
        eff_chunk = pv_chunk & universe_mask[start:end]
        ou = fit_ou_ar1(p_chunk, eff_chunk, device="cpu")
        del p_chunk

        valid_mr = (
            eff_chunk
            & np.isfinite(ou.s_score)
            & np.isfinite(ou.kappa_annual)
            & (ou.kappa_annual >= min_kappa_annual)
        )
        s_clip = np.clip(np.where(valid_mr, ou.s_score, 0.0), -clip_s, clip_s)
        sig_linear[start:end] = np.where(valid_mr, -s_clip, 0.0).astype(np.float32)
        eff_valid_all[start:end] = eff_chunk

        for rel_t in range(end - start):
            v = eff_chunk[rel_t]
            mr = valid_mr[rel_t]
            s = ou.s_score[rel_t]

            pos[~v] = 0.0
            exit_long = (pos > 0) & ((~mr) | (s >= -exit_threshold))
            exit_short = (pos < 0) & ((~mr) | (s <= exit_threshold))
            pos[exit_long | exit_short] = 0.0

            enter_long = (pos == 0) & mr & (s <= -enter_threshold)
            enter_short = (pos == 0) & mr & (s >= enter_threshold)
            pos[enter_long] = 1.0
            pos[enter_short] = -1.0
            sig_stateful[start + rel_t] = pos

    return sig_stateful, sig_linear, eff_valid_all


def _eval_rolling_fourier_oos_streaming(
    dates: np.ndarray,
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    lookback: int = 30,
    train_years: int = 4,
    first_oos_year: int = 2005,
    n_freqs: int = 8,
    epochs: int = 40,
    lr: float = 5e-3,
    cost_bps: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train FourierSignalModel on trailing 4-year path slices and stitch yearly OOS signals."""
    years = pd.to_datetime(dates).year
    T, N = residuals.shape
    oos_sig = np.zeros((T, N), dtype=np.float32)
    oos_mask = np.zeros((T, N), dtype=bool)

    unique_years = sorted(int(y) for y in np.unique(years) if y >= first_oos_year)
    for yr in unique_years:
        tr_idx = np.where((years >= yr - train_years) & (years < yr))[0]
        te_idx = np.where(years == yr)[0]
        if len(tr_idx) < 200 or len(te_idx) == 0:
            continue

        tr_start, tr_end = int(tr_idx[0]), int(tr_idx[-1])  # excludes last day crossing into yr
        p_tr, pv_tr = build_cumulative_paths_slice(residuals, res_valid, tr_start, tr_end, lookback=lookback)
        v_tr = pv_tr & universe_mask[tr_start:tr_end]

        model = train_fourier_window(
            paths_train=p_tr,
            valid_train=v_tr,
            fwd_ret_train=residuals[tr_start + 1 : tr_end + 1],
            n_freqs=n_freqs,
            epochs=epochs,
            lr=lr,
            cost_bps=cost_bps,
            batch_days=64,
            seed=seed,
        )
        del p_tr, pv_tr, v_tr

        te_start, te_end = int(te_idx[0]), int(te_idx[-1]) + 1
        p_te, pv_te = build_cumulative_paths_slice(residuals, res_valid, te_start, te_end, lookback=lookback)
        v_te = pv_te & universe_mask[te_start:te_end]
        with torch.no_grad():
            oos_sig[te_start:te_end] = model(
                torch.from_numpy(p_te), torch.from_numpy(v_te)
            ).numpy()
            oos_mask[te_start:te_end] = v_te
        del p_te, pv_te, v_te
        gc.collect()

    return oos_sig, oos_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 residuals + OU/Fourier baselines")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--universe", type=str, default="in_top_1000")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--min-obs", type=int, default=45)
    parser.add_argument("--pca-k", type=int, default=5)
    parser.add_argument("--first-oos-year", type=int, default=2005)
    parser.add_argument("--save-tensors", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    proc_dir = Path(cfg["paths"]["processed_dir"])
    reports_dir = Path(cfg["_project_root"]) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dense panel for universe=%s...", args.universe)
    panel = load_dense_panel(
        panel_path=proc_dir / "india_equity_panel.parquet",
        factors_path=proc_dir / "iima_factors_aligned.parquet",
        universe_col=args.universe,
        use_winsorised=True,
    )
    logger.info("Dense panel loaded: T=%d, N=%d", panel.ret_excess.shape[0], panel.ret_excess.shape[1])

    years = pd.to_datetime(panel.dates).year
    oos_slice = np.where(years >= args.first_oos_year)[0]
    oos_start, oos_end = int(oos_slice[0]), int(oos_slice[-1])

    diagnostics: dict[str, dict] = {}
    results_table: list[dict] = []
    shuf_sharpe = float("nan")

    model_names = ("iima_4f", "market_only", f"pca_{args.pca_k}", "raw_none")
    for res_name in model_names:
        if res_name == "iima_4f":
            res = compute_rolling_ols_residuals(
                panel.ret_excess, panel.is_valid_t, panel.factors, window=args.window, min_obs=args.min_obs
            )
        elif res_name == "market_only":
            res = compute_rolling_ols_residuals(
                panel.ret_excess, panel.is_valid_t, panel.factors[:, :1], window=args.window, min_obs=args.min_obs
            )
        elif res_name == f"pca_{args.pca_k}":
            res = compute_rolling_pca_residuals(
                panel.ret_excess, panel.is_valid_t, n_components=args.pca_k, window=args.window, min_obs=args.min_obs
            )
        else:
            res = ResidualResult(
                residuals=np.where(panel.is_valid_t, panel.ret_excess, np.nan).astype(np.float32),
                betas=None,
                r2=None,
                valid_mask=panel.is_valid_t.copy(),
            )

        diag = compute_residual_diagnostics(panel.dates, panel.ret_excess, res, panel.universe_mask)
        diagnostics[res_name] = diag
        # Free betas and R^2 immediately (~400 MB) before path/signal steps
        res.betas = None
        res.r2 = None
        gc.collect()
        logger.info(
            "Residual %-12s | corr_raw=%.4f -> corr_res=%.4f | mean_R2=%.4f | med_dBeta=%.4f",
            res_name,
            diag["mean_abs_corr_raw_excess"],
            diag["mean_abs_corr_residual"],
            diag["mean_r2"],
            diag["median_daily_abs_beta_change"],
        )

        if args.save_tensors and res_name in ("iima_4f", f"pca_{args.pca_k}"):
            save_memmap_bundle_streaming(
                proc_dir / "tensors",
                panel,
                res.residuals,
                res.valid_mask,
                lookback=args.lookback,
                tag=f"{args.universe}_{res_name}",
            )

        # OU baselines (stateful threshold + linear)
        sig_stateful, sig_linear, eff_valid = _compute_ou_signals_streaming(
            res.residuals, res.valid_mask, panel.universe_mask, lookback=args.lookback
        )
        for ou_mode, ou_sig in (("stateful_threshold", sig_stateful), ("linear", sig_linear)):
            for bps in (0.0, 5.0, 10.0):
                rep = backtest_signals(
                    ou_sig[oos_start:oos_end],
                    eff_valid[oos_start:oos_end],
                    res.residuals[oos_start + 1 : oos_end + 1],
                    cost_bps=bps,
                )
                results_table.append(
                    {
                        "residual_model": res_name,
                        "signal_model": f"ou_{ou_mode}",
                        "cost_bps": bps,
                        "ann_mean": rep.ann_mean,
                        "ann_vol": rep.ann_vol,
                        "sharpe": rep.sharpe,
                        "max_drawdown": rep.max_drawdown,
                        "hit_rate": rep.hit_rate,
                        "avg_turnover": rep.avg_daily_turnover,
                        "avg_positions": rep.avg_active_positions,
                    }
                )

        if res_name == "iima_4f":
            rng = np.random.default_rng(42)
            fwd_oos = res.residuals[oos_start + 1 : oos_end + 1]
            shuf_list = []
            for _ in range(5):
                perm = rng.permutation(len(fwd_oos))
                shuf_list.append(
                    backtest_signals(sig_stateful[oos_start:oos_end], eff_valid[oos_start:oos_end], fwd_oos[perm], cost_bps=0.0).sharpe
                )
            shuf_sharpe = float(np.mean(shuf_list))

        del sig_stateful, sig_linear, eff_valid
        gc.collect()

        # Fourier rolling 4y-train / 1y-test OOS baseline
        f_sig, f_mask = _eval_rolling_fourier_oos_streaming(
            panel.dates,
            res.residuals,
            res.valid_mask,
            panel.universe_mask,
            lookback=args.lookback,
            first_oos_year=args.first_oos_year,
            cost_bps=0.0,
        )
        for bps in (0.0, 5.0, 10.0):
            rep_f = backtest_signals(
                f_sig[oos_start:oos_end],
                f_mask[oos_start:oos_end],
                res.residuals[oos_start + 1 : oos_end + 1],
                cost_bps=bps,
            )
            results_table.append(
                {
                    "residual_model": res_name,
                    "signal_model": "fourier_oos",
                    "cost_bps": bps,
                    "ann_mean": rep_f.ann_mean,
                    "ann_vol": rep_f.ann_vol,
                    "sharpe": rep_f.sharpe,
                    "max_drawdown": rep_f.max_drawdown,
                    "hit_rate": rep_f.hit_rate,
                    "avg_turnover": rep_f.avg_daily_turnover,
                    "avg_positions": rep_f.avg_active_positions,
                }
            )
        del f_sig, f_mask, res
        gc.collect()

    payload = {
        "universe": args.universe,
        "T": int(panel.ret_excess.shape[0]),
        "N": int(panel.ret_excess.shape[1]),
        "oos_start": str(pd.Timestamp(panel.dates[oos_start]).date()),
        "oos_end": str(pd.Timestamp(panel.dates[oos_end]).date()),
        "residual_diagnostics": diagnostics,
        "oos_results": results_table,
        "shuffled_label_sanity_sharpe_5perm_mean": shuf_sharpe,
    }
    (reports_dir / "phase2_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    df_res = pd.DataFrame(results_table)
    md_lines = [
        f"# Phase 2 Diagnostics ({args.universe}, OOS {payload['oos_start']} to {payload['oos_end']})",
        "",
        "## Residual Diagnostics",
        "| Model | Raw |corr| | Residual |corr| | Mean R² | Median |Δβ| |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, d in diagnostics.items():
        md_lines.append(
            f"| {k} | {d['mean_abs_corr_raw_excess']:.4f} | {d['mean_abs_corr_residual']:.4f} | "
            f"{d['mean_r2']:.4f} | {d['median_daily_abs_beta_change']:.4f} |"
        )
    md_lines += [
        "",
        "## OOS Baseline Performance (2005–2025)",
        "| Residual | Signal | Cost (bps) | Ann Mean | Ann Vol | Sharpe | Max DD | Hit Rate | Turnover | Avg Pos |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results_table:
        md_lines.append(
            f"| {r['residual_model']} | {r['signal_model']} | {r['cost_bps']:.0f} | "
            f"{r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | "
            f"{r['max_drawdown']:.4f} | {r['hit_rate']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} |"
        )
    md_lines += [
        "",
        f"Shuffled-return sanity check (IIMA 4F + OU stateful, 5-perm mean): Sharpe = **{shuf_sharpe:.4f}**",
    ]
    (reports_dir / "phase2_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(df_res.to_string(index=False))
    print(f"Shuffled-return sanity Sharpe (5-perm mean): {shuf_sharpe:.4f}")


if __name__ == "__main__":
    main()
