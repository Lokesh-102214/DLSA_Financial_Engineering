"""Phase 5 runner: unified evaluation tables, Newey-West alpha, subperiods, bootstrap CIs, and India variants."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data.config import load_config
from eval.phase5 import (
    block_bootstrap_sharpe_diff,
    compute_factor_alpha,
    compute_india_cost_bps,
    compute_performance_summary,
    compute_rolling_sharpe,
    compute_subperiod_metrics,
    compute_vol_regime_metrics,
    evaluate_india_variants,
    evaluate_liquidity_buckets,
)
from eval.plots import (
    plot_cumulative_wealth,
    plot_india_variants,
    plot_rolling_sharpe,
    plot_subperiod_sharpes,
)
from portfolio.core import backtest_signals
from residuals.factor_residuals import extract_pca_factor_returns
from residuals.panel_tensors import load_dense_panel
from signals.fourier import train_fourier_window
from signals.ou import compute_ou_signals

logger = logging.getLogger(__name__)


def _rolling_fourier_stock_signals(
    dates: np.ndarray,
    cum_paths: np.ndarray,
    path_valid: np.ndarray,
    residuals: np.ndarray,
    universe_mask: np.ndarray,
    first_oos_year: int = 2005,
    train_years: int = 4,
    cost_bps: float = 0.0,
    seeds: tuple[int, ...] = (42,),
    epochs: int = 50,
    n_freqs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Train FourierSignalModel on trailing 4y windows and return stitched OOS stock-level signals."""
    years = pd.to_datetime(dates).year
    T, N = residuals.shape
    oos_sig = np.zeros((T, N), dtype=np.float32)
    oos_mask = np.zeros((T, N), dtype=bool)
    oos_years = sorted(int(y) for y in np.unique(years) if y >= first_oos_year)

    import torch

    for yr in oos_years:
        tr_idx = np.where((years >= yr - train_years) & (years < yr))[0]
        te_idx = np.where(years == yr)[0]
        if len(tr_idx) < 200 or len(te_idx) == 0:
            continue
        usable_tr = tr_idx[:-1]
        tr_s, tr_e = int(usable_tr[0]), int(usable_tr[-1]) + 1
        te_s, te_e = int(te_idx[0]), int(te_idx[-1]) + 1

        p_tr = np.asarray(cum_paths[tr_s:tr_e], dtype=np.float32)
        v_tr = np.asarray(path_valid[tr_s:tr_e], dtype=bool) & universe_mask[tr_s:tr_e]
        r_tr = np.asarray(residuals[tr_s + 1 : tr_e + 1], dtype=np.float32)

        p_te = np.asarray(cum_paths[te_s:te_e], dtype=np.float32)
        v_te = np.asarray(path_valid[te_s:te_e], dtype=bool) & universe_mask[te_s:te_e]

        seed_preds = []
        for s in seeds:
            model = train_fourier_window(
                paths_train=p_tr,
                valid_train=v_tr,
                fwd_ret_train=r_tr,
                n_freqs=n_freqs,
                epochs=epochs,
                cost_bps=cost_bps,
                seed=s,
                device="cpu",
            )
            with torch.no_grad():
                p_te_t = torch.from_numpy(np.ascontiguousarray(p_te, dtype=np.float32))
                v_te_t = torch.from_numpy(np.ascontiguousarray(v_te, dtype=bool))
                sig = model(p_te_t, v_te_t).numpy()
            l1 = np.abs(sig).sum(axis=1, keepdims=True)
            sig_norm = np.where(l1 > 1e-8, sig / np.maximum(l1, 1e-8), 0.0).astype(np.float32)
            seed_preds.append(sig_norm)

        oos_sig[te_s:te_e] = np.mean(seed_preds, axis=0)
        oos_mask[te_s:te_e] = v_te

    return oos_sig, oos_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 evaluation tables, alpha, bootstrap, and India variants")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--universe", type=str, default="in_top_1000")
    parser.add_argument("--first-oos-year", type=int, default=2005)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    proc_dir = Path(cfg["paths"]["processed_dir"])
    rep_dir = Path(args.reports_dir)
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cost_schedule = compute_india_cost_bps(cfg.get("india_cost_schedule", {}))
    logger.info(
        "India realistic cost schedule (one-way bps): delivery=%.2f, futures=%.2f, blended_ls=%.2f",
        cost_schedule.delivery_one_way_bps,
        cost_schedule.futures_one_way_bps,
        cost_schedule.blended_ls_one_way_bps,
    )

    panel = load_dense_panel(
        panel_path=proc_dir / "india_equity_panel.parquet",
        factors_path=proc_dir / "iima_factors_aligned.parquet",
        universe_col=args.universe,
        use_winsorised=True,
    )

    years = pd.to_datetime(panel.dates).year
    oos_idx = np.where(years >= args.first_oos_year)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])
    oos_dates = panel.dates[oos_start:oos_end]
    n_oos = len(oos_dates)
    logger.info("OOS window: %s to %s (%d days)", str(oos_dates[0])[:10], str(oos_dates[-1])[:10], n_oos)

    # Extract / load strictly OOS PCA-5 factor return series for alpha regressions
    pca_fac_cache = rep_dir / "pca5_oos_factors.npy"
    if pca_fac_cache.exists():
        pca_factors_all = np.load(pca_fac_cache)
    else:
        logger.info("Extracting OOS PCA-5 factor returns for alpha regressions ...")
        pca_factors_all = extract_pca_factor_returns(
            panel.ret_excess, panel.is_valid_t, n_components=5, window=60, min_obs=45, device="cpu"
        )
        np.save(pca_fac_cache, pca_factors_all)

    # Forward returns shifted by 1 day: portfolio formed at close t earns return t->t+1
    iima_factors_oos = panel.factors[oos_start + 1 : oos_end + 1]
    pca_factors_oos = pca_factors_all[oos_start + 1 : oos_end + 1]
    mkt_ret_oos = panel.factors[oos_start + 1 : oos_end + 1, 0]

    # Equal-weight universe benchmark on day t+1 (using universe_mask at day t)
    u_oos = panel.universe_mask[oos_start:oos_end]
    r_tot_fwd = np.nan_to_num(panel.ret_total[oos_start + 1 : oos_end + 1], nan=0.0)
    r_ex_fwd = np.nan_to_num(panel.ret_excess[oos_start + 1 : oos_end + 1], nan=0.0)
    u_cnt = np.maximum(u_oos.sum(axis=1), 1)
    ew_bench_oos = np.where(u_oos, r_tot_fwd, 0.0).sum(axis=1) / u_cnt

    # 1. Collect daily OOS series across Phases 2, 3, and 4
    # Key: (res_model, sig_model, train_cost_label) -> dict of arrays
    series_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    stock_signals_store: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for res_name in ("iima_4f", "pca_5"):
        bdir = proc_dir / "tensors" / f"{args.universe}_{res_name}"
        cum_paths = np.load(bdir / "cum_paths.npy", mmap_mode="r")
        path_valid = np.load(bdir / "path_valid.npy", mmap_mode="r")
        residuals = np.load(bdir / "residuals.npy", mmap_mode="r")
        is_fno = np.load(bdir / "is_fno.npy", mmap_mode="r")
        med_adv = np.load(bdir / "med_traded_val_lag1.npy", mmap_mode="r")

        p_oos = np.asarray(cum_paths[oos_start:oos_end], dtype=np.float32)
        pv_oos = np.asarray(path_valid[oos_start:oos_end], dtype=bool)
        r_fwd_oos = np.asarray(residuals[oos_start + 1 : oos_end + 1], dtype=np.float32)
        fno_oos = np.asarray(is_fno[oos_start:oos_end], dtype=bool)
        adv_oos = np.asarray(med_adv[oos_start:oos_end], dtype=np.float32)

        # Phase 2 OU baselines on full span (stateful needs continuity before oos_start)
        for mode_key, sig_name in [("stateful_threshold", "ou_stateful_threshold"), ("linear", "ou_linear")]:
            logger.info("Computing Phase 2 stock signals: %s | %s", res_name, sig_name)
            raw_ou, _ = compute_ou_signals(
                np.asarray(cum_paths, dtype=np.float32),
                np.asarray(path_valid, dtype=bool),
                mode=mode_key,
                device="cpu",
            )
            sig_oos = raw_ou[oos_start:oos_end]
            stock_signals_store[(res_name, sig_name)] = (sig_oos, pv_oos, r_fwd_oos)
            entry = {"dates": oos_dates}
            for bps in (0, 5, 10):
                rep = backtest_signals(sig_oos, pv_oos, r_fwd_oos, cost_bps=float(bps))
                entry[f"net_ret_{bps}bps"] = rep.daily_net_returns
                entry["gross_ret"] = rep.daily_gross_returns
                entry["turnover"] = rep.daily_turnover
            series_store[(res_name, sig_name, "0bps")] = entry

        # Phase 2 Fourier OOS (trained at 0 bps) and Phase 3 Fourier P3 (trained at 5 bps, 3 seeds)
        for sig_name, tr_bps, seeds in [
            ("fourier_oos", 0.0, (42,)),
            ("fourier_p3_cpu", 5.0, (42, 43, 44)),
        ]:
            logger.info("Computing Fourier stock signals: %s | %s", res_name, sig_name)
            f_sig, f_mask = _rolling_fourier_stock_signals(
                panel.dates,
                cum_paths,
                path_valid,
                residuals,
                panel.universe_mask,
                first_oos_year=args.first_oos_year,
                cost_bps=tr_bps,
                seeds=seeds,
            )
            f_sig_oos = f_sig[oos_start:oos_end]
            f_mask_oos = f_mask[oos_start:oos_end]
            stock_signals_store[(res_name, sig_name)] = (f_sig_oos, f_mask_oos, r_fwd_oos)
            if sig_name == "fourier_oos":
                entry = {"dates": oos_dates}
                for bps in (0, 5, 10):
                    rep = backtest_signals(f_sig_oos, f_mask_oos, r_fwd_oos, cost_bps=float(bps))
                    entry[f"net_ret_{bps}bps"] = rep.daily_net_returns
                    entry["gross_ret"] = rep.daily_gross_returns
                    entry["turnover"] = rep.daily_turnover
                series_store[(res_name, "fourier_oos", "0bps")] = entry

        # Save panel metadata per residual model for India variants
        stock_signals_store[(res_name, "_meta")] = (fno_oos, adv_oos, r_tot_fwd)

    # Load Phase 3 & Phase 4 saved OOS daily return series
    p3_json = json.loads((rep_dir / "phase3_results.json").read_text(encoding="utf-8"))
    for key, val in p3_json.get("series", {}).items():
        res_name, sig_name, tr_lbl = key.split("__")
        tr_bps = tr_lbl.replace("train", "")
        r0 = np.asarray(val["net_ret_0bps"], dtype=np.float64)
        to = np.asarray(val["turnover"], dtype=np.float64)
        series_store[(res_name, sig_name, tr_bps)] = {
            "dates": pd.to_datetime(val["dates"]).to_numpy(),
            "net_ret_0bps": r0,
            "net_ret_5bps": np.asarray(val["net_ret_5bps"], dtype=np.float64),
            "net_ret_10bps": np.asarray(val["net_ret_10bps"], dtype=np.float64),
            "gross_ret": r0,
            "turnover": to,
        }

    p4_json = json.loads((rep_dir / "phase4_results.json").read_text(encoding="utf-8"))
    for key, val in p4_json.get("series", {}).items():
        res_name, sig_name, tr_lbl = key.split("__")
        tr_bps = tr_lbl.replace("train", "")
        r0 = np.asarray(val["net_ret_0bps"], dtype=np.float64)
        to = np.asarray(val["turnover"], dtype=np.float64)
        series_store[(res_name, sig_name, tr_bps)] = {
            "dates": pd.to_datetime(val["dates"]).to_numpy(),
            "net_ret_0bps": r0,
            "net_ret_5bps": np.asarray(val["net_ret_5bps"], dtype=np.float64),
            "net_ret_10bps": np.asarray(val["net_ret_10bps"], dtype=np.float64),
            "gross_ret": r0,
            "turnover": to,
        }

    # 2. Realistic India Cost Schedule across all 7 models (matched training cost where applicable)
    logger.info("Evaluating realistic India cost schedule across all models ...")
    model_order = [
        ("ou_stateful_threshold", "0bps"),
        ("ou_linear", "0bps"),
        ("fourier_oos", "0bps"),
        ("fourier_p3", "5bps"),
        ("cnn", "5bps"),
        ("ffn", "5bps"),
        ("cnn_transformer", "5bps"),
    ]
    real_cost_rows = []
    alpha_rows = []
    sub_rows = []
    vol_rows = []
    rolling_rows = []

    for res_name in ("iima_4f", "pca_5"):
        for sig_name, tr_bps in model_order:
            sdata = series_store[(res_name, sig_name, tr_bps)]
            gross = sdata["gross_ret"]
            to = sdata["turnover"]
            r5 = sdata["net_ret_5bps"]

            # Realistic cost regimes applied to exact daily turnover
            for cost_label, bps_val in [
                ("0bps", 0.0),
                ("5bps", 5.0),
                ("10bps", 10.0),
                ("india_futures_only", cost_schedule.futures_one_way_bps),
                ("india_blended_ls", cost_schedule.blended_ls_one_way_bps),
                ("india_delivery_only", cost_schedule.delivery_one_way_bps),
            ]:
                net_c = gross - (bps_val / 10_000.0) * to
                summ = compute_performance_summary(net_c, to)
                real_cost_rows.append({
                    "residual_model": res_name,
                    "signal_model": sig_name,
                    "train_cost": tr_bps,
                    "cost_regime": cost_label,
                    "cost_bps": round(bps_val, 3),
                    **summ,
                })

            # Factor-adjusted alpha regressions (at 0 bps and 5 bps)
            for eval_lbl, r_eval in [("0bps", gross), ("5bps", r5)]:
                a_iima = compute_factor_alpha(
                    r_eval, iima_factors_oos, ["rm_rf", "smb", "hml", "wml"], nw_lags=5
                )
                alpha_rows.append({
                    "residual_model": res_name,
                    "signal_model": sig_name,
                    "eval_cost": eval_lbl,
                    "factor_benchmark": "IIMA_4F",
                    "alpha_ann": a_iima.alpha_ann,
                    "t_stat_nw": a_iima.t_stat_nw,
                    "p_value": a_iima.p_value,
                    "r2": a_iima.r2,
                    "beta_mkt": a_iima.betas["rm_rf"],
                })
                a_pca = compute_factor_alpha(
                    r_eval, pca_factors_oos, [f"pc{k}" for k in range(1, 6)], nw_lags=5
                )
                alpha_rows.append({
                    "residual_model": res_name,
                    "signal_model": sig_name,
                    "eval_cost": eval_lbl,
                    "factor_benchmark": "PCA_5",
                    "alpha_ann": a_pca.alpha_ann,
                    "t_stat_nw": a_pca.t_stat_nw,
                    "p_value": a_pca.p_value,
                    "r2": a_pca.r2,
                    "beta_mkt": np.nan,
                })

            # Subperiods & volatility regimes (at 5 bps)
            for row in compute_subperiod_metrics(sdata["dates"], r5):
                sub_rows.append({"residual_model": res_name, "signal_model": sig_name, **row})
            for row in compute_vol_regime_metrics(r5, mkt_ret_oos):
                vol_rows.append({"residual_model": res_name, "signal_model": sig_name, **row})

            rs = compute_rolling_sharpe(r5, window=252)
            rs_fin = rs[np.isfinite(rs)]
            rolling_rows.append({
                "residual_model": res_name,
                "signal_model": sig_name,
                "rolling_252d_mean": float(np.mean(rs_fin)),
                "rolling_252d_median": float(np.median(rs_fin)),
                "rolling_252d_min": float(np.min(rs_fin)),
                "rolling_252d_max": float(np.max(rs_fin)),
                "pct_positive_1y_windows": float(np.mean(rs_fin > 0.0)),
            })

    # 3. Block-bootstrap Sharpe differences: CNN+Transformer vs every baseline at matched costs
    logger.info("Running circular block-bootstrap significance tests (n_boot=%d) ...", args.n_boot)
    boot_rows = []
    for res_name in ("iima_4f", "pca_5"):
        for eval_bps, p34_train_lbl in [("0bps", "0bps"), ("5bps", "5bps"), ("10bps", "10bps")]:
            ret_key = f"net_ret_{eval_bps}"
            ret_ct = series_store[(res_name, "cnn_transformer", p34_train_lbl)][ret_key]
            for base_sig, base_tr in [
                ("ou_stateful_threshold", "0bps"),
                ("ou_linear", "0bps"),
                ("fourier_oos", "0bps"),
                ("fourier_p3", p34_train_lbl),
                ("cnn", p34_train_lbl),
                ("ffn", p34_train_lbl),
            ]:
                ret_b = series_store[(res_name, base_sig, base_tr)][ret_key]
                res_boot = block_bootstrap_sharpe_diff(
                    ret_ct, ret_b, block_size=args.block_size, n_boot=args.n_boot, seed=42
                )
                boot_rows.append({
                    "residual_model": res_name,
                    "eval_cost": eval_bps,
                    "model_a": "cnn_transformer",
                    "model_b": base_sig,
                    "sharpe_a": res_boot.sharpe_a,
                    "sharpe_b": res_boot.sharpe_b,
                    "sharpe_diff": res_boot.sharpe_diff,
                    "ci_95_low": res_boot.ci_low,
                    "ci_95_high": res_boot.ci_high,
                    "p_value": res_boot.p_value,
                })

    # 4. Stock-level India Realism Variants & Liquidity Buckets (on OU & Fourier models)
    logger.info("Evaluating stock-level India variants (F&O-restricted, Long-only, Capacity caps, Liquidity buckets) ...")
    var_rows = []
    liq_rows = []
    for res_name in ("iima_4f", "pca_5"):
        fno_oos, adv_oos, _ = stock_signals_store[(res_name, "_meta")]
        for sig_name in ("ou_stateful_threshold", "ou_linear", "fourier_oos", "fourier_p3_cpu"):
            sig_oos, mask_oos, r_fwd_oos = stock_signals_store[(res_name, sig_name)]
            # Residual-PnL India variants
            for r in evaluate_india_variants(
                sig_oos, mask_oos, r_fwd_oos, fno_oos, adv_oos, ew_bench_oos, cost_schedule, cost_bps=5.0
            ):
                var_rows.append({"residual_model": res_name, "signal_model": sig_name, **r})
            # Liquidity buckets (Top 1-300, 301-500, 501-1000)
            for r in evaluate_liquidity_buckets(sig_oos, mask_oos, r_fwd_oos, adv_oos, cost_bps=5.0):
                liq_rows.append({"residual_model": res_name, "signal_model": sig_name, **r})

    # Save CSV tables
    df_real = pd.DataFrame(real_cost_rows)
    df_alpha = pd.DataFrame(alpha_rows)
    df_sub = pd.DataFrame(sub_rows)
    df_vol = pd.DataFrame(vol_rows)
    df_roll = pd.DataFrame(rolling_rows)
    df_boot = pd.DataFrame(boot_rows)
    df_var = pd.DataFrame(var_rows)
    df_liq = pd.DataFrame(liq_rows)

    df_real.to_csv(rep_dir / "phase5_realistic_costs.csv", index=False)
    df_alpha.to_csv(rep_dir / "phase5_alpha_table.csv", index=False)
    df_sub.to_csv(rep_dir / "phase5_subperiods.csv", index=False)
    df_vol.to_csv(rep_dir / "phase5_vol_regimes.csv", index=False)
    df_roll.to_csv(rep_dir / "phase5_rolling_sharpe.csv", index=False)
    df_boot.to_csv(rep_dir / "phase5_bootstrap.csv", index=False)
    df_var.to_csv(rep_dir / "phase5_india_variants.csv", index=False)
    df_liq.to_csv(rep_dir / "phase5_liquidity_buckets.csv", index=False)

    # Generate plots (using iima_4f 5 bps series across key models)
    plot_models = [
        ("OU Stateful (P2)", "ou_stateful_threshold", "0bps"),
        ("Fourier P3 (P3)", "fourier_p3", "5bps"),
        ("CNN (P3)", "cnn", "5bps"),
        ("FFN (P3)", "ffn", "5bps"),
        ("CNN+Transformer (P4)", "cnn_transformer", "5bps"),
    ]
    wealth_map_iima = {
        lbl: (series_store[("iima_4f", s, tr)]["dates"], series_store[("iima_4f", s, tr)]["net_ret_5bps"])
        for lbl, s, tr in plot_models
    }
    wealth_map_pca = {
        lbl: (series_store[("pca_5", s, tr)]["dates"], series_store[("pca_5", s, tr)]["net_ret_5bps"])
        for lbl, s, tr in plot_models
    }
    plot_cumulative_wealth(wealth_map_iima, fig_dir / "phase5_wealth_iima4f_5bps.png", "IIMA 4F: Cumulative Net Wealth (5 bps, 2005-2025)")
    plot_cumulative_wealth(wealth_map_pca, fig_dir / "phase5_wealth_pca5_5bps.png", "PCA 5: Cumulative Net Wealth (5 bps, 2005-2025)")
    plot_rolling_sharpe(wealth_map_iima, fig_dir / "phase5_rolling_sharpe_iima4f_5bps.png", title="IIMA 4F: Rolling 1-Year Sharpe (5 bps)")

    sub_plot_df = df_sub[(df_sub["residual_model"] == "iima_4f") & (df_sub["signal_model"].isin(["ou_stateful_threshold", "fourier_p3", "ffn", "cnn_transformer"]))].copy()
    sub_plot_df["model"] = sub_plot_df["signal_model"]
    plot_subperiod_sharpes(sub_plot_df, fig_dir / "phase5_subperiods_iima4f_5bps.png")

    var_plot_df = df_var[(df_var["residual_model"] == "iima_4f") & (df_var["variant"].isin(["idealised_ls", "fno_restricted_ls", "cap_50cr_5pct_adv", "cap_250cr_5pct_adv", "long_only_vs_benchmark"]))].copy()
    var_plot_df["model"] = var_plot_df["signal_model"]
    plot_india_variants(var_plot_df, fig_dir / "phase5_india_variants_iima4f_5bps.png")

    # Build Markdown summary
    md = [
        "# Phase 5 Evaluation: Alpha Regressions, Significance & India Realism (`in_top_1000`, 2005-2025)",
        "",
        f"- **India Realistic Cost Schedule (`configs/data_pipeline.yaml`):** Delivery equity = `{cost_schedule.delivery_one_way_bps:.2f} bps`, Single-stock futures = `{cost_schedule.futures_one_way_bps:.2f} bps`, Blended L/S (50% cash long + 50% futures short) = `{cost_schedule.blended_ls_one_way_bps:.2f} bps` one-way.",
        "",
        "## 1. Replication Scorecard & Realistic India Costs (5 bps vs Blended India Cost)",
        "| Residual | Model | Sharpe (0bps) | Sharpe (5bps) | Sharpe (Blended ~7.5bps) | Sharpe (10bps) | Rolling 1Y Mean SR | % Positive 1Y |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res_name in ("iima_4f", "pca_5"):
        for sig_name, tr_bps in model_order:
            sub = df_real[(df_real["residual_model"] == res_name) & (df_real["signal_model"] == sig_name)]
            sr0 = float(sub[sub["cost_regime"] == "0bps"]["sharpe"].iloc[0])
            sr5 = float(sub[sub["cost_regime"] == "5bps"]["sharpe"].iloc[0])
            srb = float(sub[sub["cost_regime"] == "india_blended_ls"]["sharpe"].iloc[0])
            sr10 = float(sub[sub["cost_regime"] == "10bps"]["sharpe"].iloc[0])
            rrow = df_roll[(df_roll["residual_model"] == res_name) & (df_roll["signal_model"] == sig_name)].iloc[0]
            md.append(
                f"| {res_name} | {sig_name} (tr {tr_bps}) | {sr0:.4f} | {sr5:.4f} | {srb:.4f} | {sr10:.4f} | {rrow['rolling_252d_mean']:.3f} | {rrow['pct_positive_1y_windows']*100:.1f}% |"
            )

    md.extend([
        "",
        "## 2. Factor-Adjusted Alpha (5 bps Net, Newey-West 5-Lag HAC)",
        "| Residual | Model | Benchmark | Ann Alpha (%) | NW t-stat | R^2 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for _, r in df_alpha[df_alpha["eval_cost"] == "5bps"].iterrows():
        md.append(
            f"| {r['residual_model']} | {r['signal_model']} | {r['factor_benchmark']} | {r['alpha_ann']*100:.2f}% | {r['t_stat_nw']:.2f} | {r['r2']:.4f} |"
        )

    md.extend([
        "",
        "## 3. Block-Bootstrap Significance (`CNN+Transformer` vs Baselines, 5 bps)",
        "| Residual | Baseline | Sharpe (CNN+T) | Sharpe (Base) | Diff | 95% CI | p-value |",
        "|---|---|---:|---:|---:|---|---:|",
    ])
    for _, r in df_boot[df_boot["eval_cost"] == "5bps"].iterrows():
        md.append(
            f"| {r['residual_model']} | {r['model_b']} | {r['sharpe_a']:.4f} | {r['sharpe_b']:.4f} | {r['sharpe_diff']:+.4f} | [{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}] | {r['p_value']:.4f} |"
        )

    md.extend([
        "",
        "## 4. India Realism Variants (5 bps, Stock-Level Signals)",
        "| Residual | Model | Variant | Ann Mean | Ann Vol | Sharpe / IR | Turnover | Avg Pos |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_var[df_var["signal_model"].isin(["ou_stateful_threshold", "fourier_p3_cpu"])].iterrows():
        md.append(
            f"| {r['residual_model']} | {r['signal_model']} | {r['variant']} | {r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} |"
        )

    (rep_dir / "phase5_summary.md").write_text("\n".join(md), encoding="utf-8")
    (rep_dir / "phase5_results.json").write_text(
        json.dumps(
            {
                "cost_schedule": cost_schedule.__dict__,
                "realistic_costs": real_cost_rows,
                "alpha": alpha_rows,
                "subperiods": sub_rows,
                "vol_regimes": vol_rows,
                "rolling_sharpe": rolling_rows,
                "bootstrap": boot_rows,
                "india_variants": var_rows,
                "liquidity_buckets": liq_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Phase 5 complete! Summary written to %s", rep_dir / "phase5_summary.md")


if __name__ == "__main__":
    main()
