"""Phase 3 runner: rolling 4y-train/val/1y-test FFN, CNN, and cost-aware Fourier on GPU/CPU."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data.config import load_config
from residuals.factor_residuals import compute_rolling_ols_residuals, compute_rolling_pca_residuals
from residuals.panel_tensors import load_dense_panel
from signals.cnn import CNNSignalModel
from signals.ffn import FFNSignalModel
from signals.fourier import FourierSignalModel
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment

logger = logging.getLogger(__name__)


def _report_to_dict(res_model: str, sig_model: str, train_bps: float, eval_bps: str, rep, seed_sharpes: list[float]) -> dict:
    return {
        "residual_model": res_model,
        "signal_model": sig_model,
        "train_cost_bps": train_bps,
        "eval_cost": eval_bps,
        "ann_mean": rep.ann_mean,
        "ann_vol": rep.ann_vol,
        "sharpe": rep.sharpe,
        "max_drawdown": rep.max_drawdown,
        "hit_rate": rep.hit_rate,
        "avg_turnover": rep.avg_daily_turnover,
        "avg_positions": rep.avg_active_positions,
        "n_days": rep.n_days,
        "seed_sharpe_mean": float(np.mean(seed_sharpes)),
        "seed_sharpe_std": float(np.std(seed_sharpes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 FFN & CNN rolling experiments")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--universe", type=str, default="in_top_1000")
    parser.add_argument("--residual-models", nargs="+", default=["iima_4f", "pca_5"])
    parser.add_argument("--train-costs", nargs="+", type=float, default=[0.0, 5.0])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--first-oos-year", type=int, default=2005)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="reports")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors_root = proc_dir / "tensors"

    panel = load_dense_panel(
        panel_path=proc_dir / "india_equity_panel.parquet",
        factors_path=proc_dir / "iima_factors_aligned.parquet",
        universe_col=args.universe,
        use_winsorised=True,
    )

    all_rows: list[dict] = []
    oos_series: dict[str, dict] = {}

    for res_name in args.residual_models:
        bundle_dir = tensors_root / f"{args.universe}_{res_name}"
        if (bundle_dir / "cum_paths.npy").exists() and (bundle_dir / "residuals.npy").exists():
            logger.info("Loading precomputed memmap bundle from %s", bundle_dir)
            residuals = np.load(bundle_dir / "residuals.npy", mmap_mode="r")
            cum_paths_mm = np.load(bundle_dir / "cum_paths.npy", mmap_mode="r")
            path_valid_mm = np.load(bundle_dir / "path_valid.npy", mmap_mode="r")
            res_valid = np.isfinite(residuals) & panel.is_valid_t
        else:
            logger.info("Computing %s residuals...", res_name)
            if res_name == "iima_4f":
                res = compute_rolling_ols_residuals(panel.ret_excess, panel.is_valid_t, panel.factors, window=60, min_obs=45, device=args.device)
            elif res_name.startswith("pca_"):
                k = int(res_name.split("_")[1])
                res = compute_rolling_pca_residuals(panel.ret_excess, panel.is_valid_t, n_components=k, window=60, min_obs=45, device=args.device)
            else:
                raise ValueError(f"Unsupported residual model: {res_name}")
            residuals = res.residuals
            res_valid = res.valid_mask
            cum_paths_mm = None
            path_valid_mm = None

        for train_bps in args.train_costs:
            fcfg = FoldTrainConfig(
                lookback=30,
                train_years=4,
                val_fraction=0.20,
                first_oos_year=args.first_oos_year,
                epochs=args.epochs,
                patience=args.patience,
                batch_days=128,
                lr=1e-3,
                weight_decay=1e-3,
                cost_bps=float(train_bps),
                seeds=tuple(args.seeds),
            )

            model_specs = {
                "fourier_p3": lambda: FourierSignalModel(lookback=30, n_freqs=8),
                "ffn": lambda: FFNSignalModel(lookback=30, hidden_dims=(64, 32), dropout=0.2),
                "cnn": lambda: CNNSignalModel(lookback=30, conv_channels=(16, 32), kernel_size=5, hidden_dim=32, dropout=0.2),
            }

            for sig_name, model_fn in model_specs.items():
                ckpt_dir = out_dir / "checkpoints" / f"{args.universe}_{res_name}_{sig_name}_{int(train_bps)}bps"
                logger.info("Training %s | %s | train_cost=%sbps ...", res_name, sig_name, train_bps)
                run_out = run_rolling_oos_experiment(
                    model_fn=model_fn,
                    dates=panel.dates,
                    residuals=residuals,
                    res_valid=res_valid,
                    universe_mask=panel.universe_mask,
                    cfg=fcfg,
                    cum_paths_memmap=cum_paths_mm,
                    path_valid_memmap=path_valid_mm,
                    checkpoint_dir=ckpt_dir,
                    device=args.device,
                )

                for eval_cost_key, rep in run_out["reports_by_cost"].items():
                    all_rows.append(_report_to_dict(res_name, sig_name, train_bps, eval_cost_key, rep, run_out["seed_sharpes"]))

                key = f"{res_name}__{sig_name}__train{int(train_bps)}bps"
                oos_series[key] = {
                    "dates": [str(pd.Timestamp(d).date()) for d in panel.dates[run_out["oos_start"] : run_out["oos_end"]]],
                    "net_ret_5bps": run_out["reports_by_cost"]["5bps"].daily_net_returns.tolist(),
                    "gross_ret": run_out["reports_by_cost"]["0bps"].daily_gross_returns.tolist(),
                    "turnover": run_out["reports_by_cost"]["0bps"].daily_turnover.tolist(),
                    "fold_logs": run_out["fold_logs"],
                }

    (out_dir / "phase3_results.json").write_text(json.dumps({"results": all_rows, "series": oos_series}, indent=2), encoding="utf-8")
    df_out = pd.DataFrame(all_rows)
    md = [
        f"# Phase 3 Results ({args.universe})",
        "",
        "| Residual | Signal | Train Cost | Eval Cost | Ann Mean | Ann Vol | Sharpe | Max DD | Hit Rate | Turnover | Avg Pos | Seed SR (mean±std) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"| {r['residual_model']} | {r['signal_model']} | {r['train_cost_bps']:.0f}bps | {r['eval_cost']} | "
            f"{r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | {r['max_drawdown']:.4f} | "
            f"{r['hit_rate']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} | "
            f"{r['seed_sharpe_mean']:.3f}±{r['seed_sharpe_std']:.3f} |"
        )
    (out_dir / "phase3_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
