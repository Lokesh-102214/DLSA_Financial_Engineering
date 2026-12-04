"""Generate reproducible Kaggle nbformat=4 notebooks embedding our exact codebase."""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ("configs", "data", "factors", "residuals", "signals", "portfolio", "train", "eval", "scripts")


def _pack_repo_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d in INCLUDE_DIRS:
            dir_path = ROOT / d
            if not dir_path.exists():
                continue
            for f in sorted(dir_path.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix in (".py", ".yaml", ".md"):
                    tf.add(f, arcname=str(f.relative_to(ROOT)).replace("\\", "/"))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_notebook(cells: list[dict], gpu: bool = True, internet: bool = True) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU" if gpu else "CPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4" if gpu else "none",
                "isGpuEnabled": gpu,
                "isInternetEnabled": internet,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "cells": cells,
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": source,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "scripts"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_b64 = _pack_repo_b64()

    bootstrap_cell = f"""import base64, io, os, sys, tarfile
from pathlib import Path

REPO_DIR = Path("/kaggle/working/repo")
REPO_DIR.mkdir(parents=True, exist_ok=True)
REPO_B64 = {repo_b64!r}
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(REPO_B64)), mode="r:gz") as tf:
    tf.extractall(REPO_DIR)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
os.chdir(REPO_DIR)
print("Extracted repo files:", sum(1 for _ in REPO_DIR.rglob("*.py")))
"""

    data_prep_cell = """import json, logging, shutil
from pathlib import Path
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

from data.config import ensure_dirs, load_config
from data.corporate_actions import fetch_corporate_actions_range
from data.http_client import NseHttpClient
from data.nse_bhavcopy import download_bhavcopy_range
from data.nse_masters import download_nse_masters
from data.panel_builder import run_panel_build_from_disk
from factors.iima import download_and_process_iima
from residuals.factor_residuals import (
    compute_residual_diagnostics,
    compute_rolling_ols_residuals,
    compute_rolling_pca_residuals,
)
from residuals.panel_tensors import load_dense_panel

cfg = load_config("configs/data_pipeline.yaml")
cfg["nse"]["fetch_sec_list"] = False
cfg["nse"]["fetch_index_close"] = False
cfg["nse"]["download_workers"] = 8
cfg["nse"]["request_delay_seconds"] = 0.08
ensure_dirs(cfg)

http_fast = NseHttpClient(
    base_url=cfg["nse"]["base_url"],
    request_delay=0.08,
    timeout=25,
    max_retries=5,
)
http_ca = NseHttpClient(
    base_url=cfg["nse"]["base_url"],
    request_delay=0.35,
    timeout=25,
    max_retries=6,
)

_, iima_manifest = download_and_process_iima(cfg, client=http_fast)
print("IIMA:", json.dumps(iima_manifest, indent=2))

download_nse_masters(cfg, client=http_fast)
shards = download_bhavcopy_range(cfg, cfg["sample"]["start_date"], cfg["sample"]["end_date"], client=http_fast)
print(f"Bhavcopy shards: cm={len(shards['cm_shards'])}, fo={len(shards['fo_shards'])}")

ca_df = fetch_corporate_actions_range(cfg, cfg["sample"]["start_date"], cfg["sample"]["end_date"], client=http_ca)
print("Corporate actions:", len(ca_df))

_, _, summary = run_panel_build_from_disk(cfg)
print("Panel summary:", json.dumps(summary, indent=2))

# Precompute dense residuals on Tesla T4 GPU & save compact output bundle in /kaggle/working
proc_dir = Path(cfg["paths"]["processed_dir"])
panel = load_dense_panel(
    proc_dir / "india_equity_panel.parquet",
    proc_dir / "iima_factors_aligned.parquet",
    universe_col="in_top_1000",
    use_winsorised=True,
)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Residual extraction device:", dev, "| shape:", panel.ret_excess.shape)

res_iima = compute_rolling_ols_residuals(panel.ret_excess, panel.is_valid_t, panel.factors, window=60, min_obs=45, device=dev)
res_pca = compute_rolling_pca_residuals(panel.ret_excess, panel.is_valid_t, n_components=5, window=60, min_obs=45, device=dev)

diag_iima = compute_residual_diagnostics(panel.dates, panel.ret_excess, res_iima, panel.universe_mask)
diag_pca = compute_residual_diagnostics(panel.dates, panel.ret_excess, res_pca, panel.universe_mask)
print("Diag IIMA 4F:", diag_iima["mean_abs_corr_raw_excess"], "->", diag_iima["mean_abs_corr_residual"], "R2:", diag_iima["mean_r2"])
print("Diag PCA 5 :", diag_pca["mean_abs_corr_raw_excess"], "->", diag_pca["mean_abs_corr_residual"], "R2:", diag_pca["mean_r2"])

out_root = Path("/kaggle/working")
np.savez_compressed(
    out_root / "dlsa_india_in_top_1000_residuals.npz",
    dates=panel.dates,
    isins=panel.isins,
    universe_mask=panel.universe_mask,
    is_valid_t=panel.is_valid_t,
    is_fno=panel.is_fno,
    ret_excess=panel.ret_excess,
    ret_total=panel.ret_total,
    res_iima_4f=res_iima.residuals,
    valid_iima_4f=res_iima.valid_mask,
    res_pca_5=res_pca.residuals,
    valid_pca_5=res_pca.valid_mask,
)
shutil.copy2(proc_dir / "india_equity_panel.parquet", out_root / "india_equity_panel.parquet")
shutil.copy2(proc_dir / "iima_factors_aligned.parquet", out_root / "iima_factors_aligned.parquet")
(out_root / "prep_summary.json").write_text(
    json.dumps({"panel_summary": summary, "diag_iima_4f": diag_iima, "diag_pca_5": diag_pca}, indent=2)
)
# Clean raw/interim cache so Kaggle output stays compact
shutil.rmtree(REPO_DIR, ignore_errors=True)
print("Data prep outputs ready:", [p.name for p in out_root.iterdir()])
"""

    nb_prep = _make_notebook([_code_cell(bootstrap_cell), _code_cell(data_prep_cell)], gpu=True, internet=True)
    (out_dir / "kaggle_data_prep.ipynb").write_text(json.dumps(nb_prep), encoding="utf-8")

    phase3_cell = """import json, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
print("CUDA available:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

from signals.cnn import CNNSignalModel
from signals.ffn import FFNSignalModel
from signals.fourier import FourierSignalModel
from train.rolling_trainer import FoldTrainConfig, run_rolling_oos_experiment

# Locate mounted dlsa_india_in_top_1000_residuals.npz from attached Kaggle kernel output
npz_hits = list(Path("/kaggle/input").rglob("dlsa_india_in_top_1000_residuals.npz"))
assert npz_hits, f"Could not locate dlsa_india_in_top_1000_residuals.npz under /kaggle/input: {list(Path('/kaggle/input').rglob('*'))[:20]}"
npz_path = npz_hits[0]
print("Loading residual bundle:", npz_path)
data = np.load(npz_path, allow_pickle=False)

dates = data["dates"]
universe_mask = data["universe_mask"]
is_valid_t = data["is_valid_t"]

res_bundles = {
    "iima_4f": (data["res_iima_4f"], data["valid_iima_4f"] & is_valid_t),
    "pca_5": (data["res_pca_5"], data["valid_pca_5"] & is_valid_t),
}

out_dir = Path("/kaggle/working")
all_rows = []
oos_series = {}
t_global = time.monotonic()

for res_name, (residuals, res_valid) in res_bundles.items():
    for train_bps in (0.0, 5.0, 10.0):
        fcfg = FoldTrainConfig(
            lookback=30,
            train_years=4,
            val_fraction=0.20,
            first_oos_year=2005,
            epochs=40,
            patience=8,
            batch_days=128,
            lr=1e-3,
            weight_decay=1e-3,
            cost_bps=float(train_bps),
            use_amp=True,
            seeds=(42, 43, 44),
        )
        model_specs = {
            "fourier_p3": lambda: FourierSignalModel(lookback=30, n_freqs=8),
            "ffn": lambda: FFNSignalModel(lookback=30, hidden_dims=(64, 32), dropout=0.2),
            "cnn": lambda: CNNSignalModel(lookback=30, conv_channels=(16, 32), kernel_size=5, hidden_dim=32, dropout=0.2),
        }
        for sig_name, model_fn in model_specs.items():
            t0 = time.monotonic()
            ckpt_dir = out_dir / "checkpoints" / f"{res_name}_{sig_name}_{int(train_bps)}bps"
            run_out = run_rolling_oos_experiment(
                model_fn=model_fn,
                dates=dates,
                residuals=residuals,
                res_valid=res_valid,
                universe_mask=universe_mask,
                cfg=fcfg,
                checkpoint_dir=ckpt_dir,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            elapsed = time.monotonic() - t0
            for eval_cost_key, rep in run_out["reports_by_cost"].items():
                all_rows.append({
                    "residual_model": res_name,
                    "signal_model": sig_name,
                    "train_cost_bps": train_bps,
                    "eval_cost": eval_cost_key,
                    "ann_mean": rep.ann_mean,
                    "ann_vol": rep.ann_vol,
                    "sharpe": rep.sharpe,
                    "max_drawdown": rep.max_drawdown,
                    "hit_rate": rep.hit_rate,
                    "avg_turnover": rep.avg_daily_turnover,
                    "avg_positions": rep.avg_active_positions,
                    "n_days": rep.n_days,
                    "seed_sharpe_mean": float(np.mean(run_out["seed_sharpes"])),
                    "seed_sharpe_std": float(np.std(run_out["seed_sharpes"])),
                    "runtime_sec": round(elapsed, 1),
                })

            key = f"{res_name}__{sig_name}__train{int(train_bps)}bps"
            oos_series[key] = {
                "dates": [str(pd.Timestamp(d).date()) for d in dates[run_out["oos_start"] : run_out["oos_end"]]],
                "gross_ret": run_out["reports_by_cost"]["0bps"].daily_gross_returns.tolist(),
                "net_ret_5bps": run_out["reports_by_cost"]["5bps"].daily_net_returns.tolist(),
                "net_ret_10bps": run_out["reports_by_cost"]["10bps"].daily_net_returns.tolist(),
                "turnover": run_out["reports_by_cost"]["0bps"].daily_turnover.tolist(),
                "fold_logs": run_out["fold_logs"],
            }
            print(
                f"Done {key:32s} | {elapsed:5.1f}s | "
                f"0bps SR={run_out['reports_by_cost']['0bps'].sharpe:.3f} | "
                f"5bps SR={run_out['reports_by_cost']['5bps'].sharpe:.3f} | "
                f"10bps SR={run_out['reports_by_cost']['10bps'].sharpe:.3f} | "
                f"Turn={run_out['reports_by_cost']['0bps'].avg_daily_turnover:.3f}"
            )

(out_dir / "phase3_results.json").write_text(json.dumps({"results": all_rows, "series": oos_series}, indent=2))
df = pd.DataFrame(all_rows)
df.to_csv(out_dir / "phase3_results.csv", index=False)

md = [
    "# Phase 3 Kaggle T4 Results (in_top_1000, OOS 2005-2025)",
    "",
    "| Residual | Signal | Train Cost | Eval Cost | Ann Mean | Ann Vol | Sharpe | Max DD | Hit Rate | Turnover | Avg Pos | Seed SR (mean+/-std) |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in all_rows:
    md.append(
        f"| {r['residual_model']} | {r['signal_model']} | {r['train_cost_bps']:.0f}bps | {r['eval_cost']} | "
        f"{r['ann_mean']:.4f} | {r['ann_vol']:.4f} | {r['sharpe']:.4f} | {r['max_drawdown']:.4f} | "
        f"{r['hit_rate']:.4f} | {r['avg_turnover']:.4f} | {r['avg_positions']:.1f} | "
        f"{r['seed_sharpe_mean']:.3f}+/-{r['seed_sharpe_std']:.3f} |"
    )
(out_dir / "phase3_summary.md").write_text("\\n".join(md))
print(f"Total Phase 3 runtime: {time.monotonic() - t_global:.1f}s")
"""

    nb_p3 = _make_notebook([_code_cell(bootstrap_cell), _code_cell(phase3_cell)], gpu=True, internet=False)
    (out_dir / "kaggle_phase3.ipynb").write_text(json.dumps(nb_p3), encoding="utf-8")

    phase5_6_cell = """import subprocess, sys
subprocess.check_call([sys.executable, "-m", "scripts.run_phase5_evaluation"])
subprocess.check_call([sys.executable, "-m", "scripts.run_phase6_ablations", "--run-neural-ablations", "--device", "cuda"])
"""
    nb_p56 = _make_notebook([_code_cell(bootstrap_cell), _code_cell(phase5_6_cell)], gpu=True, internet=False)
    (out_dir / "kaggle_phase5_6.ipynb").write_text(json.dumps(nb_p56), encoding="utf-8")
    print(f"Generated notebooks in {out_dir}")


if __name__ == "__main__":
    main()
