"""Rolling 4y-train / val / 1y-test protocol with AMP, early stopping, and multi-seed ensembling."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from portfolio.core import (
    BacktestReport,
    backtest_signals,
    compute_portfolio_loss,
    compute_portfolio_returns_torch,
    normalise_weights,
)
from residuals.factor_residuals import build_cumulative_paths_slice

logger = logging.getLogger(__name__)


@dataclass
class FoldTrainConfig:
    """Hyperparameters and training protocol settings for Phase 3 rolling folds."""

    lookback: int = 30
    train_years: int = 4
    val_fraction: float = 0.20
    first_oos_year: int = 2005
    epochs: int = 40
    patience: int = 8
    batch_days: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    cost_bps: float = 5.0
    loss_type: str = "sharpe"
    turnover_lambda: float = 0.0
    dollar_neutral: bool = False
    use_amp: bool = True
    seeds: tuple[int, ...] = (42, 43, 44)


def _eval_window_sharpe(
    model: nn.Module,
    paths: np.ndarray,
    valid: np.ndarray,
    fwd_ret: np.ndarray,
    cost_bps: float,
    dollar_neutral: bool,
    device: torch.device,
    batch_days: int = 128,
) -> tuple[float, np.ndarray]:
    """Run inference over consecutive days, returning net Sharpe and raw signals."""
    model.eval()
    T_w, N = paths.shape[:2]
    sig_out = np.zeros((T_w, N), dtype=np.float32)
    w_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, T_w, batch_days):
            end = min(start + batch_days, T_w)
            p_b = torch.from_numpy(np.ascontiguousarray(paths[start:end], dtype=np.float32)).to(device)
            v_b = torch.from_numpy(np.ascontiguousarray(valid[start:end], dtype=bool)).to(device)
            raw = model(p_b, v_b)
            w = normalise_weights(raw, v_b, dollar_neutral=dollar_neutral)
            sig_out[start:end] = raw.float().cpu().numpy()
            w_chunks.append(w.float().cpu())

        w_all = torch.cat(w_chunks, dim=0)
        r_all = torch.from_numpy(np.ascontiguousarray(fwd_ret, dtype=np.float32))
        _, net_ret, _ = compute_portfolio_returns_torch(w_all, r_all, cost_bps=cost_bps)
        active = torch.from_numpy(valid.any(axis=1))
        net_act = net_ret[active]
        if len(net_act) < 5:
            return 0.0, sig_out
        std = float(net_act.std(unbiased=False).item())
        sharpe = float((net_act.mean().item() / max(std, 1e-8)) * np.sqrt(252.0))
        return sharpe, sig_out


def train_single_fold(
    model_fn: Callable[[], nn.Module],
    paths_tr: np.ndarray,
    valid_tr: np.ndarray,
    fwd_ret_tr: np.ndarray,
    paths_val: np.ndarray,
    valid_val: np.ndarray,
    fwd_ret_val: np.ndarray,
    cfg: FoldTrainConfig,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, float]:
    """Train one model instance on trailing train slice with early stopping on val Sharpe."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model_fn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=amp_enabled)

    active_idx = np.flatnonzero(valid_tr.any(axis=1))
    if len(active_idx) < 10:
        return model, 0.0

    best_val_sharpe = -1e9
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    # Preload fold tensors onto GPU once when running on CUDA to eliminate per-epoch PCIe copies
    preload_gpu = device.type == "cuda"
    use_preext = bool(preload_gpu and hasattr(model, "forward_preextracted"))
    center_path = bool(getattr(model, "center_path", True))

    def _preextract(p_arr: np.ndarray, v_arr: np.ndarray, r_arr: np.ndarray, idx_sel: np.ndarray | None = None) -> list:
        src_idx = np.arange(len(p_arr)) if idx_sel is None else idx_sel
        batches = []
        for st in range(0, len(src_idx), cfg.batch_days):
            en = min(st + cfg.batch_days, len(src_idx))
            b_idx = src_idx[st:en]
            p_b = torch.from_numpy(np.ascontiguousarray(p_arr[b_idx], dtype=np.float32)).to(device)
            v_b = torch.from_numpy(np.ascontiguousarray(v_arr[b_idx], dtype=bool)).to(device)
            r_b = torch.from_numpy(np.ascontiguousarray(r_arr[b_idx], dtype=np.float32)).to(device)
            x = p_b.unsqueeze(2) if p_b.dim() == 3 else p_b
            if center_path:
                x = x - x.mean(dim=-1, keepdim=True)
            B_b, N_b, C_b, L_b = x.shape
            idx_act = torch.nonzero(v_b.reshape(-1), as_tuple=False).squeeze(-1)
            x_act = x.reshape(B_b * N_b, C_b, L_b).index_select(0, idx_act)
            del p_b, x
            batches.append((x_act, idx_act, v_b, r_b, B_b, N_b))
        return batches

    if use_preext:
        tr_pre_batches = _preextract(paths_tr, valid_tr, fwd_ret_tr, active_idx)
        val_active_idx = np.flatnonzero(valid_val.any(axis=1))
        val_pre_batches = _preextract(paths_val, valid_val, fwd_ret_val, val_active_idx)
    elif preload_gpu:
        p_tr_dev = torch.from_numpy(np.ascontiguousarray(paths_tr[active_idx], dtype=np.float32)).to(device)
        v_tr_dev = torch.from_numpy(np.ascontiguousarray(valid_tr[active_idx], dtype=bool)).to(device)
        r_tr_dev = torch.from_numpy(np.ascontiguousarray(fwd_ret_tr[active_idx], dtype=np.float32)).to(device)
        p_val_dev = torch.from_numpy(np.ascontiguousarray(paths_val, dtype=np.float32)).to(device)
        v_val_dev = torch.from_numpy(np.ascontiguousarray(valid_val, dtype=bool)).to(device)
        r_val_dev = torch.from_numpy(np.ascontiguousarray(fwd_ret_val, dtype=np.float32)).to(device)

    for _epoch in range(cfg.epochs):
        model.train()
        prev_w: torch.Tensor | None = None
        prev_r: torch.Tensor | None = None

        if use_preext:
            for x_act, idx_act, v_b, r_b, B_b, N_b in tr_pre_batches:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    raw_sig = model.forward_preextracted(x_act, idx_act, B_b, N_b)
                w = normalise_weights(raw_sig.float(), v_b, dollar_neutral=cfg.dollar_neutral)
                _, net_ret, turn = compute_portfolio_returns_torch(
                    w, r_b, cost_bps=cfg.cost_bps, prev_weights=prev_w, prev_returns=prev_r
                )
                loss = compute_portfolio_loss(
                    net_ret, turn, loss_type=cfg.loss_type, turnover_lambda=cfg.turnover_lambda
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                prev_w = w[-1].detach().float()
                prev_r = r_b[-1].detach().float()
        else:
            for start in range(0, len(active_idx), cfg.batch_days):
                end = min(start + cfg.batch_days, len(active_idx))
                if preload_gpu:
                    p_b = p_tr_dev[start:end]
                    v_b = v_tr_dev[start:end]
                    r_b = r_tr_dev[start:end]
                else:
                    idx_b = active_idx[start:end]
                    p_b = torch.from_numpy(np.ascontiguousarray(paths_tr[idx_b], dtype=np.float32)).to(device)
                    v_b = torch.from_numpy(np.ascontiguousarray(valid_tr[idx_b], dtype=bool)).to(device)
                    r_b = torch.from_numpy(np.ascontiguousarray(fwd_ret_tr[idx_b], dtype=np.float32)).to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    raw_sig = model(p_b, v_b)
                w = normalise_weights(raw_sig.float(), v_b, dollar_neutral=cfg.dollar_neutral)
                _, net_ret, turn = compute_portfolio_returns_torch(
                    w, r_b, cost_bps=cfg.cost_bps, prev_weights=prev_w, prev_returns=prev_r
                )
                loss = compute_portfolio_loss(
                    net_ret,
                    turn,
                    loss_type=cfg.loss_type,
                    turnover_lambda=cfg.turnover_lambda,
                )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()

                prev_w = w[-1].detach().float()
                prev_r = r_b[-1].detach().float()

        scheduler.step()

        if use_preext:
            model.eval()
            with torch.no_grad():
                if not val_pre_batches:
                    val_sharpe = 0.0
                else:
                    val_w_chunks, val_r_chunks = [], []
                    for x_act, idx_act, v_b, r_b, B_b, N_b in val_pre_batches:
                        with torch.amp.autocast("cuda", enabled=amp_enabled):
                            v_raw = model.forward_preextracted(x_act, idx_act, B_b, N_b)
                        val_w_chunks.append(normalise_weights(v_raw.float(), v_b, dollar_neutral=cfg.dollar_neutral))
                        val_r_chunks.append(r_b)
                    val_w_all = torch.cat(val_w_chunks, dim=0)
                    val_r_all = torch.cat(val_r_chunks, dim=0)
                    _, val_net_act, _ = compute_portfolio_returns_torch(val_w_all, val_r_all, cost_bps=cfg.cost_bps)
                    if len(val_net_act) < 5:
                        val_sharpe = 0.0
                    else:
                        v_std = float(val_net_act.std(unbiased=False).item())
                        val_sharpe = float((val_net_act.mean().item() / max(v_std, 1e-8)) * np.sqrt(252.0))
        elif preload_gpu:
            model.eval()
            with torch.no_grad():
                val_w_chunks = []
                for vs in range(0, len(p_val_dev), cfg.batch_days):
                    ve = min(vs + cfg.batch_days, len(p_val_dev))
                    v_raw = model(p_val_dev[vs:ve], v_val_dev[vs:ve])
                    val_w_chunks.append(normalise_weights(v_raw, v_val_dev[vs:ve], dollar_neutral=cfg.dollar_neutral).float())
                val_w_all = torch.cat(val_w_chunks, dim=0)
                _, val_net, _ = compute_portfolio_returns_torch(val_w_all, r_val_dev, cost_bps=cfg.cost_bps)
                val_net_act = val_net[v_val_dev.any(dim=1)]
                if len(val_net_act) < 5:
                    val_sharpe = 0.0
                else:
                    v_std = float(val_net_act.std(unbiased=False).item())
                    val_sharpe = float((val_net_act.mean().item() / max(v_std, 1e-8)) * np.sqrt(252.0))
        else:
            val_sharpe, _ = _eval_window_sharpe(
                model, paths_val, valid_val, fwd_ret_val, cfg.cost_bps, cfg.dollar_neutral, device, cfg.batch_days
            )
        if val_sharpe > best_val_sharpe + 1e-5:
            best_val_sharpe = val_sharpe
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    if use_preext:
        del tr_pre_batches, val_pre_batches
    elif preload_gpu:
        del p_tr_dev, v_tr_dev, r_tr_dev, p_val_dev, v_val_dev, r_val_dev
    return model, float(best_val_sharpe)


def _build_extra_channel_slice(
    extra_channel: np.ndarray,
    valid_mask: np.ndarray,
    t_start: int,
    t_end: int,
    lookback: int,
) -> np.ndarray:
    """Slice trailing lookback window of an auxiliary (T, N) channel into (B, N, L)."""
    B = max(0, t_end - t_start)
    N = extra_channel.shape[1]
    out = np.zeros((B, N, lookback), dtype=np.float32)
    if B == 0:
        return out
    clean = np.nan_to_num(extra_channel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    for idx, t in enumerate(range(t_start, t_end)):
        if t < lookback - 1:
            continue
        sl = clean[t - lookback + 1 : t + 1].T  # (N, L)
        m = valid_mask[idx]
        out[idx, m] = sl[m]
    return out


def run_rolling_oos_experiment(
    model_fn: Callable[[], nn.Module],
    dates: np.ndarray,
    residuals: np.ndarray,
    res_valid: np.ndarray,
    universe_mask: np.ndarray,
    cfg: FoldTrainConfig,
    cum_paths_memmap: np.ndarray | None = None,
    path_valid_memmap: np.ndarray | None = None,
    extra_channel: np.ndarray | None = None,
    pnl_returns: np.ndarray | None = None,
    checkpoint_dir: str | Path | None = None,
    device: str | torch.device = "auto",
    progress_label: str = "",
) -> dict:
    """Run rolling 4y-train / val / 1y-test OOS evaluation with multi-seed ensembling."""
    if isinstance(device, str):
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    else:
        dev = device

    fwd_source = residuals if pnl_returns is None else pnl_returns
    years = pd.to_datetime(dates).year
    T, N = residuals.shape
    oos_years = sorted(int(y) for y in np.unique(years) if y >= cfg.first_oos_year)

    ensemble_sig = np.zeros((T, N), dtype=np.float32)
    ensemble_mask = np.zeros((T, N), dtype=bool)
    seed_sigs = {s: np.zeros((T, N), dtype=np.float32) for s in cfg.seeds}
    fold_logs: list[dict] = []

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else None
    if ckpt_root:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    for yr in oos_years:
        t_fold = time.perf_counter()
        tr_win_idx = np.where((years >= yr - cfg.train_years) & (years < yr))[0]
        te_idx = np.where(years == yr)[0]
        if len(tr_win_idx) < 200 or len(te_idx) == 0:
            continue

        # Exclude last day of training window so forward return does not cross into test year
        usable_tr = tr_win_idx[:-1]
        split_pt = max(60, int(len(usable_tr) * (1.0 - cfg.val_fraction)))
        tr_start, tr_end = int(usable_tr[0]), int(usable_tr[split_pt])
        val_start, val_end = int(usable_tr[split_pt]), int(usable_tr[-1]) + 1
        te_start, te_end = int(te_idx[0]), int(te_idx[-1]) + 1

        def _get_slice(s: int, e: int) -> tuple[np.ndarray, np.ndarray]:
            if cum_paths_memmap is not None and path_valid_memmap is not None:
                p = np.asarray(cum_paths_memmap[s:e], dtype=np.float32)
                v = np.asarray(path_valid_memmap[s:e], dtype=bool) & universe_mask[s:e]
            else:
                p, pv = build_cumulative_paths_slice(residuals, res_valid, s, e, lookback=cfg.lookback)
                v = pv & universe_mask[s:e]
            if extra_channel is not None:
                ch2 = _build_extra_channel_slice(extra_channel, v, s, e, lookback=cfg.lookback)
                p = np.stack([p, ch2], axis=2)  # (B, N, 2, L)
            return p, v

        p_tr, v_tr = _get_slice(tr_start, tr_end)
        p_val, v_val = _get_slice(val_start, val_end)
        p_te, v_te = _get_slice(te_start, te_end)

        r_tr = fwd_source[tr_start + 1 : tr_end + 1]
        r_val = fwd_source[val_start + 1 : val_end + 1]

        fold_seed_sigs = []
        fold_val_sharpes = []
        for s in cfg.seeds:
            ckpt_file = ckpt_root / f"fold_{yr}_seed_{s}.pt" if ckpt_root else None
            if ckpt_file is not None and ckpt_file.exists():
                model = model_fn().to(dev)
                state = torch.load(ckpt_file, map_location=dev, weights_only=True)
                model.load_state_dict(state["model_state"])
                val_sr = float(state.get("val_sharpe", 0.0))
            else:
                model, val_sr = train_single_fold(
                    model_fn, p_tr, v_tr, r_tr, p_val, v_val, r_val, cfg, seed=s, device=dev
                )
                if ckpt_file is not None:
                    torch.save({"model_state": model.state_dict(), "val_sharpe": val_sr}, ckpt_file)

            _, te_sig = _eval_window_sharpe(
                model,
                p_te,
                v_te,
                fwd_source[te_start + 1 : te_end + 1] if te_end < T else np.zeros_like(fwd_source[te_start:te_end]),
                cfg.cost_bps,
                cfg.dollar_neutral,
                dev,
                cfg.batch_days,
            )
            # Standardize per-day cross-sectional scale before seed ensembling
            row_l1 = np.abs(te_sig).sum(axis=1, keepdims=True)
            te_sig_norm = np.where(row_l1 > 1e-8, te_sig / np.maximum(row_l1, 1e-8), 0.0).astype(np.float32)

            seed_sigs[s][te_start:te_end] = te_sig_norm
            fold_seed_sigs.append(te_sig_norm)
            fold_val_sharpes.append(val_sr)

        ensemble_sig[te_start:te_end] = np.mean(fold_seed_sigs, axis=0)
        ensemble_mask[te_start:te_end] = v_te
        te_r_slice = fwd_source[te_start + 1 : te_end + 1] if te_end < T else np.vstack([fwd_source[te_start + 1 : T], np.zeros((1, N), dtype=fwd_source.dtype)])
        te_sr = backtest_signals(ensemble_sig[te_start:te_end], v_te, te_r_slice, cost_bps=cfg.cost_bps, dollar_neutral=cfg.dollar_neutral).sharpe
        fold_logs.append({"year": yr, "mean_val_sharpe": float(np.mean(fold_val_sharpes)), "test_sharpe": float(te_sr), "n_test_days": int(te_end - te_start)})
        if progress_label:
            print(
                f"  [{progress_label}] yr={yr} ({time.perf_counter() - t_fold:.1f}s) | val_sr={np.mean(fold_val_sharpes):.3f} | te_sr={te_sr:.3f}",
                flush=True,
            )

    oos_idx = np.where(years >= cfg.first_oos_year)[0]
    oos_start, oos_end = int(oos_idx[0]), int(oos_idx[-1])

    reports_by_cost: dict[str, BacktestReport] = {}
    for bps in (0.0, 5.0, 10.0):
        reports_by_cost[f"{int(bps)}bps"] = backtest_signals(
            ensemble_sig[oos_start:oos_end],
            ensemble_mask[oos_start:oos_end],
            fwd_source[oos_start + 1 : oos_end + 1],
            cost_bps=bps,
            dollar_neutral=cfg.dollar_neutral,
        )

    seed_sharpes_eval_cost = []
    for s in cfg.seeds:
        rep_s = backtest_signals(
            seed_sigs[s][oos_start:oos_end],
            ensemble_mask[oos_start:oos_end],
            fwd_source[oos_start + 1 : oos_end + 1],
            cost_bps=cfg.cost_bps,
            dollar_neutral=cfg.dollar_neutral,
        )
        seed_sharpes_eval_cost.append(rep_s.sharpe)

    return {
        "ensemble_signals": ensemble_sig,
        "ensemble_mask": ensemble_mask,
        "reports_by_cost": reports_by_cost,
        "seed_sharpes": seed_sharpes_eval_cost,
        "fold_logs": fold_logs,
        "oos_start": oos_start,
        "oos_end": oos_end,
    }
