"""Build dense (T x N) tensors and memory-mappable arrays from the equity Parquet panel."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DensePanelData:
    """Dense (T x N) market matrices aligned to a common trading calendar."""

    dates: np.ndarray           # (T,) datetime64[ns]
    isins: np.ndarray           # (N,) str
    ret_excess: np.ndarray      # (T, N) float32
    ret_total: np.ndarray       # (T, N) float32
    ret_open_next_open: np.ndarray  # (T, N) float32
    is_valid_t: np.ndarray      # (T, N) bool (strictly lagged universe + tradability)
    universe_mask: np.ndarray   # (T, N) bool (e.g. in_top_1000 & is_valid_t)
    is_fno: np.ndarray          # (T, N) bool
    med_traded_val_lag1: np.ndarray  # (T, N) float32
    factors: np.ndarray         # (T, F) float32
    factor_names: list[str]
    rf: np.ndarray              # (T,) float32


def load_dense_panel(
    panel_path: str | Path,
    factors_path: str | Path,
    universe_col: str = "in_top_1000",
    use_winsorised: bool = True,
    factor_names: tuple[str, ...] = ("rm_rf", "smb", "hml", "wml"),
    start_date: str | None = None,
    end_date: str | None = None,
) -> DensePanelData:
    """Load processed Parquet panel into dense (T x N) arrays restricted to active ISINs."""
    ret_ex_col = "ret_excess_wins" if use_winsorised else "ret_excess"
    ret_tot_col = "ret_total_wins" if use_winsorised else "ret_total"

    req_cols = [
        "date",
        "isin",
        ret_ex_col,
        ret_tot_col,
        "ret_open_next_open",
        "is_valid_t",
        universe_col,
        "is_fno",
        "med_traded_val_lag1",
    ]
    df = pd.read_parquet(panel_path, columns=req_cols)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    if start_date is not None:
        df = df[df["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        df = df[df["date"] <= pd.Timestamp(end_date)]

    # Keep only ISINs that enter the selected universe at least once
    active_isins = df.loc[df[universe_col].eq(True), "isin"].unique()
    df = df[df["isin"].isin(active_isins)].copy()

    fac_df = pd.read_parquet(factors_path)
    fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.normalize()
    common_dates = np.sort(np.intersect1d(df["date"].unique(), fac_df["date"].unique()))
    fac_df = fac_df[fac_df["date"].isin(common_dates)].sort_values("date").reset_index(drop=True)

    date_to_t = {pd.Timestamp(d): idx for idx, d in enumerate(common_dates)}
    sorted_isins = np.sort(active_isins)
    isin_to_i = {isin: idx for idx, isin in enumerate(sorted_isins)}

    T = len(common_dates)
    N = len(sorted_isins)

    ret_excess = np.full((T, N), np.nan, dtype=np.float32)
    ret_total = np.full((T, N), np.nan, dtype=np.float32)
    ret_open_next = np.full((T, N), np.nan, dtype=np.float32)
    is_valid = np.zeros((T, N), dtype=bool)
    univ_mask = np.zeros((T, N), dtype=bool)
    is_fno = np.zeros((T, N), dtype=bool)
    med_val = np.full((T, N), np.nan, dtype=np.float32)

    df = df[df["date"].isin(date_to_t)]
    t_idx = df["date"].map(date_to_t).to_numpy(dtype=np.int64)
    i_idx = df["isin"].map(isin_to_i).to_numpy(dtype=np.int64)

    ret_excess[t_idx, i_idx] = df[ret_ex_col].to_numpy(dtype=np.float32)
    ret_total[t_idx, i_idx] = df[ret_tot_col].to_numpy(dtype=np.float32)
    ret_open_next[t_idx, i_idx] = df["ret_open_next_open"].to_numpy(dtype=np.float32)

    valid_arr = df["is_valid_t"].eq(True).to_numpy(dtype=bool) & np.isfinite(ret_excess[t_idx, i_idx])
    is_valid[t_idx, i_idx] = valid_arr
    univ_mask[t_idx, i_idx] = valid_arr & df[universe_col].eq(True).to_numpy(dtype=bool)
    is_fno[t_idx, i_idx] = df["is_fno"].eq(True).to_numpy(dtype=bool)
    med_val[t_idx, i_idx] = df["med_traded_val_lag1"].to_numpy(dtype=np.float32)
    del df, t_idx, i_idx, valid_arr

    factors = fac_df[list(factor_names)].to_numpy(dtype=np.float32)
    rf = fac_df["rf"].to_numpy(dtype=np.float32)

    return DensePanelData(
        dates=common_dates,
        isins=sorted_isins,
        ret_excess=ret_excess,
        ret_total=ret_total,
        ret_open_next_open=ret_open_next,
        is_valid_t=is_valid,
        universe_mask=univ_mask,
        is_fno=is_fno,
        med_traded_val_lag1=med_val,
        factors=factors,
        factor_names=list(factor_names),
        rf=rf,
    )


def save_memmap_bundle(
    out_dir: str | Path,
    panel: DensePanelData,
    residuals: np.ndarray,
    cum_paths: np.ndarray,
    path_valid: np.ndarray,
    tag: str,
) -> Path:
    """Save precomputed residuals & cumulative-residual tensors as memory-mappable .npy files."""
    target = Path(out_dir) / tag
    target.mkdir(parents=True, exist_ok=True)

    np.save(target / "dates.npy", panel.dates)
    np.save(target / "isins.npy", panel.isins)
    np.save(target / "residuals.npy", residuals.astype(np.float32))
    np.save(target / "cum_paths.npy", cum_paths.astype(np.float32))
    np.save(target / "path_valid.npy", path_valid.astype(bool))
    np.save(target / "universe_mask.npy", panel.universe_mask.astype(bool))
    np.save(target / "is_fno.npy", panel.is_fno.astype(bool))
    np.save(target / "ret_total.npy", panel.ret_total.astype(np.float32))
    np.save(target / "ret_excess.npy", panel.ret_excess.astype(np.float32))
    np.save(target / "med_traded_val_lag1.npy", panel.med_traded_val_lag1.astype(np.float32))

    meta = {
        "tag": tag,
        "T": int(residuals.shape[0]),
        "N": int(residuals.shape[1]),
        "L": int(cum_paths.shape[2]),
        "factor_names": panel.factor_names,
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return target


def save_memmap_bundle_streaming(
    out_dir: str | Path,
    panel: DensePanelData,
    residuals: np.ndarray,
    valid_mask: np.ndarray,
    lookback: int,
    tag: str,
    chunk_days: int = 256,
) -> Path:
    """Stream cumulative-residual paths directly into a memory-mapped .npy file in chunks."""
    from residuals.factor_residuals import build_cumulative_paths_slice

    target = Path(out_dir) / tag
    target.mkdir(parents=True, exist_ok=True)
    T, N = residuals.shape

    np.save(target / "dates.npy", panel.dates)
    np.save(target / "isins.npy", panel.isins)
    np.save(target / "residuals.npy", residuals.astype(np.float32))
    np.save(target / "universe_mask.npy", panel.universe_mask.astype(bool))
    np.save(target / "is_fno.npy", panel.is_fno.astype(bool))
    np.save(target / "ret_total.npy", panel.ret_total.astype(np.float32))
    np.save(target / "ret_excess.npy", panel.ret_excess.astype(np.float32))
    np.save(target / "med_traded_val_lag1.npy", panel.med_traded_val_lag1.astype(np.float32))

    mm_paths = np.lib.format.open_memmap(
        target / "cum_paths.npy", mode="w+", dtype=np.float32, shape=(T, N, lookback)
    )
    path_valid_all = np.zeros((T, N), dtype=bool)
    eff_mask = valid_mask & panel.universe_mask

    for start in range(0, T, chunk_days):
        end = min(start + chunk_days, T)
        p_chunk, pv_chunk = build_cumulative_paths_slice(residuals, valid_mask, start, end, lookback=lookback)
        pv_chunk = pv_chunk & eff_mask[start:end]
        p_chunk[~pv_chunk] = 0.0
        mm_paths[start:end] = p_chunk
        path_valid_all[start:end] = pv_chunk
        del p_chunk, pv_chunk
    mm_paths.flush()
    del mm_paths
    np.save(target / "path_valid.npy", path_valid_all)

    meta = {
        "tag": tag,
        "T": int(T),
        "N": int(N),
        "L": int(lookback),
        "factor_names": panel.factor_names,
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return target
