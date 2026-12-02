"""Assemble the tidy (date x isin) Indian equity Parquet panel with zero look-ahead."""

from __future__ import annotations

import gc
import json
import logging
import shutil
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.corporate_actions import apply_corporate_actions
from data.isin_resolver import build_symbol_to_isin_map, resolve_isins
from factors.iima import align_factors_to_calendar

logger = logging.getLogger(__name__)

N_ISIN_BUCKETS = 16


def _load_parquet_glob(directory: Path, pattern: str) -> pd.DataFrame:
    files = sorted(directory.glob(pattern))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def _isin_bucket_id(isin_series: pd.Series, n_buckets: int = N_ISIN_BUCKETS) -> np.ndarray:
    unique_isins = isin_series.unique()
    bucket_map = {val: (zlib.crc32(str(val).encode("utf-8")) % n_buckets) for val in unique_isins}
    return isin_series.map(bucket_map).to_numpy(dtype="int32")


def _compute_per_isin_features(
    df: pd.DataFrame,
    aligned_factors: pd.DataFrame,
    date_index_map: dict[pd.Timestamp, int],
    cfg: dict,
    fo_df: pd.DataFrame | None = None,
    sec_list_df: pd.DataFrame | None = None,
    corp_actions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute deduplicated, adjusted, zero-look-ahead per-ISIN features for a DataFrame."""
    uf = cfg["universe_filters"]

    # Exclude ETFs/Mutual Funds (INF...) and Government/Debt securities (IN0...)
    isin_str = df["isin"].astype(str)
    df = df[isin_str.str.startswith("INE") | isin_str.str.startswith("SYNTH_")].copy()
    if df.empty:
        return df

    # Deduplicate same (date, isin) keeping EQ series / highest traded value
    df["series_prio"] = np.where(df["series"] == "EQ", 0, 1)
    df = (
        df.sort_values(["date", "isin", "series_prio", "traded_val"], ascending=[True, True, True, False])
        .drop_duplicates(subset=["date", "isin"], keep="first")
        .drop(columns=["series_prio"])
    )

    valid_dates = set(aligned_factors["date"])
    df = df[df["date"].isin(valid_dates)].sort_values(["isin", "date"]).reset_index(drop=True)
    if df.empty:
        return df

    df["cal_idx"] = df["date"].map(date_index_map).astype("int64")

    # Filter corporate actions to ISINs present in this chunk for speed & memory
    if corp_actions_df is not None and not corp_actions_df.empty:
        chunk_isins = set(df["isin"].unique())
        ca_sub = corp_actions_df[corp_actions_df["isin"].isin(chunk_isins)]
    else:
        ca_sub = pd.DataFrame()

    df = apply_corporate_actions(df, ca_sub)

    # Strict 1-day trading calendar continuity (never bridge multi-day gaps)
    # Also mask unadjusted complex corporate action ex-dates (e.g. demergers/rights)
    prev_cal_idx = df.groupby("isin", sort=False)["cal_idx"].shift(1)
    df["has_prev_trading_day"] = (df["cal_idx"] - prev_cal_idx) == 1
    bad_ret = (~df["has_prev_trading_day"]) | df["is_complex_ca_exdate"]
    for ret_col in ("ret_price", "ret_total"):
        df.loc[bad_ret, ret_col] = np.nan

    df = df.merge(aligned_factors[["date", "rf"]], on="date", how="left")
    df["ret_excess"] = df["ret_total"] - df["rf"]

    # Merge historical F&O eligibility (point-in-time from FO Bhavcopies)
    if fo_df is not None and not fo_df.empty:
        chunk_syms = set(df["symbol"].unique())
        fo_clean = fo_df[fo_df["symbol"].isin(chunk_syms)][["date", "symbol"]].drop_duplicates().copy()
        if not fo_clean.empty:
            fo_clean["is_fno"] = True
            df = df.merge(fo_clean, on=["date", "symbol"], how="left")
            df["is_fno"] = df["is_fno"].eq(True)
        else:
            df["is_fno"] = False
    else:
        df["is_fno"] = False

    # Merge daily price bands (when available)
    if sec_list_df is not None and not sec_list_df.empty:
        chunk_syms = set(df["symbol"].unique())
        sl = sec_list_df[sec_list_df["symbol"].isin(chunk_syms)][["date", "symbol", "series", "band_pct"]].drop_duplicates(
            subset=["date", "symbol", "series"]
        )
        if not sl.empty:
            df = df.merge(sl, on=["date", "symbol", "series"], how="left")
        else:
            df["band_pct"] = np.nan
    else:
        df["band_pct"] = np.nan

    is_zero_vol = (df["volume"].fillna(0) <= 0) | (df["traded_val"].fillna(0) <= 0) | (df["close"].fillna(0) <= 0)
    price_locked = (df["high"] == df["low"]) & (df["low"] == df["close"]) & df["close"].notna()
    tol = float(uf.get("circuit_band_pct_tol", 0.002))
    abs_ret = df["ret_price"].abs()
    has_explicit_band = df["band_pct"].notna() & (abs_ret >= (df["band_pct"] - tol))
    hits_standard_band = price_locked & (abs_ret >= 0.018)
    df["is_circuit_or_suspended"] = is_zero_vol | (price_locked & (has_explicit_band | hits_standard_band))

    out_thr = float(uf.get("outlier_return_threshold", 0.25))
    df["is_outlier_raw"] = df["ret_total"].abs() > out_thr
    w_lo, w_hi = uf.get("winsor_limits", [-0.25, 0.25])
    df["ret_total_wins"] = df["ret_total"].clip(lower=float(w_lo), upper=float(w_hi))
    df["ret_excess_wins"] = df["ret_total_wins"] - df["rf"]

    # Strictly t-1 lagged universe features (zero look-ahead)
    df = df.sort_values(["isin", "date"]).reset_index(drop=True)
    grp = df.groupby("isin", sort=False)
    liq_win = int(uf.get("liquidity_window_days", 20))

    df["listing_age_days"] = grp.cumcount()
    df["raw_close_lag1"] = grp["close"].shift(1)
    df["med_traded_val_lag1"] = (
        grp["traded_val"]
        .transform(lambda s: s.rolling(liq_win, min_periods=liq_win).median().shift(1))
    )
    prev_circ = grp["is_circuit_or_suspended"].shift(1)
    df["tradable_lag1"] = prev_circ.eq(False)

    min_age = int(uf.get("min_listing_days", 90))
    min_px = float(uf.get("min_price_inr", 10.0))
    min_val = float(uf.get("min_median_traded_val_inr", 1_000_000.0))

    df["eligible_base_lag1"] = (
        (df["listing_age_days"] >= min_age)
        & (df["raw_close_lag1"] >= min_px)
        & (df["med_traded_val_lag1"] >= min_val)
        & df["tradable_lag1"]
    )
    return df


def _enforce_panel_dtypes(df: pd.DataFrame, top_k_cuts: list[int]) -> pd.DataFrame:
    """Enforce deterministic dtypes across year chunks before ParquetWriter schema locking."""
    str_cols = ("symbol", "series", "isin")
    bool_cols = (
        "has_prev_trading_day",
        "is_complex_ca_exdate",
        "is_fno",
        "is_circuit_or_suspended",
        "is_outlier_raw",
        "tradable_lag1",
        "eligible_base_lag1",
        "is_valid_t",
        *(f"in_top_{k}" for k in top_k_cuts),
    )
    int_cols = ("cal_idx", "listing_age_days")
    float_cols = (
        "open", "high", "low", "close", "last", "prev_close", "volume", "traded_val", "total_trades",
        "price_adj_factor", "cash_div_raw", "open_adj", "high_adj", "low_adj", "close_adj",
        "cash_div_adj", "ret_price", "ret_total", "ret_open_next_open", "rf", "ret_excess",
        "band_pct", "ret_total_wins", "ret_excess_wins", "raw_close_lag1", "med_traded_val_lag1",
        "liq_rank_lag1",
    )
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(bool)
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype("int64")
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _apply_cross_sectional_ranks(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute cross-sectional liquidity ranks and top-K / is_valid_t masks per date."""
    uf = cfg["universe_filters"]
    eligible_val = df["med_traded_val_lag1"].where(df["eligible_base_lag1"], np.nan)
    df["liq_rank_lag1"] = eligible_val.groupby(df["date"]).rank(ascending=False, method="first")

    for k in uf.get("top_k_cuts", [300, 500, 1000]):
        df[f"in_top_{int(k)}"] = df["eligible_base_lag1"] & (df["liq_rank_lag1"] <= int(k))

    df["is_valid_t"] = (
        df["eligible_base_lag1"]
        & df["has_prev_trading_day"]
        & (~df["is_circuit_or_suspended"])
        & (~df["is_complex_ca_exdate"])
    )
    return df


def build_equity_panel(
    cm_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict,
    fo_df: pd.DataFrame | None = None,
    sec_list_df: pd.DataFrame | None = None,
    equity_master: pd.DataFrame | None = None,
    symbol_changes: pd.DataFrame | None = None,
    corp_actions_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """In-memory panel builder for small/medium datasets and unit tests."""
    logs_dir = Path(cfg["paths"]["logs_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)

    df = resolve_isins(
        cm_df,
        equity_master=equity_master,
        symbol_changes=symbol_changes,
        unresolved_log_path=logs_dir / "unresolved_isins.csv",
    )

    aligned_factors, cal_report = align_factors_to_calendar(factors_df, df["date"])
    date_index_map = {d: idx for idx, d in enumerate(sorted(set(aligned_factors["date"])))}

    if fo_df is not None and not fo_df.empty:
        fo_df = fo_df[["date", "symbol"]].copy()
        fo_df["date"] = pd.to_datetime(fo_df["date"]).dt.normalize()
        fo_df["symbol"] = fo_df["symbol"].astype(str).str.strip().str.upper()

    df = _compute_per_isin_features(
        df,
        aligned_factors=aligned_factors,
        date_index_map=date_index_map,
        cfg=cfg,
        fo_df=fo_df,
        sec_list_df=sec_list_df,
        corp_actions_df=corp_actions_df,
    )
    df = _apply_cross_sectional_ranks(df, cfg)
    df = df.sort_values(["date", "isin"]).reset_index(drop=True)

    outliers = df.loc[
        df["is_outlier_raw"],
        ["date", "isin", "symbol", "close", "close_adj", "price_adj_factor", "cash_div_raw", "ret_price", "ret_total"],
    ]
    outliers.to_csv(logs_dir / "return_outliers_audit.csv", index=False)

    summary = {
        "calendar_alignment": cal_report,
        "panel_rows": int(len(df)),
        "unique_isins": int(df["isin"].nunique()),
        "unique_dates": int(df["date"].nunique()),
        "fno_rows": int(df["is_fno"].sum()),
        "circuit_or_suspended_rows": int(df["is_circuit_or_suspended"].sum()),
        "outlier_rows": int(df["is_outlier_raw"].sum()),
        "valid_t_rows": int(df["is_valid_t"].sum()),
    }
    return df, aligned_factors, summary


def run_panel_build_from_disk(cfg: dict) -> tuple[None, pd.DataFrame, dict]:
    """Build processed Parquet panel using ISIN-bucketed streaming (<300 MB peak RAM)."""
    interim_dir = Path(cfg["paths"]["interim_dir"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    logs_dir = Path(cfg["paths"]["logs_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    cm_files = sorted(interim_dir.glob("cm_bhav_*.parquet"))
    if not cm_files:
        raise FileNotFoundError(f"No cm_bhav_*.parquet files found in {interim_dir}")

    fac_path = proc_dir / "iima_factors.parquet"
    if not fac_path.exists():
        raise FileNotFoundError(f"Missing IIMA factors file at {fac_path}. Run iima step first.")

    factors_df = pd.read_parquet(fac_path)
    eq_df = pd.read_parquet(interim_dir / "equity_master.parquet") if (interim_dir / "equity_master.parquet").exists() else None
    sc_df = pd.read_parquet(interim_dir / "symbol_changes.parquet") if (interim_dir / "symbol_changes.parquet").exists() else None
    ca_df = pd.read_parquet(interim_dir / "corporate_actions.parquet") if (interim_dir / "corporate_actions.parquet").exists() else None

    fo_df = _load_parquet_glob(interim_dir, "fo_eligible_*.parquet")
    if not fo_df.empty:
        fo_df = fo_df[["date", "symbol"]].drop_duplicates().copy()
        fo_df["date"] = pd.to_datetime(fo_df["date"]).dt.normalize()
        fo_df["symbol"] = fo_df["symbol"].astype(str).str.strip().str.upper()

    sec_df = _load_parquet_glob(interim_dir, "sec_list_*.parquet")

    # Pass 1: lightweight scan of (date, symbol, isin) to align calendar & build global ISIN map
    sym_chunks: list[pd.DataFrame] = []
    all_dates_set: set[pd.Timestamp] = set()
    for f in cm_files:
        lite = pd.read_parquet(f, columns=["date", "symbol", "isin"])
        lite["date"] = pd.to_datetime(lite["date"]).dt.normalize()
        all_dates_set.update(lite["date"].unique())
        has_isin = lite["isin"].notna() & (lite["isin"].astype(str).str.len() >= 10)
        if has_isin.any():
            sym_chunks.append(
                lite.loc[has_isin].sort_values("date").drop_duplicates(subset=["symbol"], keep="last")
            )

    all_nse_dates = pd.Series(sorted(all_dates_set))
    aligned_factors, cal_report = align_factors_to_calendar(factors_df, all_nse_dates)
    aligned_factors.to_parquet(proc_dir / "iima_factors_aligned.parquet", index=False)
    date_index_map = {d: idx for idx, d in enumerate(sorted(set(aligned_factors["date"])))}

    sym_isin_df = (
        pd.concat(sym_chunks, ignore_index=True)
        if sym_chunks
        else pd.DataFrame(columns=["date", "symbol", "isin"])
    )
    sym_to_isin = build_symbol_to_isin_map(sym_isin_df, equity_master=eq_df, symbol_changes=sc_df)
    del sym_chunks, sym_isin_df
    gc.collect()

    # Pass 2: stream CM shards into N_ISIN_BUCKETS temporary parquet directories
    buckets_dir = interim_dir / "_panel_buckets"
    if buckets_dir.exists():
        shutil.rmtree(buckets_dir)
    for b in range(N_ISIN_BUCKETS):
        (buckets_dir / f"raw_b{b}").mkdir(parents=True, exist_ok=True)
    by_year_dir = buckets_dir / "by_year"
    by_year_dir.mkdir(parents=True, exist_ok=True)
    ranks_dir = buckets_dir / "ranks"
    ranks_dir.mkdir(parents=True, exist_ok=True)
    final_yr_dir = buckets_dir / "final_yr"
    final_yr_dir.mkdir(parents=True, exist_ok=True)

    unresolved_frames: list[pd.DataFrame] = []
    for idx_file, f in enumerate(cm_files):
        chunk = pd.read_parquet(f)
        chunk = resolve_isins(chunk, precomputed_sym_to_isin=sym_to_isin, inplace=True)
        synth_mask = chunk["isin"].str.startswith("SYNTH_")
        if synth_mask.any():
            unresolved_frames.append(
                chunk.loc[synth_mask]
                .groupby("symbol", as_index=False)
                .agg(first_date=("date", "min"), last_date=("date", "max"), rows=("date", "count"))
            )
        chunk["_bucket"] = _isin_bucket_id(chunk["isin"], N_ISIN_BUCKETS)
        for b, grp_df in chunk.groupby("_bucket", sort=False):
            grp_df.drop(columns=["_bucket"]).to_parquet(
                buckets_dir / f"raw_b{int(b)}" / f"part_{idx_file:03d}.parquet", index=False
            )
        del chunk
        gc.collect()

    if unresolved_frames:
        unres = (
            pd.concat(unresolved_frames, ignore_index=True)
            .groupby("symbol", as_index=False)
            .agg(first_date=("first_date", "min"), last_date=("last_date", "max"), rows=("rows", "sum"))
        )
        unres.to_csv(logs_dir / "unresolved_isins.csv", index=False)
    del unresolved_frames
    gc.collect()

    # Pass 3: process each ISIN bucket independently (~5% of rows at a time)
    eligible_rank_parts: list[pd.DataFrame] = []
    outlier_parts: list[pd.DataFrame] = []
    years_present: set[int] = set()

    for b in range(N_ISIN_BUCKETS):
        part_files = sorted((buckets_dir / f"raw_b{b}").glob("*.parquet"))
        if not part_files:
            continue
        b_df = pd.concat([pd.read_parquet(pf) for pf in part_files], ignore_index=True)
        b_proc = _compute_per_isin_features(
            b_df,
            aligned_factors=aligned_factors,
            date_index_map=date_index_map,
            cfg=cfg,
            fo_df=fo_df if not fo_df.empty else None,
            sec_list_df=sec_df if not sec_df.empty else None,
            corp_actions_df=ca_df,
        )
        del b_df
        if b_proc.empty:
            continue

        b_proc["year"] = b_proc["date"].dt.year.astype("int32")
        years_present.update(int(y) for y in b_proc["year"].unique())

        elig_sub = b_proc.loc[b_proc["eligible_base_lag1"], ["date", "isin", "med_traded_val_lag1"]]
        if not elig_sub.empty:
            eligible_rank_parts.append(elig_sub)

        if b_proc["is_outlier_raw"].any():
            outlier_parts.append(
                b_proc.loc[
                    b_proc["is_outlier_raw"],
                    ["date", "isin", "symbol", "close", "close_adj", "price_adj_factor", "cash_div_raw", "ret_price", "ret_total"],
                ]
            )

        for yr, yr_part in b_proc.groupby("year", sort=False):
            yr_int = int(yr)
            yr_sub_dir = by_year_dir / f"y_{yr_int}"
            yr_sub_dir.mkdir(parents=True, exist_ok=True)
            yr_part.drop(columns=["year"]).to_parquet(yr_sub_dir / f"b_{b}.parquet", index=False)
        del b_proc
        gc.collect()

    # Free master/auxiliary tables before Pass 4 & 5
    del fo_df, sec_df, ca_df, eq_df, sc_df, aligned_factors
    gc.collect()

    # Save outlier audit log
    if outlier_parts:
        outliers_all = pd.concat(outlier_parts, ignore_index=True).sort_values(["date", "isin"])
    else:
        outliers_all = pd.DataFrame(
            columns=["date", "isin", "symbol", "close", "close_adj", "price_adj_factor", "cash_div_raw", "ret_price", "ret_total"]
        )
    outliers_all.to_csv(logs_dir / "return_outliers_audit.csv", index=False)
    del outlier_parts, outliers_all

    # Pass 4: compute cross-sectional liquidity ranks per year and spill to disk
    if eligible_rank_parts:
        ranks_df = pd.concat(eligible_rank_parts, ignore_index=True)
        ranks_df["liq_rank_lag1"] = ranks_df.groupby("date")["med_traded_val_lag1"].rank(ascending=False, method="first")
        ranks_df["year"] = ranks_df["date"].dt.year.astype("int32")
        for yr, r_yr in ranks_df.groupby("year", sort=False):
            r_yr[["date", "isin", "liq_rank_lag1"]].to_parquet(ranks_dir / f"ranks_{int(yr)}.parquet", index=False)
        del ranks_df
    del eligible_rank_parts
    gc.collect()

    # Pass 5a: finalize each year independently (in-place sort, <120 MB peak) and spill yr_YYYY.parquet
    uf = cfg["universe_filters"]
    top_k_cuts = [int(k) for k in uf.get("top_k_cuts", [300, 500, 1000])]

    total_rows = 0
    fno_rows = 0
    circ_rows = 0
    outlier_rows = 0
    valid_t_rows = 0
    all_isins: set[str] = set()
    all_out_dates: set[pd.Timestamp] = set()
    canonical_schema: pa.Schema | None = None
    yr_parquet_files: list[Path] = []

    for yr in sorted(years_present):
        yr_files = sorted((by_year_dir / f"y_{yr}").glob("b_*.parquet"))
        if not yr_files:
            continue

        yr_df = pd.concat([pd.read_parquet(pf) for pf in yr_files], ignore_index=True)
        rank_file = ranks_dir / f"ranks_{yr}.parquet"
        if rank_file.exists():
            yr_ranks = pd.read_parquet(rank_file)
            rank_series = yr_ranks.set_index(["date", "isin"])["liq_rank_lag1"]
            yr_df["liq_rank_lag1"] = (
                pd.MultiIndex.from_frame(yr_df[["date", "isin"]])
                .map(rank_series)
                .to_numpy(dtype="float64")
            )
            del yr_ranks, rank_series
        else:
            yr_df["liq_rank_lag1"] = np.nan

        for k in top_k_cuts:
            yr_df[f"in_top_{k}"] = yr_df["eligible_base_lag1"] & (yr_df["liq_rank_lag1"] <= k)

        yr_df["is_valid_t"] = (
            yr_df["eligible_base_lag1"]
            & yr_df["has_prev_trading_day"]
            & (~yr_df["is_circuit_or_suspended"])
            & (~yr_df["is_complex_ca_exdate"])
        )
        yr_df.sort_values(["date", "isin"], inplace=True, ignore_index=True)
        yr_df = _enforce_panel_dtypes(yr_df, top_k_cuts)

        total_rows += len(yr_df)
        fno_rows += int(yr_df["is_fno"].sum())
        circ_rows += int(yr_df["is_circuit_or_suspended"].sum())
        outlier_rows += int(yr_df["is_outlier_raw"].sum())
        valid_t_rows += int(yr_df["is_valid_t"].sum())
        all_isins.update(yr_df["isin"].unique())
        all_out_dates.update(yr_df["date"].unique())

        if canonical_schema is None:
            table = pa.Table.from_pandas(yr_df, preserve_index=False)
            canonical_schema = table.schema
        else:
            table = pa.Table.from_pandas(yr_df, schema=canonical_schema, preserve_index=False)
        del yr_df
        yr_out = final_yr_dir / f"yr_{yr}.parquet"
        pq.write_table(table, yr_out, compression="zstd")
        yr_parquet_files.append(yr_out)
        del table
        pa.default_memory_pool().release_unused()
        gc.collect()

    # Pass 5b: pure PyArrow streaming merge into single india_equity_panel.parquet
    out_panel_path = proc_dir / "india_equity_panel.parquet"
    tmp_panel_path = proc_dir / "india_equity_panel.parquet.tmp"
    if tmp_panel_path.exists():
        tmp_panel_path.unlink()

    writer: pq.ParquetWriter | None = None
    try:
        for yr_out in yr_parquet_files:
            table = pq.read_table(yr_out)
            if writer is None:
                writer = pq.ParquetWriter(tmp_panel_path, table.schema, compression="zstd")
            writer.write_table(table)
            del table
            pa.default_memory_pool().release_unused()
    finally:
        if writer is not None:
            writer.close()

    if tmp_panel_path.exists():
        tmp_panel_path.replace(out_panel_path)

    shutil.rmtree(buckets_dir, ignore_errors=True)

    aligned_factors_out = pd.read_parquet(proc_dir / "iima_factors_aligned.parquet")
    summary = {
        "calendar_alignment": cal_report,
        "panel_rows": int(total_rows),
        "unique_isins": int(len(all_isins)),
        "unique_dates": int(len(all_out_dates)),
        "fno_rows": int(fno_rows),
        "circuit_or_suspended_rows": int(circ_rows),
        "outlier_rows": int(outlier_rows),
        "valid_t_rows": int(valid_t_rows),
    }
    (logs_dir / "panel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved processed panel: %s (%d rows)", out_panel_path, total_rows)
    return None, aligned_factors_out, summary
