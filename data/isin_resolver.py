"""Resolve historical NSE symbol changes and backfill missing early-2000s ISINs."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def build_symbol_to_isin_map(
    bhav_sym_isin_df: pd.DataFrame,
    equity_master: pd.DataFrame | None = None,
    symbol_changes: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Build canonical symbol -> ISIN dictionary from Bhavcopy history, EQUITY_L, and symbolchange."""
    df = bhav_sym_isin_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    has_isin = df["isin"].notna() & (df["isin"].astype(str).str.len() >= 10)
    bhav_sym_to_isin = (
        df.loc[has_isin, ["date", "symbol", "isin"]]
        .sort_values("date")
        .drop_duplicates(subset=["symbol"], keep="last")
        .set_index("symbol")["isin"]
        .astype(str)
        .str.strip()
        .str.upper()
        .to_dict()
    )

    master_sym_to_isin: dict[str, str] = {}
    if equity_master is not None and not equity_master.empty:
        em = equity_master.dropna(subset=["symbol", "isin"]).copy()
        em["symbol"] = em["symbol"].astype(str).str.strip().str.upper()
        em["isin"] = em["isin"].astype(str).str.strip().str.upper()
        master_sym_to_isin = em.drop_duplicates(subset=["symbol"], keep="last").set_index("symbol")["isin"].to_dict()

    sym_to_isin = {**master_sym_to_isin, **bhav_sym_to_isin}

    if symbol_changes is not None and not symbol_changes.empty:
        sc = symbol_changes.dropna(subset=["old_symbol", "new_symbol"]).sort_values("effective_date", ascending=False)
        for _ in range(5):
            changed = False
            for row in sc.itertuples(index=False):
                old_sym = str(row.old_symbol).strip().upper()
                new_sym = str(row.new_symbol).strip().upper()
                if old_sym not in sym_to_isin and new_sym in sym_to_isin:
                    sym_to_isin[old_sym] = sym_to_isin[new_sym]
                    changed = True
            if not changed:
                break
    return sym_to_isin


def resolve_isins(
    cm_df: pd.DataFrame,
    equity_master: pd.DataFrame | None = None,
    symbol_changes: pd.DataFrame | None = None,
    unresolved_log_path: str | Path | None = None,
    precomputed_sym_to_isin: dict[str, str] | None = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """Attach canonical ISIN to every CM Bhavcopy row across symbol renames and pre-ISIN dates."""
    df = cm_df if inplace else cm_df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    if "isin" not in df.columns:
        df["isin"] = pd.NA

    has_isin = df["isin"].notna() & (df["isin"].astype(str).str.len() >= 10)
    sym_to_isin = (
        precomputed_sym_to_isin
        if precomputed_sym_to_isin is not None
        else build_symbol_to_isin_map(df[["date", "symbol", "isin"]], equity_master, symbol_changes)
    )

    missing_mask = ~has_isin
    if missing_mask.any():
        df.loc[missing_mask, "isin"] = df.loc[missing_mask, "symbol"].map(sym_to_isin)

    still_missing = df["isin"].isna()
    if still_missing.any():
        unresolved_syms = sorted(df.loc[still_missing, "symbol"].unique())
        logger.warning(
            "%d rows (%d symbols) lack official ISIN; assigning SYNTH_<SYMBOL>",
            int(still_missing.sum()),
            len(unresolved_syms),
        )
        df.loc[still_missing, "isin"] = "SYNTH_" + df.loc[still_missing, "symbol"]
        if unresolved_log_path is not None:
            log_df = (
                df.loc[still_missing]
                .groupby("symbol", as_index=False)
                .agg(first_date=("date", "min"), last_date=("date", "max"), rows=("date", "count"))
            )
            Path(unresolved_log_path).parent.mkdir(parents=True, exist_ok=True)
            log_df.to_csv(unresolved_log_path, index=False)

    df["isin"] = df["isin"].astype(str).str.strip().str.upper()
    return df
