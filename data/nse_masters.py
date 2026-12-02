"""Download and parse NSE master tables (EQUITY_L, symbolchange, sec_list, index closes)."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from data.http_client import NseHttpClient

logger = logging.getLogger(__name__)


def parse_equity_list_csv(csv_path: str | Path) -> pd.DataFrame:
    """Parse NSE EQUITY_L.csv into standardized active security master table."""
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().upper() for c in df.columns]
    rename_map = {
        "SYMBOL": "symbol",
        "NAME OF COMPANY": "company_name",
        "SERIES": "series",
        "DATE OF LISTING": "listing_date",
        "PAID UP VALUE": "paid_up_value",
        "MARKET LOT": "market_lot",
        "ISIN NUMBER": "isin",
        "FACE VALUE": "face_value",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    for col in ("symbol", "series", "isin", "company_name"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "listing_date" in df.columns:
        df["listing_date"] = pd.to_datetime(df["listing_date"], format="%d-%b-%Y", errors="coerce")
    return df


def parse_symbol_change_csv(csv_path: str | Path) -> pd.DataFrame:
    """Parse NSE symbolchange.csv mapping historical ticker renames."""
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().upper() for c in df.columns]
    rename_map = {
        "NAME OF THE COMPANY": "company_name",
        "OLD SYMBOL": "old_symbol",
        "NEW SYMBOL": "new_symbol",
        "EFFECTIVE DATE": "effective_date",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    for col in ("company_name", "old_symbol", "new_symbol"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
    if "effective_date" in df.columns:
        parsed_dt = pd.to_datetime(df["effective_date"], format="%d-%b-%Y", errors="coerce")
        if parsed_dt.isna().any():
            fallback_dt = pd.to_datetime(df["effective_date"], format="mixed", dayfirst=True, errors="coerce")
            parsed_dt = parsed_dt.fillna(fallback_dt)
        df["effective_date"] = parsed_dt.dt.normalize()
    df = df.dropna(subset=["old_symbol", "new_symbol", "effective_date"]).sort_values("effective_date")
    return df.reset_index(drop=True)


def parse_sec_list_csv(csv_path: str | Path, trade_date: date) -> pd.DataFrame:
    """Parse NSE sec_list_DDMMYYYY.csv containing daily price band limits."""
    try:
        df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["date", "symbol", "series", "band_pct"])
    if df.empty:
        return pd.DataFrame(columns=["date", "symbol", "series", "band_pct"])
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Symbol": "symbol", "Series": "series", "Band": "band"})
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["series"] = df["series"].astype(str).str.strip().str.upper()
    df["band_pct"] = pd.to_numeric(df["band"], errors="coerce") / 100.0
    df["date"] = pd.Timestamp(trade_date).normalize()
    return df[["date", "symbol", "series", "band_pct"]]


def parse_index_close_csv(csv_path: str | Path) -> pd.DataFrame:
    """Parse NSE ind_close_all_DDMMYYYY.csv daily index summary."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    rename_map = {
        "Index Name": "index_name",
        "Index Date": "date",
        "Open Index Value": "open",
        "High Index Value": "high",
        "Low Index Value": "low",
        "Closing Index Value": "close",
        "Points Change": "points_change",
        "Change(%)": "pct_change",
        "Volume": "volume",
        "Turnover (Rs. Cr.)": "turnover_cr",
        "P/E": "pe",
        "P/B": "pb",
        "Div Yield": "div_yield",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    df["index_name"] = df["index_name"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce").dt.normalize()
    num_cols = ["open", "high", "low", "close", "points_change", "pct_change", "volume", "turnover_cr", "pe", "pb", "div_yield"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.Series(dtype="float64")
    ordered = ["date", "index_name", *num_cols]
    return df[ordered].dropna(subset=["date", "close"]).reset_index(drop=True)


def download_nse_masters(
    cfg: dict,
    client: NseHttpClient | None = None,
    overwrite: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download EQUITY_L.csv and symbolchange.csv from NSE archives and save to interim Parquet."""
    archives = cfg["nse"]["archives_url"].rstrip("/")
    raw_dir = Path(cfg["paths"]["raw_dir"]) / "masters"
    interim_dir = Path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    http = client or NseHttpClient(
        base_url=cfg["nse"]["base_url"],
        request_delay=float(cfg["nse"].get("request_delay_seconds", 0.35)),
        timeout=int(cfg["nse"].get("timeout_seconds", 20)),
        max_retries=int(cfg["nse"].get("max_retries", 4)),
    )

    eq_path = http.download_to_file(
        f"{archives}/content/equities/EQUITY_L.csv",
        raw_dir / "EQUITY_L.csv",
        overwrite=overwrite,
        allow_404=False,
    )
    sc_path = http.download_to_file(
        f"{archives}/content/equities/symbolchange.csv",
        raw_dir / "symbolchange.csv",
        overwrite=overwrite,
        allow_404=False,
    )

    eq_df = parse_equity_list_csv(eq_path)
    sc_df = parse_symbol_change_csv(sc_path)
    eq_df.to_parquet(interim_dir / "equity_master.parquet", index=False)
    sc_df.to_parquet(interim_dir / "symbol_changes.parquet", index=False)
    logger.info("Saved NSE masters: %d equities, %d symbol changes", len(eq_df), len(sc_df))
    return {"equity_master": eq_df, "symbol_changes": sc_df}
