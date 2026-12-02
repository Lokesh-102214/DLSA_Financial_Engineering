"""Download and normalize NSE Capital Market (CM) & Derivatives (FO) Bhavcopies (Legacy + UDiFF)."""

from __future__ import annotations

import io
import logging
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from data.http_client import NseHttpClient

logger = logging.getLogger(__name__)

UDIFF_TRANSITION_DATE = date(2024, 7, 8)
FO_LAUNCH_DATE = date(2001, 11, 9)
INDEX_CLOSE_ARCHIVE_START = date(2013, 1, 1)
SEC_LIST_ARCHIVE_START = date(2019, 1, 1)


def cm_bhavcopy_url(trade_date: date, archives_url: str = "https://nsearchives.nseindia.com") -> str:
    """Return official NSE CM Bhavcopy zip URL for a given date (Legacy vs UDiFF)."""
    base = archives_url.rstrip("/")
    if trade_date >= UDIFF_TRANSITION_DATE:
        ymd = trade_date.strftime("%Y%m%d")
        return f"{base}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
    mon = trade_date.strftime("%b").upper()
    yyyy = trade_date.strftime("%Y")
    ddmonyyyy = trade_date.strftime("%d") + mon + yyyy
    return f"{base}/content/historical/EQUITIES/{yyyy}/{mon}/cm{ddmonyyyy}bhav.csv.zip"


def fo_bhavcopy_url(trade_date: date, archives_url: str = "https://nsearchives.nseindia.com") -> str:
    """Return official NSE FO Bhavcopy zip URL for a given date (Legacy vs UDiFF)."""
    base = archives_url.rstrip("/")
    if trade_date >= UDIFF_TRANSITION_DATE:
        ymd = trade_date.strftime("%Y%m%d")
        return f"{base}/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    mon = trade_date.strftime("%b").upper()
    yyyy = trade_date.strftime("%Y")
    ddmonyyyy = trade_date.strftime("%d") + mon + yyyy
    return f"{base}/content/historical/DERIVATIVES/{yyyy}/{mon}/fo{ddmonyyyy}bhav.csv.zip"


def sec_list_url(trade_date: date, archives_url: str = "https://nsearchives.nseindia.com") -> str:
    """Return NSE daily price-band security list CSV URL."""
    return f"{archives_url.rstrip('/')}/content/equities/sec_list_{trade_date.strftime('%d%m%Y')}.csv"


def index_close_url(trade_date: date, archives_url: str = "https://nsearchives.nseindia.com") -> str:
    """Return NSE daily index close summary CSV URL."""
    return f"{archives_url.rstrip('/')}/content/indices/ind_close_all_{trade_date.strftime('%d%m%Y')}.csv"


def _read_first_csv_from_zip_bytes(
    zip_bytes: bytes,
    repair_fo_concat: bool = False,
) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("Zip archive contains no CSV files")
        raw_bytes = zf.read(csv_names[0])

    try:
        return pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except pd.errors.ParserError:
        if not repair_fo_concat:
            raise
        text = raw_bytes.decode("utf-8", errors="replace")
        # Legacy 2002-2003 FO Bhavcopies occasionally lack a newline between concatenated rows
        repaired = re.sub(r",(FUTSTK|OPTSTK|FUTIDX|OPTIDX|STF|STO|IDF|IDO),", r"\n\1,", text)
        return pd.read_csv(io.StringIO(repaired), low_memory=False, on_bad_lines="warn")


def parse_cm_bhavcopy_bytes(
    zip_or_csv_bytes: bytes,
    trade_date: date,
    allowed_series: Iterable[str] = ("EQ", "BE"),
    is_zip: bool = True,
) -> pd.DataFrame:
    """Normalize Legacy (2000-2024) or UDiFF (2024+) CM Bhavcopy into a unified schema."""
    if is_zip:
        df = _read_first_csv_from_zip_bytes(zip_or_csv_bytes)
    else:
        df = pd.read_csv(io.BytesIO(zip_or_csv_bytes), low_memory=False)

    df.columns = [str(c).strip() for c in df.columns]
    cols_upper = {c.upper(): c for c in df.columns}
    is_udiff = "TCKRSYMB" in cols_upper and "CLSPRIC" in cols_upper

    if is_udiff:
        col_map = {
            cols_upper["TCKRSYMB"]: "symbol",
            cols_upper["SCTYSRS"]: "series",
            cols_upper.get("ISIN", ""): "isin",
            cols_upper["OPNPRIC"]: "open",
            cols_upper["HGHPRIC"]: "high",
            cols_upper["LWPRIC"]: "low",
            cols_upper["CLSPRIC"]: "close",
            cols_upper.get("LASTPRIC", ""): "last",
            cols_upper["PRVSCLSGPRIC"]: "prev_close",
            cols_upper["TTLTRADGVOL"]: "volume",
            cols_upper["TTLTRFVAL"]: "traded_val",
            cols_upper.get("TTLNBOFTXSEXCTD", ""): "total_trades",
        }
    else:
        col_map = {
            cols_upper["SYMBOL"]: "symbol",
            cols_upper["SERIES"]: "series",
            cols_upper.get("ISIN", ""): "isin",
            cols_upper["OPEN"]: "open",
            cols_upper["HIGH"]: "high",
            cols_upper["LOW"]: "low",
            cols_upper["CLOSE"]: "close",
            cols_upper.get("LAST", ""): "last",
            cols_upper["PREVCLOSE"]: "prev_close",
            cols_upper["TOTTRDQTY"]: "volume",
            cols_upper["TOTTRDVAL"]: "traded_val",
            cols_upper.get("TOTALTRADES", ""): "total_trades",
        }

    col_map = {k: v for k, v in col_map.items() if k}
    out = df[list(col_map.keys())].rename(columns=col_map).copy()

    for optional_str in ("isin",):
        if optional_str not in out.columns:
            out[optional_str] = pd.NA
    for optional_num in ("last", "total_trades"):
        if optional_num not in out.columns:
            out[optional_num] = pd.NA

    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    out["series"] = out["series"].astype(str).str.strip().str.upper()
    out["isin"] = (
        out["isin"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA, "<NA>": pd.NA})
    )

    allowed = {s.upper() for s in allowed_series}
    if allowed:
        out = out[out["series"].isin(allowed)]

    out["date"] = pd.Timestamp(trade_date).normalize()
    num_cols = ["open", "high", "low", "close", "last", "prev_close", "volume", "traded_val", "total_trades"]
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    ordered = [
        "date",
        "symbol",
        "series",
        "isin",
        "open",
        "high",
        "low",
        "close",
        "last",
        "prev_close",
        "volume",
        "traded_val",
        "total_trades",
    ]
    return out[ordered].reset_index(drop=True)


def parse_fo_bhavcopy_bytes(
    zip_or_csv_bytes: bytes,
    trade_date: date,
    is_zip: bool = True,
) -> pd.DataFrame:
    """Extract unique F&O-eligible stock underlyings from Legacy or UDiFF FO Bhavcopy."""
    if is_zip:
        df = _read_first_csv_from_zip_bytes(zip_or_csv_bytes, repair_fo_concat=True)
    else:
        try:
            df = pd.read_csv(io.BytesIO(zip_or_csv_bytes), low_memory=False)
        except pd.errors.ParserError:
            text = zip_or_csv_bytes.decode("utf-8", errors="replace")
            repaired = re.sub(r",(FUTSTK|OPTSTK|FUTIDX|OPTIDX|STF|STO|IDF|IDO),", r"\n\1,", text)
            df = pd.read_csv(io.StringIO(repaired), low_memory=False, on_bad_lines="warn")

    df.columns = [str(c).strip() for c in df.columns]
    cols_upper = {c.upper(): c for c in df.columns}
    is_udiff = "FININSTRMTP" in cols_upper and "TCKRSYMB" in cols_upper

    if is_udiff:
        inst_col = cols_upper["FININSTRMTP"]
        sym_col = cols_upper["TCKRSYMB"]
        df = df[df[inst_col].astype(str).str.strip().str.upper() == "STF"]
        symbols = df[sym_col].astype(str).str.strip().str.upper().dropna().unique()
    else:
        inst_col = cols_upper["INSTRUMENT"]
        sym_col = cols_upper["SYMBOL"]
        df = df[df[inst_col].astype(str).str.strip().str.upper() == "FUTSTK"]
        symbols = df[sym_col].astype(str).str.strip().str.upper().dropna().unique()

    return pd.DataFrame(
        {
            "date": pd.Timestamp(trade_date).normalize(),
            "symbol": sorted(symbols),
            "is_fno": True,
        }
    )


def _download_or_load_cached(
    http: NseHttpClient,
    url: str,
    cache_path: Path,
    overwrite: bool = False,
) -> bytes | None:
    """Download URL into cache_path or return None for cached 404 holiday markers."""
    holiday_marker = cache_path.with_suffix(cache_path.suffix + ".404")
    if not overwrite:
        if holiday_marker.exists():
            return None
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path.read_bytes()

    content = http.fetch_bytes(url, use_nse_cookies=False, allow_404=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        holiday_marker.write_text("404\n", encoding="utf-8")
        return None
    if holiday_marker.exists():
        holiday_marker.unlink()
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(cache_path)
    return content


def _fetch_single_day(
    trade_date: date,
    cfg: dict,
    http: NseHttpClient,
    overwrite: bool = False,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    raw_root = Path(cfg["paths"]["raw_dir"])
    archives = cfg["nse"]["archives_url"]
    allowed_series = tuple(cfg["nse"].get("allowed_series", ["EQ", "BE"]))
    ymd = trade_date.strftime("%Y%m%d")
    yyyy = trade_date.strftime("%Y")

    cm_cache = raw_root / "cm_bhav" / yyyy / f"cm_{ymd}.csv.zip"
    cm_bytes = _download_or_load_cached(http, cm_bhavcopy_url(trade_date, archives), cm_cache, overwrite)
    if cm_bytes is None:
        return None, None, None, None

    cm_df = parse_cm_bhavcopy_bytes(cm_bytes, trade_date, allowed_series=allowed_series, is_zip=True)

    fo_df = None
    if trade_date >= FO_LAUNCH_DATE:
        try:
            fo_cache = raw_root / "fo_bhav" / yyyy / f"fo_{ymd}.csv.zip"
            fo_bytes = _download_or_load_cached(http, fo_bhavcopy_url(trade_date, archives), fo_cache, overwrite)
            fo_df = parse_fo_bhavcopy_bytes(fo_bytes, trade_date, is_zip=True) if fo_bytes is not None else None
        except Exception as exc:
            logger.warning("Failed fetching/parsing FO Bhavcopy for %s: %s", ymd, exc)

    sec_df = None
    if cfg["nse"].get("fetch_sec_list", False) and trade_date >= SEC_LIST_ARCHIVE_START:
        sec_cache = raw_root / "sec_list" / yyyy / f"sec_list_{ymd}.csv"
        sec_bytes = _download_or_load_cached(http, sec_list_url(trade_date, archives), sec_cache, overwrite)
        if sec_bytes is not None:
            try:
                from data.nse_masters import parse_sec_list_csv

                sec_df = parse_sec_list_csv(sec_cache, trade_date)
            except Exception as exc:
                logger.warning("Failed parsing sec_list for %s: %s", ymd, exc)

    idx_df = None
    if cfg["nse"].get("fetch_index_close", False) and trade_date >= INDEX_CLOSE_ARCHIVE_START:
        idx_cache = raw_root / "index_close" / yyyy / f"ind_close_{ymd}.csv"
        idx_bytes = _download_or_load_cached(http, index_close_url(trade_date, archives), idx_cache, overwrite)
        if idx_bytes is not None:
            try:
                from data.nse_masters import parse_index_close_csv

                idx_df = parse_index_close_csv(idx_cache)
            except Exception as exc:
                logger.warning("Failed parsing index_close for %s: %s", ymd, exc)

    return cm_df, fo_df, sec_df, idx_df


def download_bhavcopy_range(
    cfg: dict,
    start_date: str | date,
    end_date: str | date,
    client: NseHttpClient | None = None,
    overwrite: bool = False,
) -> dict[str, list[Path]]:
    """Download CM + FO Bhavcopies across business days and save yearly Parquet shards."""
    start_ts = pd.Timestamp(start_date).date()
    end_ts = pd.Timestamp(end_date).date()
    bdays = [d.date() for d in pd.bdate_range(start_ts, end_ts)]
    if not bdays:
        return {"cm_shards": [], "fo_shards": [], "sec_shards": [], "index_shards": []}

    http = client or NseHttpClient(
        base_url=cfg["nse"]["base_url"],
        request_delay=float(cfg["nse"].get("request_delay_seconds", 0.35)),
        timeout=int(cfg["nse"].get("timeout_seconds", 20)),
        max_retries=int(cfg["nse"].get("max_retries", 4)),
    )
    interim_dir = Path(cfg["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    workers = int(cfg["nse"].get("download_workers", 4))

    by_year: dict[int, list[date]] = {}
    for d in bdays:
        by_year.setdefault(d.year, []).append(d)

    cm_shards: list[Path] = []
    fo_shards: list[Path] = []
    sec_shards: list[Path] = []
    index_shards: list[Path] = []

    for year, dates_in_year in sorted(by_year.items()):
        cm_frames: list[pd.DataFrame] = []
        fo_frames: list[pd.DataFrame] = []
        sec_frames: list[pd.DataFrame] = []
        idx_frames: list[pd.DataFrame] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_fetch_single_day, d, cfg, http, overwrite): d for d in dates_in_year}
            for fut in as_completed(futs):
                d = futs[fut]
                try:
                    cm_df, fo_df, sec_df, idx_df = fut.result()
                    if cm_df is not None and not cm_df.empty:
                        cm_frames.append(cm_df)
                    if fo_df is not None and not fo_df.empty:
                        fo_frames.append(fo_df)
                    if sec_df is not None and not sec_df.empty:
                        sec_frames.append(sec_df)
                    if idx_df is not None and not idx_df.empty:
                        idx_frames.append(idx_df)
                except Exception as exc:
                    logger.error("Error fetching Bhavcopy for %s: %s", d, exc)

        if cm_frames:
            cm_year = pd.concat(cm_frames, ignore_index=True).sort_values(["date", "symbol"])
            p_cm = interim_dir / f"cm_bhav_{year}.parquet"
            cm_year.to_parquet(p_cm, index=False)
            cm_shards.append(p_cm)
            logger.info("Year %d CM Bhavcopy: %d rows across %d days -> %s",
                        year, len(cm_year), cm_year["date"].nunique(), p_cm.name)

        if fo_frames:
            fo_year = pd.concat(fo_frames, ignore_index=True).sort_values(["date", "symbol"])
            p_fo = interim_dir / f"fo_eligible_{year}.parquet"
            fo_year.to_parquet(p_fo, index=False)
            fo_shards.append(p_fo)

        if sec_frames:
            sec_year = pd.concat(sec_frames, ignore_index=True).sort_values(["date", "symbol"])
            p_sec = interim_dir / f"sec_list_{year}.parquet"
            sec_year.to_parquet(p_sec, index=False)
            sec_shards.append(p_sec)

        if idx_frames:
            idx_year = pd.concat(idx_frames, ignore_index=True).sort_values(["date", "index_name"])
            p_idx = interim_dir / f"index_closes_{year}.parquet"
            idx_year.to_parquet(p_idx, index=False)
            index_shards.append(p_idx)

    return {"cm_shards": cm_shards, "fo_shards": fo_shards, "sec_shards": sec_shards, "index_shards": index_shards}
