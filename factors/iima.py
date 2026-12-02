"""Download, validate, and align IIMA Indian Fama-French-Momentum daily factors."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from data.http_client import NseHttpClient

logger = logging.getLogger(__name__)


def discover_iima_daily_url(
    index_url: str,
    prefer_survivorship_adjusted: bool = True,
    client: NseHttpClient | None = None,
) -> str:
    """Scrape the IIMA data library page to find the latest daily four-factor CSV URL."""
    http = client or NseHttpClient(request_delay=0.0)
    raw = http.fetch_bytes(index_url, use_nse_cookies=False, allow_404=False)
    if raw is None:
        raise RuntimeError(f"Empty response from {index_url}")

    soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "html.parser")
    candidates: list[str] = []
    for anchor in soup.find_all("a"):
        href = (anchor.get("href") or "").strip()
        if "fourfactors" in href.lower() and "daily" in href.lower() and href.lower().endswith(".csv"):
            candidates.append(urljoin(index_url, href))

    if not candidates:
        raise RuntimeError(f"Could not locate daily FourFactors CSV link on {index_url}")

    if prefer_survivorship_adjusted:
        adj = [u for u in candidates if "survivorship" in u.lower()]
        if adj:
            return adj[0]
    else:
        unadj = [u for u in candidates if "survivorship" not in u.lower()]
        if unadj:
            return unadj[0]
    return candidates[0]


def parse_iima_factors_csv(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Parse an IIMA daily factor CSV into decimal simple returns indexed by trading date.

    Returns:
        df: DataFrame with columns ['date', 'smb', 'hml', 'wml', 'rm_rf', 'rf', 'rm']
            where all return columns are in decimal units (e.g. 0.01 = 1%).
        metadata: Detected unit convention and column mapping.
    """
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    date_col = next((c for c in df.columns if c.lower() in ("date", "dates")), df.columns[0])
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"])

    col_map: dict[str, str] = {}
    for col in df.columns:
        low = col.lower().replace(" ", "")
        if low == "smb":
            col_map[col] = "smb"
        elif low == "hml":
            col_map[col] = "hml"
        elif low in ("wml", "mom", "umd"):
            col_map[col] = "wml"
        elif low in ("rf", "r_f"):
            col_map[col] = "rf"
        elif low in ("mf", "rm-rf", "mkt-rf", "mrp", "mktrf"):
            col_map[col] = "rm_rf"
        elif low in ("rm", "mkt"):
            col_map[col] = "rm"

    df = df.rename(columns=col_map)
    expected = ["smb", "hml", "wml", "rf"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected IIMA columns {missing}. Found: {list(df.columns)}")

    factor_cols = [c for c in ["smb", "hml", "wml", "rm_rf", "rf", "rm"] if c in df.columns]
    for c in factor_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Determine units: IIMA publishes factors in percent (e.g., 1.25 = 1.25%).
    # Check 99th percentile absolute daily market excess / factor return.
    probe_col = "rm_rf" if "rm_rf" in df.columns else "smb"
    q99 = float(df[probe_col].abs().quantile(0.99))
    if q99 > 0.5:
        unit_detected = "percent"
        df[factor_cols] = df[factor_cols] / 100.0
    else:
        unit_detected = "decimal"

    if "rm_rf" not in df.columns and "rm" in df.columns:
        df["rm_rf"] = df["rm"] - df["rf"]
    if "rm" not in df.columns and "rm_rf" in df.columns:
        df["rm"] = df["rm_rf"] + df["rf"]

    ordered = ["date", "rm_rf", "smb", "hml", "wml", "rf", "rm"]
    df = df[[c for c in ordered if c in df.columns]].reset_index(drop=True)

    metadata = {
        "unit_detected": unit_detected,
        "q99_raw_abs": f"{q99:.6f}",
        "min_date": df["date"].min().strftime("%Y-%m-%d"),
        "max_date": df["date"].max().strftime("%Y-%m-%d"),
        "rows": str(len(df)),
    }
    return df, metadata


def download_and_process_iima(
    cfg: dict,
    client: NseHttpClient | None = None,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Download the IIMA daily factor CSV, validate units, save Parquet & metadata manifest."""
    iima_cfg = cfg["iima"]
    raw_dir = Path(cfg["paths"]["raw_dir"]) / "iima"
    proc_dir = Path(cfg["paths"]["processed_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    http = client or NseHttpClient(request_delay=0.0)
    try:
        url = discover_iima_daily_url(
            iima_cfg["index_url"],
            prefer_survivorship_adjusted=bool(iima_cfg.get("prefer_survivorship_adjusted", True)),
            client=http,
        )
    except Exception as exc:
        logger.warning("Could not scrape IIMA index (%s); using fallback URL", exc)
        url = iima_cfg["fallback_url"]

    filename = url.rstrip("/").split("/")[-1]
    raw_csv = raw_dir / filename
    http.download_to_file(url, raw_csv, overwrite=overwrite, use_nse_cookies=False, allow_404=False)

    df, parse_meta = parse_iima_factors_csv(raw_csv)
    parquet_path = proc_dir / "iima_factors.parquet"
    df.to_parquet(parquet_path, index=False)

    manifest = {
        "source_url": url,
        "raw_file": str(raw_csv),
        "parquet_file": str(parquet_path),
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **parse_meta,
    }
    manifest_path = raw_dir / "iima_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return df, manifest


def align_factors_to_calendar(
    factors_df: pd.DataFrame,
    trading_dates: pd.Series | pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict]:
    """Inner-join IIMA factors to NSE equity trading calendar and log date gaps."""
    cal = pd.Series(pd.DatetimeIndex(pd.to_datetime(trading_dates)).normalize().unique()).sort_values()
    factor_dates = pd.Series(pd.DatetimeIndex(pd.to_datetime(factors_df["date"])).normalize().unique()).sort_values()

    cal_set = set(cal)
    fac_set = set(factor_dates)
    common = sorted(cal_set & fac_set)

    # Report gaps strictly inside the overlapping span
    if common:
        span_start, span_end = common[0], common[-1]
        in_span_cal = {d for d in cal_set if span_start <= d <= span_end}
        in_span_fac = {d for d in fac_set if span_start <= d <= span_end}
        missing_in_factors = sorted(in_span_cal - in_span_fac)
        missing_in_nse = sorted(in_span_fac - in_span_cal)
    else:
        missing_in_factors, missing_in_nse = [], []

    aligned = factors_df[factors_df["date"].isin(common)].sort_values("date").reset_index(drop=True)
    report = {
        "nse_dates_total": len(cal_set),
        "factor_dates_total": len(fac_set),
        "aligned_dates": len(common),
        "aligned_start": common[0].strftime("%Y-%m-%d") if common else None,
        "aligned_end": common[-1].strftime("%Y-%m-%d") if common else None,
        "nse_dates_missing_in_factors_in_span": [d.strftime("%Y-%m-%d") for d in missing_in_factors[:25]],
        "nse_dates_missing_in_factors_count": len(missing_in_factors),
        "factor_dates_missing_in_nse_count": len(missing_in_nse),
    }
    return aligned, report
