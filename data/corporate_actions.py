"""Fetch, parse, audit, and apply NSE corporate actions (splits, bonuses, dividends)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from data.http_client import NseHttpClient

logger = logging.getLogger(__name__)

_SPLIT_RE = re.compile(
    r"(?:fv\s*spl(?:it)?|face\s*value\s*spl(?:it)?|split|sub[-\s]*division).*?"
    r"(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)\s*/?-?\s*(?:per\s*share\s*)?to\s*"
    r"(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_BONUS_RE = re.compile(r"\bbon(?:us)?[\s:-]*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", flags=re.IGNORECASE)
_DIV_RS_RE = re.compile(
    r"(?:interim|final|special|annual|spl|fin)?\s*(?:div(?:i?dend|idned|diend)?)\s*[-.:/@\s]*?"
    r"(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_DIV_PCT_RE = re.compile(
    r"(?:interim|final|special|annual|spl|fin)?\s*(?:div(?:i?dend|idned|diend)?)\s*[-.:/@\s]*?(\d+(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_COMPLEX_RE = re.compile(r"\b(rights?|demerger|merger|amalgamation|consolidation|reduction)\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ParsedAction:
    price_factor: float      # Multiply historical prices before ex-date by this (< 1 for splits/bonuses)
    cash_dividend: float     # Cash dividend per share in raw ex-date INR
    action_type: str
    needs_review: bool


def parse_corporate_action_subject(subject: str, face_value: float | None = None) -> ParsedAction:
    """Parse an NSE corporate action subject string into split/bonus factor and cash dividend."""
    if not subject:
        return ParsedAction(1.0, 0.0, "other", False)

    price_factor = 1.0
    cash_div = 0.0
    types: list[str] = []
    needs_review = False

    for m in _SPLIT_RE.finditer(subject):
        old_fv, new_fv = float(m.group(1)), float(m.group(2))
        if old_fv > 0 and new_fv > 0 and old_fv != new_fv:
            price_factor *= new_fv / old_fv
            types.append("split")

    for m in _BONUS_RE.finditer(subject):
        new_shares, held_shares = float(m.group(1)), float(m.group(2))
        if new_shares > 0 and held_shares > 0:
            price_factor *= held_shares / (held_shares + new_shares)
            types.append("bonus")
            if new_shares / held_shares > 20 or held_shares / new_shares > 20:
                needs_review = True

    for m in _DIV_RS_RE.finditer(subject):
        cash_div += float(m.group(1))
        types.append("dividend")

    if cash_div == 0.0:
        for m in _DIV_PCT_RE.finditer(subject):
            pct = float(m.group(1))
            if face_value is not None and face_value > 0:
                cash_div += face_value * (pct / 100.0)
                types.append("dividend_pct")
            else:
                needs_review = True
                types.append("dividend_pct_nofv")

    if _COMPLEX_RE.search(subject):
        needs_review = True
        types.append("complex")

    action_type = "+".join(dict.fromkeys(types)) if types else "other"
    return ParsedAction(price_factor=price_factor, cash_dividend=cash_div, action_type=action_type, needs_review=needs_review)


def fetch_corporate_actions_range(
    cfg: dict,
    start_date: str | date,
    end_date: str | date,
    client: NseHttpClient | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Fetch NSE equity corporate actions in chunks and parse into structured DataFrame."""
    base_url = cfg["nse"]["base_url"].rstrip("/")
    raw_dir = Path(cfg["paths"]["raw_dir"]) / "corp_actions"
    interim_dir = Path(cfg["paths"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    http = client or NseHttpClient(
        base_url=base_url,
        request_delay=float(cfg["nse"].get("request_delay_seconds", 0.35)),
        timeout=int(cfg["nse"].get("timeout_seconds", 20)),
        max_retries=int(cfg["nse"].get("max_retries", 4)),
    )
    chunk_days = int(cfg["nse"].get("corp_actions_chunk_days", 90))
    cur = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()

    records: list[dict] = []
    while cur <= end_d:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end_d)
        cache_file = raw_dir / f"ca_{cur.strftime('%Y%m%d')}_{chunk_end.strftime('%Y%m%d')}.json"
        if cache_file.exists() and not overwrite:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            f_str = cur.strftime("%d-%m-%Y")
            t_str = chunk_end.strftime("%d-%m-%Y")
            url = f"{base_url}/api/corporates-corporateActions?index=equities&from_date={f_str}&to_date={t_str}"
            raw_bytes = http.fetch_bytes(url, use_nse_cookies=True, allow_404=False)
            payload = json.loads(raw_bytes.decode("utf-8"))
            cache_file.write_text(json.dumps(payload), encoding="utf-8")

        if isinstance(payload, list):
            records.extend(payload)
        cur = chunk_end + timedelta(days=1)

    df = parse_corporate_actions_records(records)
    df.to_parquet(interim_dir / "corporate_actions.parquet", index=False)

    audit_df = df[df["needs_review"]].copy()
    logs_dir = Path(cfg["paths"]["logs_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(logs_dir / "corporate_actions_review.csv", index=False)
    logger.info("Parsed %d corporate action rows (%d flagged for review)", len(df), len(audit_df))
    return df


def parse_corporate_actions_records(records: list[dict]) -> pd.DataFrame:
    """Convert raw NSE corporate actions JSON records into a typed, deduplicated DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=["ex_date", "isin", "symbol", "series", "subject", "face_value",
                     "price_factor", "cash_dividend", "action_type", "needs_review"]
        )

    rows = []
    for rec in records:
        ex_dt = pd.to_datetime(rec.get("exDate"), errors="coerce")
        if pd.isna(ex_dt):
            continue
        isin = str(rec.get("isin") or "").strip().upper()
        symbol = str(rec.get("symbol") or "").strip().upper()
        series = str(rec.get("series") or "").strip().upper()
        subject = str(rec.get("subject") or "").strip()
        try:
            fv = float(rec.get("faceVal")) if rec.get("faceVal") not in (None, "", "-") else None
        except (TypeError, ValueError):
            fv = None

        parsed = parse_corporate_action_subject(subject, face_value=fv)
        rows.append(
            {
                "ex_date": ex_dt.normalize(),
                "isin": isin,
                "symbol": symbol,
                "series": series,
                "subject": subject,
                "face_value": fv,
                "price_factor": parsed.price_factor,
                "cash_dividend": parsed.cash_dividend,
                "action_type": parsed.action_type,
                "needs_review": parsed.needs_review,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["ex_date", "isin", "symbol", "subject"]).sort_values(["ex_date", "isin"])
    return df.reset_index(drop=True)


def apply_corporate_actions(
    panel_df: pd.DataFrame,
    corp_actions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Apply backward split/bonus price adjustment and compute dividend-inclusive total returns.

    Notes on timing:
    - Backward price multiplier on date t equals the product of all ``price_factor`` events
      with ``ex_date > t``. This ensures ``close_adj`` matches raw close on the latest date
      and removes artificial jumps across ex-dates.
    - Total return on date t includes ``cash_dividend`` (scaled by the same multiplier at t)
      for events where ``ex_date == t`` (or the first trading day >= ex_date if ex_date is non-trading).
    """
    df = panel_df.sort_values(["isin", "date"]).copy()
    df["price_adj_factor"] = 1.0
    df["cash_div_raw"] = 0.0
    df["is_complex_ca_exdate"] = False

    if corp_actions_df is not None and not corp_actions_df.empty:
        ca = corp_actions_df[corp_actions_df["isin"].astype(str).str.len() >= 10].copy()
        if "needs_review" in ca.columns and "action_type" in ca.columns:
            complex_ca = ca[ca["action_type"].astype(str).str.contains("complex", na=False)][["isin", "ex_date"]].drop_duplicates()
        else:
            complex_ca = pd.DataFrame(columns=["isin", "ex_date"])
        ca = ca[(ca["price_factor"] != 1.0) | (ca["cash_dividend"] > 0.0)]

        if not complex_ca.empty:
            complex_ca = complex_ca.rename(columns={"ex_date": "date"})
            complex_ca["date"] = pd.to_datetime(complex_ca["date"]).dt.normalize()
            complex_ca["_cx"] = True
            df = df.merge(complex_ca, on=["isin", "date"], how="left")
            df["is_complex_ca_exdate"] = df["_cx"].eq(True)
            df = df.drop(columns=["_cx"])

        if not ca.empty:
            # Aggregate multiple actions on same (isin, ex_date)
            ca_agg = (
                ca.groupby(["isin", "ex_date"], as_index=False)
                .agg(price_factor=("price_factor", "prod"), cash_dividend=("cash_dividend", "sum"))
            )

            # Map each event ex_date onto the first trading date >= ex_date for that ISIN
            panel_dates_by_isin = df.groupby("isin")["date"].apply(np.array).to_dict()
            mapped_events: list[tuple[str, pd.Timestamp, float, float]] = []
            for row in ca_agg.itertuples(index=False):
                dates_arr = panel_dates_by_isin.get(row.isin)
                if dates_arr is None or len(dates_arr) == 0:
                    continue
                idx = int(np.searchsorted(dates_arr, np.datetime64(row.ex_date), side="left"))
                if idx < len(dates_arr):
                    mapped_events.append((row.isin, pd.Timestamp(dates_arr[idx]), float(row.price_factor), float(row.cash_dividend)))

            if mapped_events:
                ev_df = pd.DataFrame(mapped_events, columns=["isin", "date", "ev_px_factor", "ev_cash_div"])
                ev_df = (
                    ev_df.groupby(["isin", "date"], as_index=False)
                    .agg(ev_px_factor=("ev_px_factor", "prod"), ev_cash_div=("ev_cash_div", "sum"))
                )
                df = df.merge(ev_df, on=["isin", "date"], how="left")
                df["ev_px_factor"] = df["ev_px_factor"].fillna(1.0)
                df["ev_cash_div"] = df["ev_cash_div"].fillna(0.0)
                df["cash_div_raw"] = df["ev_cash_div"]

                # Backward cumulative product strictly after date t using 1D numpy/Series ops
                rev_ev = df["ev_px_factor"].iloc[::-1]
                rev_isin = df["isin"].iloc[::-1]
                rev_prod = rev_ev.groupby(rev_isin, sort=False).cumprod()
                shifted = rev_prod.groupby(rev_isin, sort=False).shift(1, fill_value=1.0)
                df["price_adj_factor"] = shifted.iloc[::-1].to_numpy(dtype="float64")
                df = df.drop(columns=["ev_px_factor", "ev_cash_div"])

    for col in ("open", "high", "low", "close"):
        df[f"{col}_adj"] = df[col] * df["price_adj_factor"]
    df["cash_div_adj"] = df["cash_div_raw"] * df["price_adj_factor"]

    prev_close_adj = df.groupby("isin", sort=False)["close_adj"].shift(1)
    df["ret_price"] = (df["close_adj"] / prev_close_adj) - 1.0
    df["ret_total"] = ((df["close_adj"] + df["cash_div_adj"]) / prev_close_adj) - 1.0
    # Open-to-open and close-to-next-open support for execution timing ablations
    df["ret_open_next_open"] = (df.groupby("isin", sort=False)["open_adj"].shift(-1) / df["open_adj"]) - 1.0
    return df
