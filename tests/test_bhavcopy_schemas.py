"""Unit tests for NSE CM/FO Bhavcopy URL generation and Legacy/UDiFF schema normalization."""

from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd

from data.nse_bhavcopy import (
    cm_bhavcopy_url,
    fo_bhavcopy_url,
    parse_cm_bhavcopy_bytes,
    parse_fo_bhavcopy_bytes,
)


def _zip_csv(filename: str, csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_text)
    return buf.getvalue()


def test_bhavcopy_url_udiff_transition() -> None:
    d_leg = date(2024, 7, 5)
    d_udiff = date(2024, 7, 8)
    assert cm_bhavcopy_url(d_leg).endswith("/2024/JUL/cm05JUL2024bhav.csv.zip")
    assert cm_bhavcopy_url(d_udiff).endswith("/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip")
    assert fo_bhavcopy_url(d_leg).endswith("/2024/JUL/fo05JUL2024bhav.csv.zip")
    assert fo_bhavcopy_url(d_udiff).endswith("/content/fo/BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip")


def test_parse_legacy_2001_cm_without_isin() -> None:
    csv_text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,\n"
        "RELIANCE,EQ,340.0,348.0,339.0,345.5,345.0,340.0,100000,34550000.0,02-JAN-2001,\n"
        "GOVTBOND,GS,101.0,101.0,101.0,101.0,101.0,100.5,100,10100.0,02-JAN-2001,\n"
    )
    raw = _zip_csv("cm02JAN2001bhav.csv", csv_text)
    df = parse_cm_bhavcopy_bytes(raw, date(2001, 1, 2), allowed_series=("EQ", "BE"), is_zip=True)
    assert len(df) == 1
    assert df.loc[0, "symbol"] == "RELIANCE"
    assert pd.isna(df.loc[0, "isin"])
    assert df.loc[0, "close"] == 345.5


def test_parse_udiff_cm_and_fo() -> None:
    cm_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
        "OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd\n"
        "2025-01-02,2025-01-02,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,1210,1225,1205,1220,1219,1211,500000,610000000,12000\n"
        "2025-01-02,2025-01-02,CM,NSE,DEB,9999,INE999Z01011,XYZDEB,N1,100,100,100,100,100,100,10,1000,1\n"
    )
    cm_df = parse_cm_bhavcopy_bytes(_zip_csv("udiff_cm.csv", cm_csv), date(2025, 1, 2), is_zip=True)
    assert len(cm_df) == 1
    assert cm_df.loc[0, "isin"] == "INE002A01018"
    assert cm_df.loc[0, "close"] == 1220.0

    fo_csv = (
        "TradDt,FinInstrmTp,TckrSymb\n"
        "2025-01-02,STF,RELIANCE\n"
        "2025-01-02,STF,RELIANCE\n"
        "2025-01-02,STO,RELIANCE\n"
        "2025-01-02,IDF,NIFTY\n"
    )
    fo_df = parse_fo_bhavcopy_bytes(_zip_csv("udiff_fo.csv", fo_csv), date(2025, 1, 2), is_zip=True)
    assert list(fo_df["symbol"]) == ["RELIANCE"]
    assert bool(fo_df.loc[0, "is_fno"]) is True


def test_parse_legacy_fo_concatenated_lines_and_index_dashes(tmp_path) -> None:
    from data.nse_masters import parse_index_close_csv

    fo_csv = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,\n"
        "OPTSTK,BAJAJAUTO,30-May-2002,440,CA,0,0,0,46.65,66.2,0,0,0,0,19-MAR-2002,FUTSTK,INFOSYSTCH,25-Apr-2002,0,XX,3500,3600,3480,3550,3550,10,100,50,0,19-MAR-2002,\n"
    )
    fo_df = parse_fo_bhavcopy_bytes(_zip_csv("fo19MAR2002bhav.csv", fo_csv), date(2002, 3, 19), is_zip=True)
    assert list(fo_df["symbol"]) == ["INFOSYSTCH"]

    idx_path = tmp_path / "ind_close.csv"
    idx_path.write_text(
        "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield\n"
        "Nifty 50,01-01-2014,6300,6320,6280,6301.65,-, -,1000,500,18.2,3.1,1.4\n",
        encoding="utf-8",
    )
    idx_df = parse_index_close_csv(idx_path)
    assert pd.api.types.is_float_dtype(idx_df["points_change"])
    assert pd.api.types.is_float_dtype(idx_df["pct_change"])
    assert pd.isna(idx_df.loc[0, "pct_change"])
