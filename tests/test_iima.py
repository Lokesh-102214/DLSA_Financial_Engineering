"""Unit tests for IIMA factor parsing and trading-calendar alignment."""

from __future__ import annotations

import pandas as pd
import pytest

from factors.iima import align_factors_to_calendar, parse_iima_factors_csv


def test_parse_iima_percent_conversion(tmp_path) -> None:
    csv_path = tmp_path / "iima_daily.csv"
    csv_path.write_text(
        "Date,SMB,HML,WML,MF,RF\n"
        "2024-01-01,0.50,-0.25,1.10,0.80,0.02\n"
        "2024-01-02,-1.20,0.40,0.30,-0.60,0.02\n"
        "2024-01-03,0.10,0.15,-0.50,0.95,0.02\n",
        encoding="utf-8",
    )
    df, meta = parse_iima_factors_csv(csv_path)
    assert meta["unit_detected"] == "percent"
    assert list(df.columns) == ["date", "rm_rf", "smb", "hml", "wml", "rf", "rm"]
    assert df.loc[0, "smb"] == pytest.approx(0.0050)
    assert df.loc[0, "rm_rf"] == pytest.approx(0.0080)
    assert df.loc[0, "rf"] == pytest.approx(0.0002)
    assert df.loc[0, "rm"] == pytest.approx(0.0082)


def test_align_factors_inner_join_and_gap_report() -> None:
    factors = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]),
            "rm_rf": [0.01, -0.01, 0.005],
            "smb": [0.0, 0.0, 0.0],
            "hml": [0.0, 0.0, 0.0],
            "wml": [0.0, 0.0, 0.0],
            "rf": [0.0002, 0.0002, 0.0002],
        }
    )
    nse_dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    aligned, report = align_factors_to_calendar(factors, nse_dates)

    assert len(aligned) == 3
    assert report["aligned_end"] == "2024-01-04"
    assert report["nse_dates_missing_in_factors_count"] == 1
    assert report["nse_dates_missing_in_factors_in_span"] == ["2024-01-03"]
