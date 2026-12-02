"""Unit tests for corporate action parsing, return adjustment, and ISIN resolution."""

from __future__ import annotations

import pandas as pd
import pytest

from data.corporate_actions import apply_corporate_actions, parse_corporate_action_subject
from data.isin_resolver import resolve_isins


def test_parse_corporate_action_subjects() -> None:
    split = parse_corporate_action_subject("Fv Split Rs.10 To Re.1")
    assert split.price_factor == pytest.approx(0.1)
    assert "split" in split.action_type

    bonus = parse_corporate_action_subject("Bonus 1 : 1")
    assert bonus.price_factor == pytest.approx(0.5)
    assert "bonus" in bonus.action_type

    div = parse_corporate_action_subject("Interim Dividend - Rs 12 Per Share")
    assert div.price_factor == pytest.approx(1.0)
    assert div.cash_dividend == pytest.approx(12.0)

    combo = parse_corporate_action_subject("Annual General Meeting/Dividend - Rs 5 Per Share/Bonus 1:2")
    assert combo.cash_dividend == pytest.approx(5.0)
    assert combo.price_factor == pytest.approx(2.0 / 3.0)

    legacy = parse_corporate_action_subject("Fv Spl-Rs10tore1/Bon-3:2")
    assert legacy.price_factor == pytest.approx(0.1 * (2.0 / 5.0))
    assert "split" in legacy.action_type and "bonus" in legacy.action_type

    legacy_div = parse_corporate_action_subject("Agm/Div.Rs.1.20/-Pershare")
    assert legacy_div.cash_dividend == pytest.approx(1.20)


def test_apply_corporate_actions_split_and_dividend_invariance() -> None:
    # Day 1: close=100; Day 2: 2-for-1 split -> close=50 (0% return);
    # Day 3: cash dividend Rs 5 -> close=45 (0% total return, -10% price return)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "isin": ["INE001A01001"] * 3,
            "symbol": ["TEST"] * 3,
            "open": [100.0, 50.0, 45.0],
            "high": [100.0, 50.0, 45.0],
            "low": [100.0, 50.0, 45.0],
            "close": [100.0, 50.0, 45.0],
        }
    )
    ca = pd.DataFrame(
        {
            "ex_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "isin": ["INE001A01001", "INE001A01001"],
            "price_factor": [0.5, 1.0],
            "cash_dividend": [0.0, 5.0],
        }
    )
    out = apply_corporate_actions(panel, ca)
    assert out.loc[0, "close_adj"] == pytest.approx(50.0)
    assert out.loc[1, "ret_price"] == pytest.approx(0.0)
    assert out.loc[2, "ret_price"] == pytest.approx(-0.10)
    assert out.loc[2, "ret_total"] == pytest.approx(0.0)


def test_resolve_isins_across_symbol_changes() -> None:
    cm = pd.DataFrame(
        {
            "date": pd.to_datetime(["2005-01-03", "2018-01-03", "2024-01-03"]),
            "symbol": ["OLDNAME", "MIDNAME", "NEWNAME"],
            "isin": [pd.NA, pd.NA, "INE123A01016"],
        }
    )
    sc = pd.DataFrame(
        {
            "old_symbol": ["OLDNAME", "MIDNAME"],
            "new_symbol": ["MIDNAME", "NEWNAME"],
            "effective_date": pd.to_datetime(["2012-01-01", "2020-01-01"]),
        }
    )
    resolved = resolve_isins(cm, symbol_changes=sc)
    assert (resolved["isin"] == "INE123A01016").all()
