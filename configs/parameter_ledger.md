# Parameter Ledger — DLSA India Replication

Source plan: `dlsa_india_plan.pdf` (Nov 5, 2026)  
Paper: Guijarro-Ordóñez, Pelger & Zanotti (`arXiv:2106.04028`)  
Reference repo (cross-check only): `gregzanotti/dlsa-public`

## 1. Pipeline & Model Settings (to cross-check against paper & repo)
| Item | Plan Value (`dlsa_india_plan.pdf`) | Status / Source |
|---|---|---|
| Residual regression window | ~60 trading days, rolling ($s \in [t-60, t-1]$) | Slide 5, Slide 9 |
| Signal lookback $L$ | ~30 days of cumulative residuals | Slide 5, Slide 10 |
| Training window / retrain | ~4 years (~1,000 trading days), retrained yearly | Slide 5, Slide 13 |
| Objective | Annualised net-of-cost Sharpe ratio (+ optional turnover penalty) | Slide 5, Slide 11 |
| Weight normalisation | Cross-sectional $\sum_i |w_{i,t}| = 1$ (unit gross; optional dollar-neutral) | Slide 5, Slide 11 |
| Transaction-cost grid | 0, 5, 10 bps one-way + realistic India schedule | Slide 5, Slide 12 |
| Execution / holding period | 1 trading day close-to-close (ablate next-day open) | Slide 11, Slide 16 |
| Universe sizes (India) | Top 300 / 500 / 1000 by lagged liquidity (or market cap) | Slide 8, Slide 16 |

## 2. India Data Conventions (Verified against Live Official Sources)
| Dataset | Verified Source & Format | Units / Notes |
|---|---|---|
| **IIMA Factors** | `faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/` (Survivorship-Bias Adjusted daily CSV) | Starts Oct 1993; verify latest end date on download; convert `%` to decimal simple returns. |
| **NSE CM Bhavcopy (Legacy)** | `nsearchives.nseindia.com/content/historical/EQUITIES/YYYY/MON/cmDDMONYYYYbhav.csv.zip` | Used through 2024-07-05. Early 2000s files omit `ISIN` and `TOTALTRADES`. |
| **NSE CM Bhavcopy (UDiFF)** | `nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip` | Used from 2024-07-08 onwards (`TckrSymb`, `SctySrs`, `ClsPric`, `TtlTrfVal`, `ISIN`). |
| **NSE FO Bhavcopy** | Legacy `foDDMONYYYYbhav.csv.zip` (`INSTRUMENT='FUTSTK'`); UDiFF `BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip` (`FinInstrmTp='STF'`) | Point-in-time daily historical F&O eligibility mask. |
| **NSE Corporate Actions** | `nseindia.com/api/corporates-corporateActions?index=equities&from_date=...&to_date=...` | Verified back to 2001; includes `isin`, `exDate`, `subject` (splits, bonuses, dividends, rights). |
| **NSE Masters** | `EQUITY_L.csv`, `symbolchange.csv`, `sec_list_DDMMYYYY.csv`, `ind_close_all_DDMMYYYY.csv` | ISIN resolution, renames, daily price bands, index closes. |
