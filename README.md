# Deep Learning Statistical Arbitrage — Indian Equities (NSE + IIMA)

Implementation and empirical evaluation of **Deep Learning Statistical Arbitrage** (Guijarro-Ordóñez, Pelger & Zanotti, [`arXiv:2106.04028`](https://arxiv.org/abs/2106.04028)) on Indian equities from **2000–2025** (`in_top_1000` universe, OOS **2005–2025**), covering **Phases 0–6** end-to-end: point-in-time NSE + IIMA data pipeline, rolling GPU training up to **Causal CNN + Transformer**, **Phase 5** alpha regressions / bootstrap tests / India-specific F&O & capacity realism, and **Phase 6** systematic ablations.

---

## Pipeline Overview (Phases 0–4)

1. **Data & Point-in-Time Panel ([`data/`](data/), [`factors/`](factors/), [`configs/data_pipeline.yaml`](configs/data_pipeline.yaml))**
   - **NSE CM Bhavcopy** (Legacy `2000–2024-07-05` + UDiFF `2024-07-08–2025-12-31`), **NSE FO Bhavcopy** (daily historical F&O eligibility), **Corporate Actions** (splits, bonuses, dividends, rights), and **NSE Masters** (`EQUITY_L`, `symbolchange`, `sec_list`, `ind_close`).
   - **IIMA Indian Factors** (daily survivorship-bias-adjusted MKT, SMB, HML, WML, RF; `%` converted to decimal simple returns).
   - **Strict Lookahead Guards:** `t-1`-lagged liquidity/price filters (`in_top_300`, `in_top_500`, `in_top_1000`), circuit-band/limit-lock masking, and post-corporate-action outlier audit & winsorisation.
2. **Factor Residuals ([`residuals/factor_residuals.py`](residuals/factor_residuals.py), [`residuals/panel_tensors.py`](residuals/panel_tensors.py))**
   - Strictly backward rolling 60-day (`min_obs=45`) residual extraction (`iima_4f` OLS, `market_only` CAPM, `pca_5` rolling statistical factors, `raw_none`), yielding `T = 6,437` trading days × `N = 3,087` stocks (`4,812,128` valid stock-days; `4,460,891` active 30-day cumulative paths).
3. **Portfolio & Cost Accounting ([`portfolio/core.py`](portfolio/core.py))**
   - Cross-sectional L1 unit-gross normalization (`normalise_weights`), exact drifted weights (`w_prev * (1 + r_prev) / (1 + R_p)`), Differentiable Net Sharpe loss across `0 / 5 / 10 bps` one-way transaction costs.
4. **Signal Architectures & Rolling Trainer ([`signals/`](signals/), [`train/rolling_trainer.py`](train/rolling_trainer.py))**
   - **Phase 2 Baselines:** OU stateful thresholding ([`signals/ou.py`](signals/ou.py)), OU linear, and analytical/ridge Fourier ([`signals/fourier.py`](signals/fourier.py)).
   - **Phase 3 End-to-End Neural Models:** Trainable Fourier (`fourier_p3`), Feed-Forward Network ([`signals/ffn.py`](signals/ffn.py)), and 1-D CNN ([`signals/cnn.py`](signals/cnn.py)).
   - **Phase 4 Hybrid Sequence Model:** Causal 1-D CNN + Transformer Encoder ([`signals/cnn_transformer.py`](signals/cnn_transformer.py)) with time-axis `LayerNorm`, excursion amplitude & volatility preservation (`x_last`, `x_std`), unnormalised MLP readout, and AMP rolling 4y-train / val / 1y-test training across 3 random seeds.
5. **Evaluation, India Realism & Ablations ([`eval/`](eval/), [`scripts/run_phase5_evaluation.py`](scripts/run_phase5_evaluation.py), [`scripts/run_phase6_ablations.py`](scripts/run_phase6_ablations.py))**
   - **Phase 5:** Newey–West 5-lag HAC alpha regressions (`IIMA_4F` & `PCA_5`), subperiods, volatility regimes, circular block-bootstrap significance tests, realistic India cost schedule (`7.40 bps` blended L/S), F&O-restricted shorting, ₹50 Cr / ₹250 Cr capacity caps, long-only leg, and liquidity buckets.
   - **Phase 6:** Full Slide-16 ablations across factor models, lookback $L$, residual window $W$, universe size (`300/500/1000`), objectives (`Sharpe` vs `Mean-Variance`), training windows (`2/4/6y`), next-day open execution, architecture depth/width, and residual + lagged volume channels.

---

## Repository Structure

```text
configs/
  data_pipeline.yaml        # Official NSE/IIMA URLs, universe & filter thresholds, India cost schedule
  parameter_ledger.md       # Paper-to-India convention ledger
data/                       # Async/threaded NSE bhavcopy, masters, corporate actions, panel builder
factors/                    # IIMA daily factor downloader & calendar alignment
residuals/                  # Rolling OLS & PCA residual extraction + cumulative lookback tensor builder
portfolio/                  # Drifted turnover, Sharpe/MV loss, PyTorch/NumPy backtester
signals/                    # OU, Fourier, FFN, CNN, and Causal CNN+Transformer models
train/                      # Rolling 4y/1y walk-forward trainer with AMP & multi-seed ensembling
scripts/                    # CLI entry points for Phases 1–4 + Kaggle notebook generator
tests/                      # 22 unit/integration tests (schemas, corporate actions, zero-lookahead, models)
reports/                    # Kaggle/local OOS outputs & summaries for Phases 2, 3, and 4
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
```

Run tests (22 tests verifying bhavcopy schemas, corporate actions, zero-lookahead guarantees, masking isolation, drifted turnover, and planted OU recovery):

```bash
python -m pytest -v
```

Run pipeline phases locally:

```bash
# Phase 1: Download & build processed panel
python -m scripts.run_data_pipeline --step all --start-date 2000-01-01 --end-date 2025-12-31 --workers 4

# Phase 2: Analytical OU & Fourier baselines
python -m scripts.run_phase2_baselines --universe in_top_1000

# Phase 3: Trainable Fourier P3, FFN & CNN
python -m scripts.run_phase3_models --universe in_top_1000

# Phase 4: Causal CNN + Transformer
python -m scripts.run_phase4_models --universe in_top_1000

# Phase 5: Evaluation tables, Newey-West alpha, bootstrap CIs & India variants
python -m scripts.run_phase5_evaluation --universe in_top_1000

# Phase 6: Slide-16 ablations & robustness (or run dual-GPU Kaggle runner)
python -m scripts.run_phase6_ablations --run-neural-ablations
```

---

## OOS Empirical Results (`in_top_1000`, 2005–2025, 5,184 Trading Days)

All trainable neural models (Phases 3 & 4) were trained on Kaggle `GPU T4 x2` across 21 rolling out-of-sample years (`2005–2025`), ensembling 3 seeds per fold, evaluated at matched one-way transaction costs (`eval_cost == train_cost` for `0 / 5 / 10 bps`):

| Phase / Model | `iima_4f` Sharpe (0bps) | `iima_4f` Sharpe (5bps) | `iima_4f` Sharpe (10bps) | `pca_5` Sharpe (0bps) | `pca_5` Sharpe (5bps) | `pca_5` Sharpe (10bps) |
|---|---:|---:|---:|---:|---:|---:|
| **Phase 2: OU Stateful Threshold** | 2.2687 | 1.1596 | 0.0480 | 2.7406 | 1.4851 | 0.2263 |
| **Phase 2: OU Linear** | 2.3974 | 0.4560 | -1.4920 | 3.2606 | 1.0141 | -1.2417 |
| **Phase 2: Fourier OOS** | 3.3225 | 1.2901 | -0.7388 | 4.2681 | 1.6727 | -0.9281 |
| **Phase 3: Fourier P3 (trainable)** | 2.4102 | 1.3871 | 0.7277 | 3.4772 | 2.1415 | 1.1661 |
| **Phase 3: CNN** | 2.2454 | 1.5802 | 0.6893 | 3.4934 | 1.2094 | 0.8677 |
| **Phase 3: FFN (MLP)** | 3.6928 | 2.0605 | 0.9161 | 4.5883 | 2.7726 | **1.5039** |
| **Phase 4: CNN + Transformer** | **5.0720** | **2.2909** | **1.1501** | **5.9803** | **2.8273** | 1.0370 |

Full per-model diagnostics (`Ann Mean`, `Ann Vol`, `Max DD`, `Hit Rate`, `Turnover`, `Avg Positions`, seed variance) and JSON return series are in:
- [`reports/phase2_summary.md`](reports/phase2_summary.md)
- [`reports/phase3_summary.md`](reports/phase3_summary.md) & [`reports/phase3_results.csv`](reports/phase3_results.csv)
- [`reports/phase4_summary.md`](reports/phase4_summary.md) & [`reports/phase4_results.csv`](reports/phase4_results.csv)
- [`reports/phase5_summary.md`](reports/phase5_summary.md) & [`reports/phase5_india_variants_combined.csv`](reports/phase5_india_variants_combined.csv)
- [`reports/phase6_summary.md`](reports/phase6_summary.md) & [`reports/phase6_ablations.csv`](reports/phase6_ablations.csv)
- [`reports/final_report.md`](reports/final_report.md) *(complete Phase 0–6 synthesis)*

### Kaggle Notebooks (`GPU T4 x2`)
- **Phase 3 (Fourier P3, FFN & CNN):** [`lopure/dlsa-india-phase3` (v8)](https://www.kaggle.com/code/lopure/dlsa-india-phase3)
- **Phase 4 (Causal CNN + Transformer):** [`lopure/dlsa-india-phase4-v5` (v1)](https://www.kaggle.com/code/lopure/dlsa-india-phase4-v5)
- **Phase 5 & 6 (Neural India Variants + Full Ablations):** [`lopure/dlsa-india-phase5-6-fast` (v1)](https://www.kaggle.com/code/lopure/dlsa-india-phase5-6-fast)

### Leakage & Sanity Checks
- **Phase 2** (`iima_4f + ou_stateful_threshold`, 5 shuffled-return permutations): mean Sharpe = **`-0.1446`**
- **Phase 3** (`iima_4f + cnn train5bps`, 5 shuffled-return permutations): `0bps` = **`0.0078`**, `5bps` = **`-1.1311`**
- **Phase 4** (`iima_4f + cnn_transformer train5bps`, 5 shuffled-return permutations): `0bps` = **`0.2486`**, `5bps` = **`-2.9997`**
- **Phase 4 Pure Gaussian Noise OOS Test** (seed 42, `train0bps`): `0bps` = **`0.1421`**, `5bps` = **`-3.6485`**
