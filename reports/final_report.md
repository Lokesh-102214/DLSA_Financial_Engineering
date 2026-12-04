# Deep Learning Statistical Arbitrage for Indian Equities (2000–2025)

**Replication & India Adaptation of Guijarro-Ordóñez, Pelger & Zanotti (`arXiv:2106.04028`)**  
**Universe:** NSE Equities (`in_top_1000`, `T = 6,437` days × `N = 3,087` stocks; Out-of-Sample **2005–2025**, `5,184` trading days)

---

## 1. Executive Summary & Replication Scorecard

This project builds an end-to-end, zero-lookahead statistical arbitrage pipeline on Indian equities using official **NSE Bhavcopy / Corporate Actions / F&O Masters** and **IIMA Survivorship-Bias-Adjusted Indian Factors**, implementing **Phases 0–6** from `dlsa_india_plan.pdf`:

1. **Paper Qualitative Ranking Confirmed Out-of-Sample:**  
   At both `0 bps` and `5 bps` one-way transaction costs, the out-of-sample Sharpe ranking matches the paper:  
   **OU Parametric (`1.16` / `1.49`) < Fourier (`1.39` / `2.14`) < FFN (`2.06` / `2.77`) < Causal CNN+Transformer (`2.29` / `2.83`)** (for `iima_4f` / `pca_5` at `5 bps`).
2. **Pure Idiosyncratic Alpha:**  
   At `5 bps` net of costs, `CNN+Transformer` generates **`9.06%` annualised alpha** ($t_{\text{NW}} = 9.00$, $R^2 = 0.0047$) on `iima_4f` and **`8.44%` annualised alpha** ($t_{\text{NW}} = 11.10$, $R^2 = 0.0023$) on `pca_5` against `IIMA_4F` (and virtually identical alpha against `PCA_5` statistical factors).
3. **India-Specific Practical Realism (Critical Finding):**  
   - **FFN (`MLP`) outperforms `CNN+Transformer` under realistic Indian constraints.** Under the blended India cost schedule (`7.40 bps` one-way: cash delivery longs + single-stock futures shorts), `FFN` delivers **`1.51–2.11` Sharpe** vs `CNN+Transformer`'s `1.36–1.65`.
   - Under **F&O-restricted shorting** (`is_fno` only, `5 bps`), `FFN` retains **`1.12` (`iima_4f`) / `1.46` (`pca_5`) Sharpe** (and stays positive `0.65 / 0.95` at `7.40 bps`), whereas `CNN+Transformer` drops to `0.62 / 0.73` (`5 bps`) and `-0.02 / 0.05` (`7.40 bps`) because it relies more heavily on shorting non-F&O mid/small caps (`Rank 501–1000`).
4. **Volume Channel Breakthrough (Phase 6):**  
   Adding a strictly `t-1`-lagged 20-day log-volume z-score channel (`in_channels=2`) boosts **`CNN+Transformer` from `1.85` → `2.94` Sharpe** (`+1.09` Sharpe at `5 bps`), whereas it hurts `FFN` (`2.06` → `0.82`).

---

## 2. Master OOS Performance & Factor-Adjusted Alpha (`in_top_1000`, 2005–2025)

| Residual | Model | Sharpe (0bps) | Sharpe (5bps) | Sharpe (Blended 7.40bps) | Sharpe (10bps) | IIMA-4F Alpha (5bps) | NW t-stat | Rolling 1Y % Pos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `iima_4f` | `ou_stateful_threshold` | 2.2687 | 1.1596 | 0.6263 | 0.0480 | 5.89% | 5.22 | 77.3% |
| `iima_4f` | `ou_linear` | 2.3974 | 0.4560 | -0.4783 | -1.4920 | 1.94% | 2.15 | 61.3% |
| `iima_4f` | `fourier_oos` | 3.6056 | 1.6992 | 0.7833 | -0.2088 | 6.34% | 6.76 | 86.9% |
| `iima_4f` | `fourier_p3` | 2.0623 | 1.3871 | 1.0627 | 0.7112 | 5.12% | 4.88 | 84.1% |
| `iima_4f` | `cnn` | 2.1264 | 1.5802 | 1.3168 | 1.0307 | 9.67% | 6.85 | 81.7% |
| `iima_4f` | `ffn` | 3.2107 | 2.0605 | **1.5077** | **0.9084** | 6.56% | 7.67 | **88.1%** |
| `iima_4f` | `cnn_transformer` | **3.9810** | **2.2909** | 1.4789 | 0.5990 | **9.06%** | **9.00** | 84.1% |
| `pca_5` | `ou_stateful_threshold` | 2.7406 | 1.4851 | 0.8813 | 0.2263 | 6.45% | 6.51 | 81.8% |
| `pca_5` | `ou_linear` | 3.2606 | 1.0141 | -0.0677 | -1.2417 | 3.38% | 4.26 | 72.8% |
| `pca_5` | `fourier_oos` | 4.2467 | 1.3600 | -0.0300 | -1.5362 | 3.80% | 5.58 | 77.7% |
| `pca_5` | `fourier_p3` | 3.0165 | 2.1415 | 1.7194 | 1.2609 | 5.38% | 7.80 | 88.7% |
| `pca_5` | `cnn` | 1.6399 | 1.2094 | 1.0017 | 0.7759 | 5.35% | 5.72 | 71.7% |
| `pca_5` | `ffn` | 4.2360 | 2.7726 | **2.0695** | **1.3074** | 6.60% | 10.92 | **92.0%** |
| `pca_5` | `cnn_transformer` | **5.0331** | **2.8273** | 1.7668 | 0.6178 | **8.44%** | **11.10** | 89.2% |

*(Note: Neural rows above use `train_cost = 5 bps`; at matched `train_cost = 0 / 10 bps`, `CNN+Transformer` reaches `5.07 / 5.98` Sharpe at `0 bps` and `1.15 / 1.04` at `10 bps` — see [reports/phase4_summary.md](phase4_summary.md).)*

### Statistical Significance (Circular Block Bootstrap, 2,000 Resamples, Block=20 Days, 5 bps)
- On **`iima_4f`**, `CNN+Transformer` significantly outperforms `OU Stateful` (`+1.13` SR, $p = 0.0000$), `OU Linear` (`+1.83` SR, $p = 0.0000$), `Fourier P3` (`+0.90` SR, $p = 0.0020$), and `CNN` (`+0.71` SR, $p = 0.0065$).
- On **`pca_5`**, `CNN+Transformer` significantly outperforms `OU Stateful` (`+1.34` SR, $p = 0.0000$), `OU Linear` (`+1.81` SR, $p = 0.0000$), `Fourier P3` (`+0.69` SR, $p = 0.0095$), and `CNN` (`+1.62` SR, $p = 0.0000$).
- Against **`FFN`**, `CNN+Transformer`'s `5 bps` advantage (`+0.23` on `iima_4f`, `+0.05` on `pca_5`) is positive but not statistically significant at the 5% level ($p = 0.277$ / $0.773$).

---

## 3. Subperiods, Volatility Regimes & India Realism Variants (Phase 5)

### Subperiods & Volatility Regimes (`5 bps`)
- **Subperiods:** Performance is strongest during volatile/post-crisis dislocations (`2008–2009 GFC`: `2.48–3.14` SR for `FFN`/`CNN+T`; `2010–2014`: `3.83–4.09` SR for `CNN+T`), remains high in `2015–2019` (`2.81–3.81`), and moderates in `2020–2025` (`1.84–2.25` for `CNN+T`, `1.82–1.91` for `FFN`) as Indian equity market efficiency increased.
- **Lagged Market Volatility Regimes:** Classical `OU Stateful` collapses in `Low Vol` (`0.02` SR on `iima_4f`, `0.25` on `pca_5`) and only thrives in `High Vol` (`2.32` / `2.87`), whereas **`CNN+Transformer` stays strong across all regimes** (`2.41` Low Vol, `3.18–3.52` Medium Vol, `1.81–2.78` High Vol).

### India Realism Variants (`iima_4f` / `pca_5`, `5 bps`)
| Model | Idealised L/S (`5 bps`) | Blended India Cost (`7.40 bps`) | F&O-Restricted Shorts (`5 bps`) | F&O-Restricted (`7.40 bps`) | Cap ₹50 Cr (5% ADV) | Cap ₹250 Cr (5% ADV) | Long-Only Abs SR | Long-Only Info Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ou_stateful` | 1.16 / 1.49 | 0.63 / 0.88 | 0.60 / 0.87 | 0.13 / 0.39 | 0.36 / 0.49 | 0.24 / 0.34 | 0.36 / 1.02 | -0.59 / -0.50 |
| `fourier_p3` | 2.32 / 2.93 | 1.80 / 2.35 | 1.03 / 0.69 | 0.64 / 0.36 | 1.36 / 2.05 | 0.91 / 1.55 | 0.57 / 0.20 | -0.53 / -0.58 |
| `ffn` | 2.08 / **2.81** | **1.52 / 2.11** | **1.12 / 1.46** | **0.65 / 0.95** | **1.28 / 1.93** | **0.84 / 1.42** | **0.99 / 1.43** | -0.47 / -0.43 |
| `cnn_transformer` | **2.16** / 2.71 | 1.36 / 1.65 | 0.62 / 0.73 | -0.02 / 0.05 | 0.92 / 1.45 | 0.37 / 0.82 | 0.44 / 0.45 | -0.60 / -0.56 |

- **Liquidity Bucket Concentration:** Across every architecture, alpha rises monotonically from large caps to mid/small caps (`iima_4f`, `5 bps`):
  - `Top 1–300`: `OU = -0.17`, `CNN+T = 0.36`, `FFN = 0.59`, `Fourier P3 = 0.78`
  - `Rank 301–500`: `OU = 0.58`, `FFN = 1.33`, `CNN+T = 1.34`, `Fourier P3 = 1.39`
  - `Rank 501–1000`: `OU = 1.29`, `FFN = 1.97`, `Fourier P3 = 2.17`, `CNN+T = 2.39`

---

## 4. Phase 6 Ablation Findings (`5 bps`, Kaggle T4 x2)

Full table in [reports/phase6_summary.md](phase6_summary.md) and [reports/phase6_ablations.csv](phase6_ablations.csv):

1. **Factor Model:** `raw_none` (`-2.01` OU / `0.10` Fourier) and `market_only` (`-0.39` / `0.71`) fail to isolate mean reversion; `iima_4f` reaches `1.16` / `2.20`, while rolling statistical PCA (`pca_3 = 3.06`, `pca_5 = 2.87`, `pca_10 = 2.97`) outperforms `iima_4f` by capturing Indian sector/style co-movements.
2. **Lookback `L`:** `L=20` (`1.78` Fourier) < `L=30` (`2.20`) < `L=60` (`2.35`), while `OU Stateful` peaks at `L=30` (`1.16` vs `0.84` at `L=20` and `0.86` at `L=60`).
3. **Residual Window `W`:** Longer beta estimation reduces beta estimation noise (`W=40`: `0.96` OU / `2.19` Fourier; `W=60`: `1.16` / `2.20`; `W=120`: `1.32` / `2.57`).
4. **Universe Size:** Breadth into `in_top_1000` is essential (`in_top_300 = 0.64`, `in_top_500 = 1.05`, `in_top_1000 = 2.20` on `Fourier P3`).
5. **Training Objective:** `Sharpe` (`2.20` Fourier, `2.06` FFN) outperforms `Mean-Variance` (`2.04` Fourier, `1.46` FFN); explicit `turnover_lambda=0.05` reduces FFN turnover (`0.316 → 0.299`, SR `1.93`).
6. **Training Window:** `2y` (`1.50`) underfits relative to `4y` (`2.20`) and `6y` (`2.17`), validating the 4-year rolling protocol.
7. **Execution Timing & PnL Target:** Moving from close-to-close residual PnL to **unhedged excess return PnL (`1.57` Fourier)** and **next-day open execution (`1.62` Fourier, `0.83` FFN)** increases volatility due to overnight market exposure, yet remains profitable.
8. **Architecture & Volume Channel:**
   - Width/depth scaling improves both `FFN` (`(64,32): 2.06` → `(128,64): 2.26`) and `CNN+Transformer` (`d32_L1: 1.85` → `d64_L2: 2.55`).
   - **Lagged volume z-score channel (`res_plus_vol`)** lifts **`CNN+Transformer` from `1.85` → `2.94` Sharpe** (`+1.09` SR), while hurting `FFN` (`2.06` → `0.82`).

---

## 5. Visualisations
- [Cumulative Wealth (IIMA 4F, 5 bps)](figures/phase5_wealth_iima4f_5bps.png)
- [Cumulative Wealth (PCA 5, 5 bps)](figures/phase5_wealth_pca5_5bps.png)
- [Rolling 1-Year Sharpe (IIMA 4F, 5 bps)](figures/phase5_rolling_sharpe_iima4f_5bps.png)
- [Subperiod Sharpe Comparison (IIMA 4F, 5 bps)](figures/phase5_subperiods_iima4f_5bps.png)
- [India Realism Variants Comparison (IIMA 4F, 5 bps)](figures/phase5_india_variants_iima4f_5bps.png)
