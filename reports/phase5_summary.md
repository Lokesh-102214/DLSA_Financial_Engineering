# Phase 5 Evaluation: Alpha Regressions, Significance & India Realism (`in_top_1000`, 2005-2025)

- **India Realistic Cost Schedule (`configs/data_pipeline.yaml`):** Delivery equity = `12.32 bps`, Single-stock futures = `2.48 bps`, Blended L/S (50% cash long + 50% futures short) = `7.40 bps` one-way.

## 1. Replication Scorecard & Realistic India Costs (5 bps vs Blended India Cost)
| Residual | Model | Sharpe (0bps) | Sharpe (5bps) | Sharpe (Blended ~7.5bps) | Sharpe (10bps) | Rolling 1Y Mean SR | % Positive 1Y |
|---|---|---:|---:|---:|---:|---:|---:|
| iima_4f | ou_stateful_threshold (tr 0bps) | 2.2687 | 1.1596 | 0.6263 | 0.0480 | 1.121 | 77.3% |
| iima_4f | ou_linear (tr 0bps) | 2.3974 | 0.4560 | -0.4783 | -1.4920 | 0.420 | 61.3% |
| iima_4f | fourier_oos (tr 0bps) | 3.6056 | 1.6992 | 0.7833 | -0.2088 | 1.816 | 86.9% |
| iima_4f | fourier_p3 (tr 5bps) | 2.0623 | 1.3871 | 1.0627 | 0.7112 | 1.545 | 84.1% |
| iima_4f | cnn (tr 5bps) | 2.1264 | 1.5802 | 1.3168 | 1.0307 | 1.368 | 81.7% |
| iima_4f | ffn (tr 5bps) | 3.2107 | 2.0605 | 1.5077 | 0.9084 | 2.314 | 88.1% |
| iima_4f | cnn_transformer (tr 5bps) | 3.9810 | 2.2909 | 1.4789 | 0.5990 | 2.590 | 84.1% |
| pca_5 | ou_stateful_threshold (tr 0bps) | 2.7406 | 1.4851 | 0.8813 | 0.2263 | 1.465 | 81.8% |
| pca_5 | ou_linear (tr 0bps) | 3.2606 | 1.0141 | -0.0677 | -1.2417 | 1.021 | 72.8% |
| pca_5 | fourier_oos (tr 0bps) | 4.2467 | 1.3600 | -0.0300 | -1.5362 | 1.374 | 77.7% |
| pca_5 | fourier_p3 (tr 5bps) | 3.0165 | 2.1415 | 1.7194 | 1.2609 | 2.267 | 88.7% |
| pca_5 | cnn (tr 5bps) | 1.6399 | 1.2094 | 1.0017 | 0.7759 | 0.998 | 71.7% |
| pca_5 | ffn (tr 5bps) | 4.2360 | 2.7726 | 2.0695 | 1.3074 | 2.853 | 92.0% |
| pca_5 | cnn_transformer (tr 5bps) | 5.0331 | 2.8273 | 1.7668 | 0.6178 | 2.995 | 89.2% |

## 2. Factor-Adjusted Alpha (5 bps Net, Newey-West 5-Lag HAC)
| Residual | Model | Benchmark | Ann Alpha (%) | NW t-stat | R^2 |
|---|---|---|---:|---:|---:|
| iima_4f | ou_stateful_threshold | IIMA_4F | 5.89% | 5.22 | 0.0315 |
| iima_4f | ou_stateful_threshold | PCA_5 | 5.34% | 4.55 | 0.0078 |
| iima_4f | ou_linear | IIMA_4F | 1.94% | 2.15 | 0.0398 |
| iima_4f | ou_linear | PCA_5 | 1.62% | 1.72 | 0.0093 |
| iima_4f | fourier_oos | IIMA_4F | 6.34% | 6.76 | 0.0104 |
| iima_4f | fourier_oos | PCA_5 | 6.63% | 7.15 | 0.0037 |
| iima_4f | fourier_p3 | IIMA_4F | 5.12% | 4.88 | 0.0257 |
| iima_4f | fourier_p3 | PCA_5 | 5.96% | 5.71 | 0.0018 |
| iima_4f | cnn | IIMA_4F | 9.67% | 6.85 | 0.0144 |
| iima_4f | cnn | PCA_5 | 9.04% | 6.31 | 0.0026 |
| iima_4f | ffn | IIMA_4F | 6.56% | 7.67 | 0.0098 |
| iima_4f | ffn | PCA_5 | 6.93% | 8.20 | 0.0024 |
| iima_4f | cnn_transformer | IIMA_4F | 9.06% | 9.00 | 0.0047 |
| iima_4f | cnn_transformer | PCA_5 | 9.01% | 8.97 | 0.0022 |
| pca_5 | ou_stateful_threshold | IIMA_4F | 6.45% | 6.51 | 0.0187 |
| pca_5 | ou_stateful_threshold | PCA_5 | 6.03% | 5.86 | 0.0029 |
| pca_5 | ou_linear | IIMA_4F | 3.38% | 4.26 | 0.0218 |
| pca_5 | ou_linear | PCA_5 | 3.16% | 3.89 | 0.0037 |
| pca_5 | fourier_oos | IIMA_4F | 3.80% | 5.58 | 0.0057 |
| pca_5 | fourier_oos | PCA_5 | 3.98% | 5.86 | 0.0039 |
| pca_5 | fourier_p3 | IIMA_4F | 5.38% | 7.80 | 0.0222 |
| pca_5 | fourier_p3 | PCA_5 | 5.70% | 8.45 | 0.0046 |
| pca_5 | cnn | IIMA_4F | 5.35% | 5.72 | 0.0419 |
| pca_5 | cnn | PCA_5 | 4.45% | 4.73 | 0.0019 |
| pca_5 | ffn | IIMA_4F | 6.60% | 10.92 | 0.0073 |
| pca_5 | ffn | PCA_5 | 6.68% | 11.36 | 0.0025 |
| pca_5 | cnn_transformer | IIMA_4F | 8.44% | 11.10 | 0.0023 |
| pca_5 | cnn_transformer | PCA_5 | 8.46% | 11.30 | 0.0019 |

## 3. Block-Bootstrap Significance (`CNN+Transformer` vs Baselines, 5 bps)
| Residual | Baseline | Sharpe (CNN+T) | Sharpe (Base) | Diff | 95% CI | p-value |
|---|---|---:|---:|---:|---|---:|
| iima_4f | ou_stateful_threshold | 2.2909 | 1.1596 | +1.1313 | [+0.4772, +1.8082] | 0.0000 |
| iima_4f | ou_linear | 2.2909 | 0.4560 | +1.8349 | [+1.1583, +2.5430] | 0.0000 |
| iima_4f | fourier_oos | 2.2909 | 1.6992 | +0.5918 | [+0.0567, +1.1237] | 0.0315 |
| iima_4f | fourier_p3 | 2.2909 | 1.3871 | +0.9039 | [+0.3417, +1.4968] | 0.0020 |
| iima_4f | cnn | 2.2909 | 1.5802 | +0.7108 | [+0.2364, +1.2154] | 0.0065 |
| iima_4f | ffn | 2.2909 | 2.0605 | +0.2304 | [-0.1719, +0.6582] | 0.2770 |
| pca_5 | ou_stateful_threshold | 2.8273 | 1.4851 | +1.3422 | [+0.7351, +1.9310] | 0.0000 |
| pca_5 | ou_linear | 2.8273 | 1.0141 | +1.8132 | [+1.2373, +2.4014] | 0.0000 |
| pca_5 | fourier_oos | 2.8273 | 1.3600 | +1.4673 | [+1.0236, +1.8736] | 0.0000 |
| pca_5 | fourier_p3 | 2.8273 | 2.1415 | +0.6858 | [+0.1709, +1.1714] | 0.0095 |
| pca_5 | cnn | 2.8273 | 1.2094 | +1.6179 | [+1.0025, +2.2096] | 0.0000 |
| pca_5 | ffn | 2.8273 | 2.7726 | +0.0546 | [-0.3212, +0.4371] | 0.7725 |

## 4. India Realism Variants (5 bps, Stock-Level Signals)
| Residual | Model | Variant | Ann Mean | Ann Vol | Sharpe / IR | Turnover | Avg Pos |
|---|---|---|---:|---:|---:|---:|---:|
| iima_4f | ou_stateful_threshold | idealised_ls | 0.0541 | 0.0466 | 1.1596 | 0.4115 | 190.3 |
| iima_4f | ou_stateful_threshold | idealised_ls_india_cost | 0.0292 | 0.0466 | 0.6263 | 0.4115 | 190.3 |
| iima_4f | ou_stateful_threshold | fno_restricted_ls | 0.0346 | 0.0577 | 0.5989 | 0.4497 | 117.6 |
| iima_4f | ou_stateful_threshold | fno_restricted_ls_india_cost | 0.0074 | 0.0577 | 0.1276 | 0.4497 | 117.6 |
| iima_4f | ou_stateful_threshold | long_only_vs_benchmark | -0.1347 | 0.2273 | -0.5926 | 0.4203 | 94.3 |
| iima_4f | ou_stateful_threshold | long_only_absolute | 0.0252 | 0.0697 | 0.3615 | 0.4203 | 94.3 |
| iima_4f | ou_stateful_threshold | cap_50cr_5pct_adv | 0.0190 | 0.0534 | 0.3559 | 0.4230 | 190.3 |
| iima_4f | ou_stateful_threshold | cap_250cr_5pct_adv | 0.0148 | 0.0620 | 0.2379 | 0.4321 | 190.3 |
| iima_4f | fourier_p3_cpu | idealised_ls | 0.0945 | 0.0408 | 2.3195 | 0.3508 | 729.5 |
| iima_4f | fourier_p3_cpu | idealised_ls_india_cost | 0.0733 | 0.0408 | 1.7992 | 0.3508 | 729.5 |
| iima_4f | fourier_p3_cpu | fno_restricted_ls | 0.0557 | 0.0539 | 1.0343 | 0.3494 | 439.9 |
| iima_4f | fourier_p3_cpu | fno_restricted_ls_india_cost | 0.0346 | 0.0539 | 0.6421 | 0.3494 | 439.9 |
| iima_4f | fourier_p3_cpu | long_only_vs_benchmark | -0.1219 | 0.2284 | -0.5338 | 0.3623 | 346.6 |
| iima_4f | fourier_p3_cpu | long_only_absolute | 0.0380 | 0.0666 | 0.5706 | 0.3623 | 346.6 |
| iima_4f | fourier_p3_cpu | cap_50cr_5pct_adv | 0.0571 | 0.0419 | 1.3628 | 0.3336 | 729.6 |
| iima_4f | fourier_p3_cpu | cap_250cr_5pct_adv | 0.0421 | 0.0463 | 0.9100 | 0.3214 | 729.7 |
| pca_5 | ou_stateful_threshold | idealised_ls | 0.0609 | 0.0410 | 1.4851 | 0.4095 | 191.3 |
| pca_5 | ou_stateful_threshold | idealised_ls_india_cost | 0.0361 | 0.0410 | 0.8813 | 0.4095 | 191.3 |
| pca_5 | ou_stateful_threshold | fno_restricted_ls | 0.0478 | 0.0547 | 0.8731 | 0.4413 | 119.7 |
| pca_5 | ou_stateful_threshold | fno_restricted_ls_india_cost | 0.0211 | 0.0547 | 0.3856 | 0.4413 | 119.7 |
| pca_5 | ou_stateful_threshold | long_only_vs_benchmark | -0.1124 | 0.2262 | -0.4969 | 0.4088 | 96.0 |
| pca_5 | ou_stateful_threshold | long_only_absolute | 0.0475 | 0.0464 | 1.0247 | 0.4088 | 96.0 |
| pca_5 | ou_stateful_threshold | cap_50cr_5pct_adv | 0.0231 | 0.0467 | 0.4949 | 0.4199 | 191.3 |
| pca_5 | ou_stateful_threshold | cap_250cr_5pct_adv | 0.0187 | 0.0554 | 0.3379 | 0.4276 | 191.3 |
| pca_5 | fourier_p3_cpu | idealised_ls | 0.0792 | 0.0270 | 2.9322 | 0.2595 | 729.7 |
| pca_5 | fourier_p3_cpu | idealised_ls_india_cost | 0.0635 | 0.0270 | 2.3524 | 0.2595 | 729.7 |
| pca_5 | fourier_p3_cpu | fno_restricted_ls | 0.0408 | 0.0589 | 0.6929 | 0.3275 | 302.4 |
| pca_5 | fourier_p3_cpu | fno_restricted_ls_india_cost | 0.0210 | 0.0589 | 0.3567 | 0.3275 | 302.4 |
| pca_5 | fourier_p3_cpu | long_only_vs_benchmark | -0.1406 | 0.2418 | -0.5816 | 0.4442 | 159.3 |
| pca_5 | fourier_p3_cpu | long_only_absolute | 0.0193 | 0.0958 | 0.2013 | 0.4442 | 159.3 |
| pca_5 | fourier_p3_cpu | cap_50cr_5pct_adv | 0.0581 | 0.0284 | 2.0458 | 0.2466 | 729.7 |
| pca_5 | fourier_p3_cpu | cap_250cr_5pct_adv | 0.0542 | 0.0350 | 1.5473 | 0.2358 | 729.8 |

## 5. Neural India Realism Variants (`FFN` & `CNN+Transformer`, Kaggle GPU, 5 bps)
| Residual | Model | Variant | Ann Mean | Ann Vol | Sharpe / IR | Turnover | Avg Pos |
|---|---|---|---:|---:|---:|---:|---:|
| iima_4f | ffn | idealised_ls | 0.0706 | 0.0338 | 2.0846 | 0.3163 | 729.6 |
| iima_4f | ffn | idealised_ls_india_cost | 0.0514 | 0.0338 | 1.5198 | 0.3163 | 729.6 |
| iima_4f | ffn | fno_restricted_ls | 0.0471 | 0.0421 | 1.1184 | 0.3265 | 422.8 |
| iima_4f | ffn | fno_restricted_ls_india_cost | 0.0274 | 0.0421 | 0.6497 | 0.3265 | 422.8 |
| iima_4f | ffn | long_only_vs_benchmark | -0.1055 | 0.2265 | -0.4658 | 0.3305 | 325.9 |
| iima_4f | ffn | long_only_absolute | 0.0544 | 0.0550 | 0.9895 | 0.3305 | 325.9 |
| iima_4f | ffn | cap_50cr_5pct_adv | 0.0450 | 0.0351 | 1.2823 | 0.2964 | 729.7 |
| iima_4f | ffn | cap_250cr_5pct_adv | 0.0321 | 0.0384 | 0.8365 | 0.2838 | 729.8 |
| iima_4f | cnn_transformer | idealised_ls | 0.0856 | 0.0397 | 2.1563 | 0.5215 | 729.6 |
| iima_4f | cnn_transformer | idealised_ls_india_cost | 0.0540 | 0.0397 | 1.3617 | 0.5215 | 729.6 |
| iima_4f | cnn_transformer | fno_restricted_ls | 0.0339 | 0.0551 | 0.6151 | 0.5807 | 496.5 |
| iima_4f | cnn_transformer | fno_restricted_ls_india_cost | -0.0013 | 0.0551 | -0.0228 | 0.5807 | 496.5 |
| iima_4f | cnn_transformer | long_only_vs_benchmark | -0.1352 | 0.2260 | -0.5983 | 0.4461 | 426.5 |
| iima_4f | cnn_transformer | long_only_absolute | 0.0247 | 0.0560 | 0.4404 | 0.4461 | 426.5 |
| iima_4f | cnn_transformer | cap_50cr_5pct_adv | 0.0355 | 0.0386 | 0.9194 | 0.4706 | 729.6 |
| iima_4f | cnn_transformer | cap_250cr_5pct_adv | 0.0154 | 0.0414 | 0.3712 | 0.4481 | 729.7 |
| pca_5 | ffn | idealised_ls | 0.0674 | 0.0240 | 2.8109 | 0.2767 | 729.6 |
| pca_5 | ffn | idealised_ls_india_cost | 0.0506 | 0.0240 | 2.1132 | 0.2767 | 729.6 |
| pca_5 | ffn | fno_restricted_ls | 0.0576 | 0.0396 | 1.4563 | 0.3299 | 359.5 |
| pca_5 | ffn | fno_restricted_ls_india_cost | 0.0377 | 0.0395 | 0.9520 | 0.3299 | 359.5 |
| pca_5 | ffn | long_only_vs_benchmark | -0.0971 | 0.2263 | -0.4290 | 0.4078 | 242.7 |
| pca_5 | ffn | long_only_absolute | 0.0628 | 0.0438 | 1.4349 | 0.4078 | 242.7 |
| pca_5 | ffn | cap_50cr_5pct_adv | 0.0507 | 0.0263 | 1.9295 | 0.2621 | 729.7 |
| pca_5 | ffn | cap_250cr_5pct_adv | 0.0456 | 0.0321 | 1.4219 | 0.2526 | 729.8 |
| pca_5 | cnn_transformer | idealised_ls | 0.0806 | 0.0298 | 2.7060 | 0.5189 | 729.6 |
| pca_5 | cnn_transformer | idealised_ls_india_cost | 0.0492 | 0.0298 | 1.6522 | 0.5189 | 729.6 |
| pca_5 | cnn_transformer | fno_restricted_ls | 0.0386 | 0.0528 | 0.7314 | 0.5958 | 428.2 |
| pca_5 | cnn_transformer | fno_restricted_ls_india_cost | 0.0026 | 0.0529 | 0.0492 | 0.5958 | 428.2 |
| pca_5 | cnn_transformer | long_only_vs_benchmark | -0.1288 | 0.2310 | -0.5576 | 0.5740 | 337.8 |
| pca_5 | cnn_transformer | long_only_absolute | 0.0313 | 0.0692 | 0.4521 | 0.5740 | 337.8 |
| pca_5 | cnn_transformer | cap_50cr_5pct_adv | 0.0430 | 0.0296 | 1.4538 | 0.4697 | 729.7 |
| pca_5 | cnn_transformer | cap_250cr_5pct_adv | 0.0277 | 0.0338 | 0.8181 | 0.4446 | 729.8 |

## 6. Liquidity Bucket Breakdown (`Top 1-300`, `301-500`, `501-1000`, 5 bps)
| Residual | Model | Bucket | Ann Mean | Ann Vol | Sharpe | Turnover | Avg Pos |
|---|---|---|---:|---:|---:|---:|---:|
| iima_4f | ou_stateful_threshold | Top 1-300 | -0.0098 | 0.0574 | -0.1708 | 0.4379 | 75.9 |
| iima_4f | ou_stateful_threshold | Rank 301-500 | 0.0444 | 0.0763 | 0.5824 | 0.4974 | 49.4 |
| iima_4f | ou_stateful_threshold | Rank 501-1000 | 0.1160 | 0.0902 | 1.2857 | 0.5032 | 79.6 |
| iima_4f | fourier_p3_cpu | Top 1-300 | 0.0426 | 0.0546 | 0.7809 | 0.3590 | 299.9 |
| iima_4f | fourier_p3_cpu | Rank 301-500 | 0.0885 | 0.0638 | 1.3875 | 0.4169 | 189.4 |
| iima_4f | fourier_p3_cpu | Rank 501-1000 | 0.1624 | 0.0747 | 2.1740 | 0.4431 | 291.7 |
| pca_5 | ou_stateful_threshold | Top 1-300 | -0.0036 | 0.0506 | -0.0714 | 0.4345 | 76.2 |
| pca_5 | ou_stateful_threshold | Rank 301-500 | 0.0470 | 0.0726 | 0.6477 | 0.4951 | 49.7 |
| pca_5 | ou_stateful_threshold | Rank 501-1000 | 0.1496 | 0.0846 | 1.7668 | 0.5024 | 80.0 |
| pca_5 | fourier_p3_cpu | Top 1-300 | 0.0545 | 0.0415 | 1.3150 | 0.2733 | 300.0 |
| pca_5 | fourier_p3_cpu | Rank 301-500 | 0.0486 | 0.0527 | 0.9227 | 0.3269 | 189.4 |
| pca_5 | fourier_p3_cpu | Rank 501-1000 | 0.1211 | 0.0645 | 1.8773 | 0.3382 | 291.7 |
| iima_4f | ffn | Top 1-300 | 0.0252 | 0.0426 | 0.5915 | 0.3236 | 299.9 |
| iima_4f | ffn | Rank 301-500 | 0.0704 | 0.0531 | 1.3250 | 0.3798 | 189.4 |
| iima_4f | ffn | Rank 501-1000 | 0.1305 | 0.0661 | 1.9749 | 0.4023 | 291.7 |
| iima_4f | cnn_transformer | Top 1-300 | 0.0175 | 0.0483 | 0.3626 | 0.5119 | 299.9 |
| iima_4f | cnn_transformer | Rank 301-500 | 0.0844 | 0.0629 | 1.3430 | 0.5819 | 189.4 |
| iima_4f | cnn_transformer | Rank 501-1000 | 0.1875 | 0.0784 | 2.3899 | 0.6087 | 291.7 |
| pca_5 | ffn | Top 1-300 | 0.0402 | 0.0357 | 1.1266 | 0.2899 | 299.9 |
| pca_5 | ffn | Rank 301-500 | 0.0551 | 0.0480 | 1.1472 | 0.3393 | 189.4 |
| pca_5 | ffn | Rank 501-1000 | 0.1080 | 0.0602 | 1.7945 | 0.3525 | 291.7 |
| pca_5 | cnn_transformer | Top 1-300 | 0.0274 | 0.0396 | 0.6931 | 0.5144 | 299.9 |
| pca_5 | cnn_transformer | Rank 301-500 | 0.0717 | 0.0544 | 1.3185 | 0.5770 | 189.4 |
| pca_5 | cnn_transformer | Rank 501-1000 | 0.1516 | 0.0704 | 2.1526 | 0.6027 | 291.7 |
