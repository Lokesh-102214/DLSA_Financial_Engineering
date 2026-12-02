# Phase 4 Results: Causal CNN+Transformer (in_top_1000, Kaggle T4 x2, Fresh-Init + Amplitude-Preserving Head)

- Total runtime: 9501.66s
- Shuffled-label sanity (iima_4f + cnn_transformer train5bps, 5 perms): 0bps=0.2486, 5bps=-2.9997
- Pure-noise input test (seed=42, 0bps train): 0bps=0.1421, 5bps=-3.6485

| Residual | Signal | Train Cost | Eval Cost | Ann Mean | Ann Vol | Sharpe | Max DD | Hit Rate | Turnover | Avg Pos | Seed SR (mean+-std) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| iima_4f | cnn_transformer | 0bps | 0bps | 0.1673 | 0.0330 | 5.0720 | -0.0433 | 0.6470 | 0.8516 | 730.0 | 4.874+-0.109 |
| iima_4f | cnn_transformer | 0bps | 5bps | 0.0600 | 0.0331 | 1.8142 | -0.1180 | 0.5519 | 0.8516 | 730.0 | 4.874+-0.109 |
| iima_4f | cnn_transformer | 0bps | 10bps | -0.0473 | 0.0333 | -1.4218 | -0.6270 | 0.4554 | 0.8516 | 730.0 | 4.874+-0.109 |
| iima_4f | cnn_transformer | 5bps | 0bps | 0.1567 | 0.0394 | 3.9810 | -0.1290 | 0.6275 | 0.5282 | 730.0 | 2.090+-0.031 |
| iima_4f | cnn_transformer | 5bps | 5bps | 0.0901 | 0.0393 | 2.2909 | -0.1518 | 0.5779 | 0.5282 | 730.0 | 2.090+-0.031 |
| iima_4f | cnn_transformer | 5bps | 10bps | 0.0236 | 0.0393 | 0.5990 | -0.2448 | 0.5224 | 0.5282 | 730.0 | 2.090+-0.031 |
| iima_4f | cnn_transformer | 10bps | 0bps | 0.1330 | 0.0441 | 3.0162 | -0.1515 | 0.5988 | 0.3269 | 730.0 | 0.873+-0.377 |
| iima_4f | cnn_transformer | 10bps | 5bps | 0.0918 | 0.0440 | 2.0845 | -0.1608 | 0.5741 | 0.3269 | 730.0 | 0.873+-0.377 |
| iima_4f | cnn_transformer | 10bps | 10bps | 0.0506 | 0.0440 | 1.1501 | -0.2083 | 0.5475 | 0.3269 | 730.0 | 0.873+-0.377 |
| pca_5 | cnn_transformer | 0bps | 0bps | 0.1669 | 0.0279 | 5.9803 | -0.0582 | 0.6574 | 0.8669 | 730.0 | 5.734+-0.093 |
| pca_5 | cnn_transformer | 0bps | 5bps | 0.0577 | 0.0280 | 2.0590 | -0.1125 | 0.5606 | 0.8669 | 730.0 | 5.734+-0.093 |
| pca_5 | cnn_transformer | 0bps | 10bps | -0.0516 | 0.0282 | -1.8283 | -0.6567 | 0.4439 | 0.8669 | 730.0 | 5.734+-0.093 |
| pca_5 | cnn_transformer | 5bps | 0bps | 0.1509 | 0.0300 | 5.0331 | -0.0682 | 0.6395 | 0.5254 | 730.0 | 2.521+-0.214 |
| pca_5 | cnn_transformer | 5bps | 5bps | 0.0847 | 0.0300 | 2.8273 | -0.1016 | 0.5818 | 0.5254 | 730.0 | 2.521+-0.214 |
| pca_5 | cnn_transformer | 5bps | 10bps | 0.0185 | 0.0300 | 0.6178 | -0.2084 | 0.5174 | 0.5254 | 730.0 | 2.521+-0.214 |
| pca_5 | cnn_transformer | 10bps | 0bps | 0.1164 | 0.0312 | 3.7362 | -0.0549 | 0.6044 | 0.3339 | 730.0 | 0.771+-0.251 |
| pca_5 | cnn_transformer | 10bps | 5bps | 0.0743 | 0.0311 | 2.3883 | -0.0810 | 0.5662 | 0.3339 | 730.0 | 0.771+-0.251 |
| pca_5 | cnn_transformer | 10bps | 10bps | 0.0323 | 0.0311 | 1.0370 | -0.2081 | 0.5307 | 0.3339 | 730.0 | 0.771+-0.251 |
