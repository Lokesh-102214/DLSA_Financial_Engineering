# Phase 6 Kaggle T4 x2 Ablations & Robustness (`2005-2025`)

- Total wall-clock runtime: `10849.2s`

## Summary at 5 bps Evaluation Cost
| Dimension | Variant | Signal Model | Ann Mean | Ann Vol | Sharpe | Max DD | Turnover | Avg Pos |
|---|---|---|---:|---:|---:|---:|---:|---:|
| neural_inputs_arch | ffn_64_32_res_only | ffn | 0.0700 | 0.0339 | 2.0642 | -0.1289 | 0.3160 | 729.6 |
| neural_inputs_arch | ffn_128_64_res_only | ffn | 0.0777 | 0.0344 | 2.2627 | -0.1007 | 0.3471 | 729.6 |
| neural_inputs_arch | ffn_64_32_res_plus_vol | ffn | 0.0313 | 0.0384 | 0.8164 | -0.2291 | 0.4334 | 729.6 |
| neural_inputs_arch | cnn_res_only | cnn | 0.0674 | 0.0589 | 1.1454 | -0.2279 | 0.2499 | 729.6 |
| neural_inputs_arch | cnn_tr_d32_L1_res_only | cnn_transformer | 0.0753 | 0.0408 | 1.8458 | -0.1573 | 0.4764 | 729.6 |
| neural_inputs_arch | cnn_tr_d32_L1_res_plus_vol | cnn_transformer | 0.1113 | 0.0379 | 2.9375 | -0.1291 | 0.5808 | 729.6 |
| neural_obj_exec | ffn_mean_variance | ffn | 0.0560 | 0.0384 | 1.4566 | -0.1385 | 0.3164 | 729.6 |
| neural_obj_exec | ffn_sharpe_lam0.05 | ffn | 0.0656 | 0.0340 | 1.9281 | -0.1417 | 0.2990 | 729.6 |
| neural_obj_exec | ffn_next_day_open | ffn | 0.0744 | 0.0891 | 0.8343 | -0.2885 | 0.3004 | 729.6 |
| factor_model | iima_4f | ou_stateful | 0.0541 | 0.0466 | 1.1599 | -0.1407 | 0.4115 | 190.3 |
| factor_model | iima_4f | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| factor_model | market_only | ou_stateful | -0.0239 | 0.0608 | -0.3929 | -0.5446 | 0.4146 | 186.6 |
| factor_model | market_only | fourier_p3 | 0.0472 | 0.0663 | 0.7118 | -0.2149 | 0.3266 | 729.5 |
| factor_model | pca_3 | ou_stateful | 0.0607 | 0.0424 | 1.4323 | -0.1532 | 0.4095 | 190.8 |
| factor_model | pca_3 | fourier_p3 | 0.0921 | 0.0301 | 3.0564 | -0.0800 | 0.2573 | 729.6 |
| factor_model | pca_5 | ou_stateful | 0.0608 | 0.0410 | 1.4848 | -0.1474 | 0.4095 | 191.3 |
| factor_model | pca_5 | fourier_p3 | 0.0831 | 0.0290 | 2.8678 | -0.0769 | 0.2590 | 729.6 |
| factor_model | pca_10 | ou_stateful | 0.0524 | 0.0388 | 1.3498 | -0.1354 | 0.4090 | 191.5 |
| factor_model | pca_10 | fourier_p3 | 0.0794 | 0.0268 | 2.9652 | -0.0720 | 0.2562 | 729.6 |
| factor_model | raw_none | ou_stateful | -0.3256 | 0.1619 | -2.0112 | -0.9991 | 0.4506 | 177.1 |
| factor_model | raw_none | fourier_p3 | 0.0180 | 0.1892 | 0.0953 | -0.7460 | 0.3429 | 766.1 |
| lookback_L | L=20 | ou_stateful | 0.0364 | 0.0435 | 0.8380 | -0.1357 | 0.5775 | 194.2 |
| lookback_L | L=20 | fourier_p3 | 0.0821 | 0.0460 | 1.7837 | -0.1189 | 0.4541 | 743.6 |
| lookback_L | L=30 | ou_stateful | 0.0541 | 0.0466 | 1.1599 | -0.1407 | 0.4115 | 190.3 |
| lookback_L | L=30 | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| lookback_L | L=60 | ou_stateful | 0.0420 | 0.0492 | 0.8553 | -0.2012 | 0.2433 | 181.2 |
| lookback_L | L=60 | fourier_p3 | 0.0938 | 0.0399 | 2.3476 | -0.0967 | 0.2621 | 694.4 |
| residual_window | W=40 | ou_stateful | 0.0462 | 0.0481 | 0.9597 | -0.1311 | 0.4118 | 191.8 |
| residual_window | W=40 | fourier_p3 | 0.0929 | 0.0425 | 2.1876 | -0.0976 | 0.2939 | 738.4 |
| residual_window | W=60 | ou_stateful | 0.0541 | 0.0466 | 1.1599 | -0.1407 | 0.4115 | 190.3 |
| residual_window | W=60 | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| residual_window | W=120 | ou_stateful | 0.0610 | 0.0463 | 1.3184 | -0.1072 | 0.4114 | 185.1 |
| residual_window | W=120 | fourier_p3 | 0.1055 | 0.0411 | 2.5691 | -0.0821 | 0.3440 | 707.6 |
| universe_size | in_top_300 | ou_stateful | -0.0110 | 0.0585 | -0.1883 | -0.4625 | 0.4346 | 71.9 |
| universe_size | in_top_300 | fourier_p3 | 0.0345 | 0.0543 | 0.6360 | -0.1487 | 0.3041 | 287.9 |
| universe_size | in_top_500 | ou_stateful | 0.0095 | 0.0502 | 0.1893 | -0.3496 | 0.4227 | 116.9 |
| universe_size | in_top_500 | fourier_p3 | 0.0482 | 0.0458 | 1.0520 | -0.1183 | 0.3060 | 463.2 |
| universe_size | in_top_1000 | ou_stateful | 0.0541 | 0.0466 | 1.1599 | -0.1407 | 0.4115 | 190.3 |
| universe_size | in_top_1000 | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| objective | sharpe_lam0 | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| objective | sharpe_lam0.05 | fourier_p3 | 0.0898 | 0.0408 | 2.1991 | -0.1030 | 0.3161 | 729.5 |
| objective | mean_variance_lam0 | fourier_p3 | 0.0924 | 0.0453 | 2.0388 | -0.0935 | 0.3456 | 729.5 |
| training_window | 2y | fourier_p3 | 0.0634 | 0.0423 | 1.5012 | -0.0843 | 0.2485 | 729.6 |
| training_window | 4y | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| training_window | 6y | fourier_p3 | 0.0889 | 0.0411 | 2.1661 | -0.0805 | 0.3226 | 729.6 |
| implementation_pnl | residual_pnl_close | ou_stateful | 0.0541 | 0.0466 | 1.1599 | -0.1407 | 0.4115 | 190.3 |
| implementation_pnl | residual_pnl_close | fourier_p3 | 0.0897 | 0.0408 | 2.1976 | -0.1027 | 0.3178 | 729.6 |
| implementation_pnl | excess_return_pnl_close | ou_stateful | 0.0853 | 0.0581 | 1.4686 | -0.1274 | 0.4123 | 190.3 |
| implementation_pnl | excess_return_pnl_close | fourier_p3 | 0.1302 | 0.0831 | 1.5664 | -0.2268 | 0.3276 | 729.5 |
| implementation_pnl | next_day_open_pnl | ou_stateful | 0.1050 | 0.0652 | 1.6096 | -0.0898 | 0.4142 | 190.3 |
| implementation_pnl | next_day_open_pnl | fourier_p3 | 0.1560 | 0.0961 | 1.6230 | -0.2587 | 0.3683 | 729.6 |
| neural_inputs_arch | cnn_tr_d64_L2_res_only | cnn_transformer | 0.1046 | 0.0410 | 2.5525 | -0.1394 | 0.5919 | 729.5 |