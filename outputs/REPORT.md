# CATScaler reproduction: results (Huawei Private 2023)

Ours = this reimplementation; Paper = Meng et al. Table IV/V. Errors are on z-scored CPU usage.

## Table IV: forecasting accuracy

| Pred_step | Method | Ours MSE | Ours MAE | Ours RMSE | Paper MSE | Paper MAE | Paper RMSE | epochs |
|---|---|---|---|---|---|---|---|---|
| 48 | Transformer | 0.200 | 0.252 | 0.447 | 0.160 | 0.162 | 0.400 | 16 |
| 48 | pCNN-LSTM | 0.210 | 0.265 | 0.458 | 0.170 | 0.180 | 0.403 | 15 |
| 48 | CNN-GRU | 0.211 | 0.265 | 0.459 | 0.164 | 0.160 | 0.407 | 13 |
| 48 | DLinear | 0.208 | 0.267 | 0.456 | 0.078 | 0.135 | 0.279 | 8 |
| 48 | CATScaler | 0.205 | 0.255 | 0.453 | 0.032 | 0.081 | 0.178 | 11 |
| 96 | Transformer | 0.335 | 0.333 | 0.579 | 0.168 | 0.161 | 0.410 | 9 |
| 96 | pCNN-LSTM | 0.343 | 0.339 | 0.586 | 0.179 | 0.182 | 0.418 | 20 |
| 96 | CNN-GRU | 0.334 | 0.330 | 0.578 | 0.163 | 0.170 | 0.404 | 11 |
| 96 | DLinear | 0.344 | 0.339 | 0.586 | 0.125 | 0.183 | 0.354 | 9 |
| 96 | CATScaler | 0.332 | 0.316 | 0.576 | 0.038 | 0.092 | 0.196 | 18 |
| 144 | Transformer | 0.350 | 0.361 | 0.592 | 0.183 | 0.191 | 0.428 | 9 |
| 144 | pCNN-LSTM | 0.358 | 0.367 | 0.598 | 0.181 | 0.184 | 0.425 | 19 |
| 144 | CNN-GRU | 0.340 | 0.358 | 0.583 | 0.165 | 0.186 | 0.406 | 20 |
| 144 | DLinear | 0.347 | 0.361 | 0.589 | 0.113 | 0.169 | 0.336 | 7 |
| 144 | CATScaler | 0.370 | 0.354 | 0.608 | 0.042 | 0.096 | 0.205 | 11 |

## Table V: ablation (P=144)

| Variant | Ours MSE | Ours MAE | Ours RMSE | Paper MSE | Paper MAE | Paper RMSE |
|---|---|---|---|---|---|---|
| Transformer | 0.350 | 0.361 | 0.592 | 0.183 | 0.191 | 0.428 |
| Trans(MLP) | 0.323 | 0.349 | 0.568 | 0.164 | 0.179 | 0.400 |
| Trans(MLP)+CAM | 0.357 | 0.381 | 0.597 | 0.053 | 0.114 | 0.230 |
| CATScaler | 0.370 | 0.354 | 0.608 | 0.042 | 0.096 | 0.205 |

## Table VII: instance-count regression (test split)

Errors in pods; *_norm divides by the label std (27.68).

| Method | MSE | MAE | RMSE | MSE_norm | MAE_norm | RMSE_norm |
|---|---|---|---|---|---|---|
| formula_on_forecast | 218.374 | 4.574 | 14.777 | 0.285 | 0.165 | 0.534 |
| ElasticNet | 294.694 | 8.896 | 17.167 | 0.385 | 0.321 | 0.620 |
| RandomForest | 257.971 | 5.901 | 16.061 | 0.337 | 0.213 | 0.580 |
| XGBoost | 250.500 | 5.728 | 15.827 | 0.327 | 0.207 | 0.572 |
| LightGBM | 250.844 | 6.034 | 15.838 | 0.327 | 0.218 | 0.572 |

## Table VIII proxy: trace replay (not a live-cluster test)

target util 0.6, SLA = util <= 0.9, pod start-up 2 min, cool-down 3 min, re-forecast every 10 min. Mean over functions.

| Policy | SLA violation | CPU util | Mem util | avg pods | churn | scale actions |
|---|---|---|---|---|---|---|
| hpa | 0.664% | 0.376 | 0.482 | 20.23 | 9936 | 952 |
| catscaler | 5.112% | 0.419 | 0.520 | 16.91 | 4764 | 1444 |
| oracle | 0.000% | 0.388 | 0.492 | 18.53 | 34729 | 4758 |

## Naive reference (same test windows, z-scored CPU, MSE)

| Pred_step | last value | mean of input window | repeat input window |
|---|---|---|---|
| 48 | 0.371 | 0.309 | 0.666 |
| 96 | 0.426 | 0.428 | 0.709 |
| 144 | 0.421 | 0.469 | 0.678 |

## Reading the results

* **Not reproduced: the paper's error level.** Our CATScaler P144 MSE is 0.370 against the paper's 0.042. Every learned model lands between 0.20 and 0.37, which is about 17–35 % better than the best naive forecast (35 % at P48, ~20 % at P96, ~17 % at P144).
* **Not reproduced: the ranking.** All five models fall within about 0.02 MSE of one another. CATScaler is not clearly best, and Transformer wins at P48.
* **Not reproduced: the ablation.** Conv/RevIN show no monotone gain (Trans(MLP) 0.323, +CAM 0.357, full 0.370).
* **Table VII:** XGBoost ≈ LightGBM > RandomForest > ElasticNet, which matches the paper's ordering among the learned models. The plain formula applied to the forecast beats all of them.
* **Replay:** CATScaler uses 16 % fewer pods and half the churn of HPA, with higher utilisation. It has more SLA violations (5.1 % vs 0.7 %) at target 0.6. This is the usual cost/SLA trade-off; tune `--target` for it.
* **Likely causes of the gap:**
  * unknown function selection, aggregation and normalisation (for example, the paper may score raw usage on smoother aggregated series);
  * window stride 60;
  * unpublished model sizes.
  * No single run setting recovers MSE 0.04 on this per-minute data. Report the gap honestly in the dissertation.

## Does smoother data close the gap? (P=144, z-scored CPU, test MSE)

Script: `scripts/run_smooth.sh`. "Best naive" is the better of last-value and input-window mean on the same test windows.

| Data | CATScaler | DLinear | Transformer | CNN-GRU | pCNN-LSTM | Best naive |
|---|---|---|---|---|---|---|
| 1-min, 20 functions (main run) | 0.370 | 0.347 | 0.350 | 0.340 | 0.358 | 0.421 |
| 5-min means | **0.340** | 0.546 | 0.389 | 0.437 | 0.533 | 0.746 |
| 10-min means (P = 24 h) | 0.180 | **0.142** | 0.149 | 0.231 | 0.242 | 0.512 |
| 1-min, 8 large functions (≥ 8 pods) | 0.261 | 0.254 | **0.246** | – | – | 0.306 |

* **Smoothing reduces the gap with the paper but does not close it.** The best error (0.142 with 10-min bins) is still about 3× the paper's 0.042.
* **CATScaler ranks first only with 5-min bins**, ahead of the next model by 13 % and of naive by 54 %. That is the only setting where the paper's ranking reproduces.
* **Larger functions are easier to forecast, but naive is easier there too.** On them the models beat naive by only ~15–20 %.
* **Conclusion for RQ1:** the architecture and pipeline reproduce. The reported error level and consistent superiority do not reproduce under any data setting we could infer from the paper.
