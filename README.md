# CATScaler: reproduction of the base paper

Re-implementation of **F. Meng, H. Dai, G. Cong, B. Zhu, H. Zhao, "CATScaler: A
Convolution-Augmented Transformer Scaling Framework for Cloud-Native Applications",
IEEE Trans. Services Computing 18(5), 2025, doi:10.1109/TSC.2025.3592383**.
The paper links no code of its own; everything here is written from the paper's description.

## What maps to what

| Paper | Code |
|---|---|
| Resource extractor (Prometheus) | `catscaler/service.py` → `Prometheus` |
| Z-score, chronological 80/10/10 split, sliding windows (Sec. III-C, Eq. 3) | `catscaler/data/windows.py` |
| RevIN, moving-average trend/residual split (Eq. 4) | `catscaler/models/catscaler.py` → `RevIN`, `MovingAvgDecomp` |
| Conv + attention residual encoder (Eq. 5), MLP decoder, `Y = X_res_out + W·X_tre_out` (Alg. 1) | `catscaler/models/catscaler.py` → `CATBlock`, `CATScaler` |
| Baselines (Table IV): Transformer, pCNN-LSTM, CNN-GRU, DLinear | `catscaler/models/baselines.py` |
| Ablations (Table V): Trans, Trans(MLP), +CAM, +RevIN | `catscaler/models/registry.py` |
| Training: Adam, lr 1e-3, batch 256, ≤100 epochs, early stop 5, MSE (Huawei) / SmoothL1 (Alibaba) | `catscaler/train.py` |
| LightGBM instance regressor with Table II features; ElasticNet/RF/XGBoost comparison (Table VII) | `catscaler/scaling/features.py`, `train_scaler.py` |
| Instance-number manager: FIFO queue, cool-down, temporal-interval check (Fig. 4) | `catscaler/scaling/manager.py` |
| HPA vs CATScaler comparison (Table VIII) | `catscaler/scaling/simulate.py` (trace replay, see caveats) |
| Flask service, CronJob retraining, K8s deployment | `catscaler/service.py`, `deploy/k8s/catscaler.yaml`, `Dockerfile` |

## Results

See [`outputs/REPORT.md`](outputs/REPORT.md): ours vs paper for Tables IV, V, VII, a Table VIII trace-replay proxy,
naive baselines, and the smoothing experiments. Model weights are not committed; re-run the scripts to recreate them.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Data: the **Huawei Private 2023** trace from <https://github.com/sir-lab/data-release>
(per-minute `cpu_usage`, `memory_usage`, `cpu_limit`, `memory_limit`, `instances`, `requests`).
Unzip into `data/huawei_private/raw/`, then build the cache (~15 s):

```bash
.venv/bin/python -m catscaler.data.huawei
```

## Run

```bash
./scripts/run_all.sh                 # every experiment; resumable; logs in outputs/logs/
./scripts/run_smooth.sh              # 5-/10-min bins and large-function runs (does smoothing close the gap?)
.venv/bin/python scripts/make_report.py   # outputs/REPORT.md + fig6_*.png
.venv/bin/python -m pytest -q tests
```

Single runs:

```bash
.venv/bin/python -m catscaler.train --model catscaler --pred-len 144          # Table IV row
.venv/bin/python -m catscaler.train --model catscaler --targets 0 1 --min-instances 8 \
    --n-functions 8 --run-name catscaler_cpumem_P144                         # forecaster for the scaler
.venv/bin/python -m catscaler.scaling.train_scaler --ckpt outputs/catscaler_cpumem_P144/best.pt
.venv/bin/python -m catscaler.scaling.simulate
.venv/bin/python -m catscaler.service --config configs/service.yaml --dry-run
```

## Deviations and assumptions (say these in the dissertation)

1. **Dataset.** Only Huawei Private is public. The paper's Alibaba dataset was collected inside Alibaba's
   production cluster and has not been released, so the Alibaba columns of Tables IV/V cannot be reproduced.
2. **Functions.** The paper doesn't say which of the 200 functions it used. Forecasting uses the 20
   best-covered functions; the scaler and replay use the 8 well-covered functions with ≥ 8 median
   instances (including #72 and #150, which the paper plots).
3. **Windows.** Per-minute data, T = P = 144 as in Table III. Windows never cross the trace's multi-day
   holes; gaps of ≤ 5 min are interpolated. Window stride 60 min (overlapping per-minute windows add
   little information and multiply training time).
4. **Target channel.** Forecasts are scored on CPU usage (channel 0) in z-score units. The scaler's
   forecaster is trained on CPU and memory.
5. **Model hyper-parameters** not given in the paper (d_model 64, 2 layers, 4 heads, moving-average
   kernel 25, conv kernel 3) are our choices.
6. **Pod_exp labels.** The paper doesn't say how its regression labels were made. Here a label is the
   number of pods that would keep the *realised* future CPU/memory at the target utilisation; the
   features use the *forecast*. LightGBM therefore learns to correct forecast error.
7. **Table VIII** in the paper is a live 4-node cluster running ClickHouse. `simulate.py` is a trace
   replay with explicit assumptions (demand independent of pod count, scale-up start-up delay,
   SLA = utilisation ≤ threshold). Use it for relative comparisons, and run the live-cluster
   experiment with `service.py` + `deploy/k8s` for the dissertation.
8. **Baselines** are compact re-implementations of each model family, not the original repositories.
9. **macOS:** PyTorch and LightGBM/XGBoost bundle different OpenMP runtimes; `catscaler.scaling`
   pins `OMP_NUM_THREADS=1` and loads the tree libraries first to avoid a segfault.
