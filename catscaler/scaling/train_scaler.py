"""Train the instance-count regressor and compare models (paper Table VII).

Regressors are fitted on forecasts made over the *validation* split (out of
sample for the forecaster) and scored on forecasts over the *test* split.

    python -m catscaler.scaling.train_scaler --ckpt outputs/catscaler_cpumem_P144/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ..data.huawei import HuaweiTrace
from ..data.windows import prepare_function
from ..predictor import Forecaster
from .features import FEATURE_COLS, build_rows, required_pods

TARGET_GRID = np.round(np.arange(0.3, 0.81, 0.1), 2)


def regressors(seed: int):
    return {
        "ElasticNet": make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=8, subsample=0.8,
                                colsample_bytree=0.8, random_state=seed, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1),
    }


def scores(y, p, scale):
    """Raw pod-count errors, plus errors on labels divided by `scale`
    (train-set label std) so magnitudes are comparable to the paper's table."""
    mse = mean_squared_error(y, p)
    mse_n = mean_squared_error(y / scale, p / scale)
    return {"mse": mse, "mae": mean_absolute_error(y, p), "rmse": mse ** 0.5,
            "mse_norm": mse_n, "mae_norm": mean_absolute_error(y / scale, p / scale),
            "rmse_norm": mse_n ** 0.5}


def build_tables(fc: Forecaster, trace: HuaweiTrace, stride: int, horizon_stride: int, seed: int):
    rng = np.random.default_rng(seed)
    tables = {"val": [], "test": []}
    series = {}
    for f in fc.functions:
        s = prepare_function(trace, f, fc.T, fc.P, stride=(stride, stride, stride))
        series[f] = s
        for split in tables:
            tables[split].append(build_rows(fc, s, s.starts[split], TARGET_GRID, horizon_stride, rng))
    return pd.concat(tables["val"], ignore_index=True), pd.concat(tables["test"], ignore_index=True), series


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data/huawei_private/huawei_private.npz")
    p.add_argument("--stride", type=int, default=60)
    p.add_argument("--horizon-stride", type=int, default=6)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--out", default="outputs/scaler")
    a = p.parse_args(argv)

    fc = Forecaster(a.ckpt)
    assert {0, 1} <= set(fc.targets), "scaler needs a forecaster trained with --targets 0 1"
    trace = HuaweiTrace(a.data)
    tr, te, _ = build_tables(fc, trace, a.stride, a.horizon_stride, a.seed)
    print(f"rows: fit(val)={len(tr)} test={len(te)}  pods mean={tr.pods.mean():.1f} max={tr.pods.max():.0f}")

    scale = float(tr["pods"].std())
    results = {"formula_on_forecast": scores(te["pods"].to_numpy(), required_pods(
        te.cpu_total_pred, te.mem_total_pred, te.cpu_exp, te.mem_exp, te.cpu_limit, te.mem_limit).to_numpy(), scale)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, model in regressors(a.seed).items():
        model.fit(tr[FEATURE_COLS], tr["pods"])
        pred = np.clip(model.predict(te[FEATURE_COLS]), 1, None)
        results[name] = scores(te["pods"].to_numpy(), pred, scale)
        print(f"{name:20s} " + "  ".join(f"{k}={v:.4f}" for k, v in results[name].items()))
        if name == "LightGBM":
            joblib.dump({"model": model, "features": FEATURE_COLS, "ckpt": a.ckpt}, out / "lightgbm_scaler.joblib")
    print(f"{'formula_on_forecast':20s} " + "  ".join(f"{k}={v:.4f}" for k, v in results["formula_on_forecast"].items()))
    (out / "table7.json").write_text(json.dumps({"label_std": scale, "results": results}, indent=2))


if __name__ == "__main__":
    main()
