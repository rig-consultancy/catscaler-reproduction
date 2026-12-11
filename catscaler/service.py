"""CATScaler service: Flask API + proactive scaling loop (paper Fig. 2).

  Resource extractor  -> Prometheus range queries (per API, 1-min resolution)
  Predictor           -> forecaster checkpoint (CNN-augmented Transformer)
  Proactive scaler    -> LightGBM instance regressor -> ResourceManager -> K8s

Run locally against a cluster (kubeconfig) in dry-run mode:
    python -m catscaler.service --config configs/service.yaml --dry-run
Endpoints:
    GET  /healthz
    POST /predict   {"history": [[cpu_usage, memory_usage, requests, instances], ...] (T rows),
                     "cpu_limit": 1.0, "memory_limit": 512, "cpu_exp": 0.6, "mem_exp": 0.6}
    GET  /plans     last plan computed for each API
"""
from __future__ import annotations

from . import scaling  # noqa: F401  load before torch (OpenMP clash, see scaling/__init__.py)

import argparse
import logging
import threading
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests
import yaml
from flask import Flask, jsonify, request

from .data.windows import FEATURES, LOG_FEATURES
from .predictor import Forecaster
from .scaling.features import CPU, FEATURE_COLS, MEM
from .scaling.manager import DryRunBackend, KubernetesBackend, ResourceManager

log = logging.getLogger("catscaler")


class Prometheus:
    def __init__(self, url: str, timeout: float = 10.0):
        self.url, self.timeout = url.rstrip("/"), timeout

    def range(self, query: str, minutes: int, step: str = "60s") -> np.ndarray:
        end = time.time()
        r = requests.get(f"{self.url}/api/v1/query_range", timeout=self.timeout, params={
            "query": query, "start": end - minutes * 60, "end": end, "step": step})
        r.raise_for_status()
        res = r.json()["data"]["result"]
        if not res:
            return np.full(minutes + 1, np.nan)
        vals = np.array([float(v) for _, v in res[0]["values"]])
        return vals[-(minutes + 1):]


def stats(history: np.ndarray):
    h = history.astype(np.float64).copy()
    for j, n in enumerate(FEATURES):
        if n in LOG_FEATURES:
            h[:, j] = np.log1p(np.clip(h[:, j], 0, None))
    mean, std = h.mean(0), h.std(0)
    std[std < 1e-8] = 1.0
    return mean, std


def plan_from_history(fc: Forecaster, scaler, history: np.ndarray, cpu_limit: float,
                      mem_limit: float, cpu_exp: float, mem_exp: float, now: datetime,
                      min_pods: int, max_pods: int):
    """history: (T, 4) raw [cpu_usage, memory_usage, requests, instances] -> per-minute pods."""
    mean, std = stats(history)
    pred = fc.predict_raw(history, mean, std)                     # (P, N)
    n_now = max(1.0, float(history[-1, FEATURES.index("instances")]))
    cpu_tot_hist = history[:, CPU] * cpu_limit * history[:, FEATURES.index("instances")]
    mem_tot_hist = history[:, MEM] * mem_limit * history[:, FEATURES.index("instances")]
    hs = np.arange(fc.P)
    ts = pd.Timestamp(now) + pd.to_timedelta(hs + 1, unit="min")
    cpu_u, mem_u = np.clip(pred[:, CPU], 0, None), np.clip(pred[:, MEM], 0, None)
    rows = pd.DataFrame({
        "hour": ts.hour, "week": ts.dayofweek,
        "cpu_total_pred": cpu_u * cpu_limit * n_now, "mem_total_pred": mem_u * mem_limit * n_now,
        "cpu_mem": cpu_u * mem_u, "cpu_exp": cpu_exp, "mem_exp": mem_exp,
        "cpu_total_hist": cpu_tot_hist.mean(), "mem_total_hist": mem_tot_hist.mean(),
        "instances_now": n_now, "cpu_limit": cpu_limit, "mem_limit": mem_limit, "horizon": hs,
    })
    pods = np.clip(np.round(scaler["model"].predict(rows[FEATURE_COLS])), min_pods, max_pods).astype(int)
    return pred, pods


def create_app(fc: Forecaster, scaler, plans: dict) -> Flask:
    app = Flask(__name__)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "seq_len": fc.T, "pred_len": fc.P}

    @app.post("/predict")
    def predict():
        body = request.get_json(force=True)
        hist = np.asarray(body["history"], dtype=float)
        if hist.shape != (fc.T, len(FEATURES)):
            return jsonify(error=f"history must be shape ({fc.T}, {len(FEATURES)}) in order {FEATURES}"), 400
        pred, pods = plan_from_history(
            fc, scaler, hist, float(body.get("cpu_limit", 1.0)), float(body.get("memory_limit", 512)),
            float(body.get("cpu_exp", 0.6)), float(body.get("mem_exp", 0.6)), datetime.now(timezone.utc),
            int(body.get("min_pods", 1)), int(body.get("max_pods", 100)))
        return jsonify(predicted_cpu_usage=pred[:, CPU].tolist(),
                       predicted_memory_usage=pred[:, MEM].tolist(),
                       recommended_pods=pods.tolist())

    @app.get("/plans")
    def get_plans():
        return jsonify(plans)

    return app


def scaling_loop(cfg, fc, scaler, mgr: ResourceManager, plans: dict, stop: threading.Event):
    prom = Prometheus(cfg["prometheus_url"])
    every = cfg.get("forecast_every_s", 600)
    last_forecast = 0.0
    while not stop.is_set():
        now = time.time()
        if now - last_forecast >= every:
            last_forecast = now
            for api in cfg["apis"]:
                try:
                    q = api["queries"]
                    cols = [prom.range(q[k], fc.T - 1) for k in FEATURES]
                    hist = pd.DataFrame(np.stack(cols, 1)).ffill().bfill().to_numpy()
                    if np.isnan(hist).any():
                        log.warning("%s: incomplete metrics, skipping", api["name"]); continue
                    _, pods = plan_from_history(
                        fc, scaler, hist, api["cpu_limit"], api["memory_limit"], api["cpu_exp"],
                        api["mem_exp"], datetime.now(timezone.utc), api["min_pods"], api["max_pods"])
                    mgr.submit_plan(api["name"], [(now + 60 * (h + 1), int(p)) for h, p in enumerate(pods)])
                    plans[api["name"]] = {"at": now, "pods": pods.tolist()}
                    log.info("%s: plan next 10 min %s", api["name"], pods[:10].tolist())
                except Exception as e:  # keep the loop alive; report and continue
                    log.exception("%s: forecast failed: %s", api["name"], e)
        mgr.step(time.time())
        stop.wait(cfg.get("tick_s", 15))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/service.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-loop", action="store_true", help="serve /predict only")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.config))
    scaler = joblib.load(cfg["scaler_path"])
    fc = Forecaster(cfg.get("forecaster_ckpt", scaler["ckpt"]), device=cfg.get("device", "cpu"))
    plans: dict = {}
    if not a.no_loop:
        backend = DryRunBackend() if a.dry_run else KubernetesBackend(
            cfg.get("namespace", "default"), in_cluster=cfg.get("in_cluster", True))
        mgr = ResourceManager(backend, cooldown_s=cfg.get("cooldown_s", 180),
                              lead_s=cfg.get("startup_s", 60))
        for api in cfg["apis"]:
            mgr.register(api["name"], api.get("initial_replicas", api["min_pods"]),
                         api["min_pods"], api["max_pods"])
        threading.Thread(target=scaling_loop, args=(cfg, fc, scaler, mgr, plans, threading.Event()),
                         daemon=True).start()
    create_app(fc, scaler, plans).run(host="0.0.0.0", port=cfg.get("port", 8080))


if __name__ == "__main__":
    main()
