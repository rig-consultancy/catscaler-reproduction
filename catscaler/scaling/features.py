"""Regression dataset for the proactive scaler (paper Sec. III-D, Table II).

One row per (decision time t, function, future step h):

  hour, week          time features of step t+h                  (Table II)
  cpu_total_pred      forecast CPU cores used at t+h             (CPU_total)
  mem_total_pred      forecast MB used at t+h                    (Mem_total)
  cpu_mem             forecast cpu_usage * memory_usage          (CPU_Mem)
  cpu_exp, mem_exp    target average utilisation                 (CPU_exp, Mem_exp)
  cpu_total_hist,     mean of the last T steps (historical workload)
  mem_total_hist
  instances_now       current number of instances
  cpu_limit,          per-pod limits (needed to pool functions with
  mem_limit           different pod sizes in one regressor)
  horizon             h

Label (Pod_exp): pods needed so that the *realised* load at t+h sits at the
target utilisation:
    max(ceil(cpu_total_true / (cpu_exp * cpu_limit)),
        ceil(mem_total_true / (mem_exp * mem_limit)))
The paper does not publish how its labels were produced; this definition is
our assumption and should be stated as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.windows import FEATURES, SeriesSplit
from ..predictor import Forecaster

FEATURE_COLS = ["hour", "week", "cpu_total_pred", "mem_total_pred", "cpu_mem", "cpu_exp",
                "mem_exp", "cpu_total_hist", "mem_total_hist", "instances_now", "cpu_limit",
                "mem_limit", "horizon"]
CPU, MEM, INST = FEATURES.index("cpu_usage"), FEATURES.index("memory_usage"), FEATURES.index("instances")


def required_pods(cpu_total, mem_total, cpu_exp, mem_exp, cpu_limit, mem_limit, min_pods=1):
    need_cpu = np.ceil(cpu_total / (cpu_exp * cpu_limit) - 1e-9)
    need_mem = np.ceil(mem_total / (mem_exp * mem_limit) - 1e-9)
    return np.maximum(np.maximum(need_cpu, need_mem), min_pods)


def build_rows(fc: Forecaster, s: SeriesSplit, starts: np.ndarray, targets_grid,
               horizon_stride: int = 6, rng: np.random.Generator | None = None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    if len(starts) == 0:
        return pd.DataFrame(columns=FEATURE_COLS + ["pods", "fid", "t"])
    T, P = fc.T, fc.P
    raw = s.raw
    pred = fc.predict_series(s, starts)                          # (B, P, N) raw units
    hs = np.arange(0, P, horizon_stride)
    cpu_lim = raw["cpu_limit"].to_numpy(); mem_lim = raw["memory_limit"].to_numpy()
    inst = raw["instances"].to_numpy()
    cpu_tot = raw["cpu_total"].to_numpy(); mem_tot = raw["mem_total"].to_numpy()
    time_s = raw["time"].to_numpy(); day = raw["day"].to_numpy()

    rows = []
    for b, t0 in enumerate(starts):
        now = t0 + T - 1                               # last observed step
        fut = t0 + T + hs                              # absolute indices of t+h
        n_now = inst[now]
        cpu_exp = rng.choice(targets_grid, size=len(hs))
        mem_exp = rng.choice(targets_grid, size=len(hs))
        cpu_u, mem_u = pred[b, hs, CPU], pred[b, hs, MEM]
        rows.append(pd.DataFrame({
            "hour": (time_s[fut] % 86400) // 3600,
            "week": day[fut] % 7,
            "cpu_total_pred": np.clip(cpu_u, 0, None) * cpu_lim[now] * n_now,
            "mem_total_pred": np.clip(mem_u, 0, None) * mem_lim[now] * n_now,
            "cpu_mem": np.clip(cpu_u, 0, None) * np.clip(mem_u, 0, None),
            "cpu_exp": cpu_exp, "mem_exp": mem_exp,
            "cpu_total_hist": cpu_tot[t0: t0 + T].mean(),
            "mem_total_hist": mem_tot[t0: t0 + T].mean(),
            "instances_now": n_now, "cpu_limit": cpu_lim[now], "mem_limit": mem_lim[now],
            "horizon": hs,
            "pods": required_pods(cpu_tot[fut], mem_tot[fut], cpu_exp, mem_exp,
                                  cpu_lim[fut], mem_lim[fut]),
            "fid": s.fid, "t": fut,
        }))
    return pd.concat(rows, ignore_index=True)
