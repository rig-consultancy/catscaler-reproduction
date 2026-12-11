"""Trace-driven autoscaling replay on the Huawei test split (Table VIII proxy).

The paper's Table VIII comes from a real 4-node cluster; this replay is an
offline proxy. Assumptions (state them when reporting):
  * total CPU/memory demand of a function (cores/MB) is independent of how
    many pods serve it; pods only change the capacity it is spread over;
  * a scale-up takes `startup` minutes to become usable, scale-down is instant;
  * a minute "violates the SLA" when CPU or memory utilisation of the serving
    pods exceeds `sla_util` (overload proxy for the paper's latency SLA).

Policies:
  hpa        Kubernetes HPA rule: desired = ceil(cur * util / target), 10 %
             tolerance, metrics lagged 1 min, 5-min scale-down stabilisation.
  catscaler  forecaster -> LightGBM -> ResourceManager (cool-down, FIFO,
             pre-scaling `startup` minutes ahead).
  oracle     pods required by the *actual* load each minute, no delay.

    python -m catscaler.scaling.simulate --scaler outputs/scaler/lightgbm_scaler.joblib
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from ..data.huawei import HuaweiTrace
from ..data.windows import prepare_function
from ..predictor import Forecaster
from .features import FEATURE_COLS, build_rows, required_pods
from .manager import DryRunBackend, ResourceManager


def capacity_series(requested: np.ndarray, startup: int) -> np.ndarray:
    """Effective pods: increases arrive `startup` minutes late, decreases are instant."""
    eff = np.empty(len(requested))
    pending: deque = deque()          # (ready_minute, pods) for in-flight scale-ups
    cur = float(requested[0])
    for i, r in enumerate(requested):
        if i and r != requested[i - 1]:
            if r > cur:
                pending.append((i + startup, r))
            else:                     # scale-down: instant, cancels larger in-flight ups
                cur = float(r)
                pending = deque(x for x in pending if x[1] <= r)
        while pending and pending[0][0] <= i:
            cur = max(cur, float(pending.popleft()[1]))
        eff[i] = min(cur, float(r))
    return eff


def evaluate(eff, cpu_tot, mem_tot, cpu_lim, mem_lim, requested, sla_util):
    u_cpu = cpu_tot / (eff * cpu_lim)
    u_mem = mem_tot / (eff * mem_lim)
    ok = ~(np.isnan(u_cpu) | np.isnan(u_mem))
    viol = np.maximum(u_cpu, u_mem)[ok] > sla_util
    return {"sla_violation_rate": float(viol.mean()), "cpu_util_avg": float(u_cpu[ok].mean()),
            "mem_util_avg": float(u_mem[ok].mean()), "pods_avg": float(eff[ok].mean()),
            "pod_minutes": float(eff[ok].sum()), "churn": float(np.abs(np.diff(requested)).sum()),
            "scale_actions": int((np.diff(requested) != 0).sum()), "minutes": int(ok.sum())}


def hpa_policy(cpu_tot, mem_tot, cpu_lim, mem_lim, init, target, min_p, max_p,
               tol=0.1, stabilization=5, lag=1):
    n = len(cpu_tot)
    req = np.empty(n); cur = init; recs = deque(maxlen=stabilization)
    for i in range(n):
        j = max(0, i - lag)
        ratio = np.nanmax([cpu_tot[j] / (cur * cpu_lim[j] * target), mem_tot[j] / (cur * mem_lim[j] * target)])
        desired = cur if (np.isnan(ratio) or abs(ratio - 1) <= tol) else int(np.ceil(cur * ratio))
        desired = int(min(max(desired, min_p), max_p))
        recs.append(desired)
        cur = desired if desired > cur else max(recs)  # scale-down stabilisation window
        req[i] = cur
    return req


def catscaler_policy(fc, scaler, s, lo, hi, target, min_p, max_p, decide_every, startup, cooldown):
    raw = s.raw
    starts = np.arange(lo - fc.T, hi - fc.T, decide_every)
    starts = starts[[np.isfinite(s.values[t: t + fc.T]).all() for t in starts]]
    rows = build_rows(fc, s, starts, [target], horizon_stride=1)
    rows["cpu_exp"] = target; rows["mem_exp"] = target
    rows["pods_hat"] = np.clip(np.round(scaler["model"].predict(rows[FEATURE_COLS])), min_p, max_p)
    init = int(required_pods(raw.cpu_total[lo], raw.mem_total[lo], target, target,
                             raw.cpu_limit[lo], raw.memory_limit[lo]))
    backend = DryRunBackend()
    mgr = ResourceManager(backend, cooldown_s=cooldown * 60, interval_s=60, lead_s=startup * 60)
    mgr.register("f", init, min_p, max_p)
    plans = {int(t0 + fc.T): g for t0, g in rows.groupby(rows["t"] - rows["horizon"] - fc.T)}
    req = np.empty(hi - lo)
    for i in range(lo, hi):
        if i in plans:   # new forecast available at minute i (first future step is i)
            g = plans[i]
            mgr.submit_plan("f", [(float(t) * 60, int(p)) for t, p in zip(g["t"], g["pods_hat"])])
        mgr.step(float(i) * 60)
        req[i - lo] = mgr.apis["f"].replicas
    return req


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scaler", default="outputs/scaler/lightgbm_scaler.joblib")
    p.add_argument("--data", default="data/huawei_private/huawei_private.npz")
    p.add_argument("--target", type=float, default=0.6, help="target avg CPU & memory utilisation")
    p.add_argument("--sla-util", type=float, default=0.9)
    p.add_argument("--startup", type=int, default=2, help="pod start-up delay (min)")
    p.add_argument("--cooldown", type=int, default=3, help="scaling cool-down (min)")
    p.add_argument("--decide-every", type=int, default=10, help="forecast interval (min)")
    p.add_argument("--min-pods", type=int, default=1)
    p.add_argument("--max-pods", type=int, default=200)
    p.add_argument("--functions", type=int, nargs="*", default=None)
    p.add_argument("--out", default="outputs/simulation.json")
    a = p.parse_args(argv)

    scaler = joblib.load(a.scaler)
    fc = Forecaster(scaler["ckpt"])
    trace = HuaweiTrace(a.data)
    fids = a.functions or fc.functions
    per_fn, totals = {}, {k: [] for k in ("hpa", "catscaler", "oracle")}
    for f in fids:
        s = prepare_function(trace, f, fc.T, fc.P)
        raw = s.raw
        L = len(raw); lo = int(L * 0.9) + fc.T; hi = L - fc.P
        c, m = raw.cpu_total.to_numpy()[lo:hi], raw.mem_total.to_numpy()[lo:hi]
        cl, ml = raw.cpu_limit.to_numpy()[lo:hi], raw.memory_limit.to_numpy()[lo:hi]
        oracle = np.clip(np.nan_to_num(required_pods(c, m, a.target, a.target, cl, ml), nan=1),
                         a.min_pods, a.max_pods)
        req = {
            "oracle": oracle,
            "hpa": hpa_policy(c, m, cl, ml, int(oracle[0]), a.target, a.min_pods, a.max_pods),
            "catscaler": catscaler_policy(fc, scaler, s, lo, hi, a.target, a.min_pods, a.max_pods,
                                          a.decide_every, a.startup, a.cooldown),
        }
        per_fn[f] = {}
        for k, r in req.items():
            eff = r.astype(float) if k == "oracle" else capacity_series(r, a.startup)
            per_fn[f][k] = evaluate(eff, c, m, cl, ml, r, a.sla_util)
            totals[k].append(per_fn[f][k])
        print(f"fn {f:3d}  " + "  ".join(
            f"{k}: viol={v['sla_violation_rate']:.3%} cpu={v['cpu_util_avg']:.2f} pods={v['pods_avg']:.1f}"
            for k, v in per_fn[f].items()), flush=True)

    summary = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in totals.items()}
    print("\nMEAN over functions")
    for k, v in summary.items():
        print(f"  {k:10s} viol={v['sla_violation_rate']:.3%}  cpu_util={v['cpu_util_avg']:.3f}  "
              f"mem_util={v['mem_util_avg']:.3f}  pods={v['pods_avg']:.2f}  churn={v['churn']:.0f}  "
              f"actions={v['scale_actions']:.0f}")
    Path(a.out).write_text(json.dumps({"args": vars(a), "summary": summary, "per_function": per_fn}, indent=2))


if __name__ == "__main__":
    main()
