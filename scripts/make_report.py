"""Collect outputs/*/metrics.json into paper-style tables and plot Fig. 6-style curves.

    .venv/bin/python scripts/make_report.py      -> outputs/REPORT.md, outputs/fig6_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

# Paper Table IV (Huawei) and Table V for side-by-side comparison.
PAPER_T4 = {
    48: {"transformer": (0.160, 0.162, 0.400), "pcnn_lstm": (0.170, 0.180, 0.403), "cnn_gru": (0.164, 0.160, 0.407),
         "dlinear": (0.078, 0.135, 0.279), "catscaler": (0.032, 0.081, 0.178)},
    96: {"transformer": (0.168, 0.161, 0.410), "pcnn_lstm": (0.179, 0.182, 0.418), "cnn_gru": (0.163, 0.170, 0.404),
         "dlinear": (0.125, 0.183, 0.354), "catscaler": (0.038, 0.092, 0.196)},
    144: {"transformer": (0.183, 0.191, 0.428), "pcnn_lstm": (0.181, 0.184, 0.425), "cnn_gru": (0.165, 0.186, 0.406),
          "dlinear": (0.113, 0.169, 0.336), "catscaler": (0.042, 0.096, 0.205)},
}
PAPER_T5 = {"transformer": (0.183, 0.191, 0.428), "trans_mlp": (0.164, 0.179, 0.400),
            "trans_mlp_cam": (0.053, 0.114, 0.230), "catscaler": (0.042, 0.096, 0.205)}
NAMES = {"transformer": "Transformer", "pcnn_lstm": "pCNN-LSTM", "cnn_gru": "CNN-GRU", "dlinear": "DLinear",
         "catscaler": "CATScaler", "trans_mlp": "Trans(MLP)", "trans_mlp_cam": "Trans(MLP)+CAM"}


def load(run):
    f = OUT / run / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


def fmt(t):
    return " | ".join(f"{v:.3f}" for v in t) if t else "– | – | –"


def main():
    lines = ["# CATScaler reproduction: results (Huawei Private 2023)", "",
             "Ours = this reimplementation; Paper = Meng et al. Table IV/V. Errors are on z-scored CPU usage.", ""]
    lines += ["## Table IV: forecasting accuracy", "",
              "| Pred_step | Method | Ours MSE | Ours MAE | Ours RMSE | Paper MSE | Paper MAE | Paper RMSE | epochs |",
              "|---|---|---|---|---|---|---|---|---|"]
    for P in (48, 96, 144):
        for m in ("transformer", "pcnn_lstm", "cnn_gru", "dlinear", "catscaler"):
            r = load(f"{m}_P{P}")
            ours = (r["test"]["mse"], r["test"]["mae"], r["test"]["rmse"]) if r else None
            lines.append(f"| {P} | {NAMES[m]} | {fmt(ours)} | {fmt(PAPER_T4[P][m])} | {r['epochs_run'] if r else '–'} |")
    lines += ["", "## Table V: ablation (P=144)", "",
              "| Variant | Ours MSE | Ours MAE | Ours RMSE | Paper MSE | Paper MAE | Paper RMSE |", "|---|---|---|---|---|---|---|"]
    for m in ("transformer", "trans_mlp", "trans_mlp_cam", "catscaler"):
        r = load(f"{m}_P144")
        ours = (r["test"]["mse"], r["test"]["mae"], r["test"]["rmse"]) if r else None
        lines.append(f"| {NAMES[m]} | {fmt(ours)} | {fmt(PAPER_T5[m])} |")

    t7 = OUT / "scaler" / "table7.json"
    if t7.exists():
        d = json.loads(t7.read_text())
        lines += ["", "## Table VII: instance-count regression (test split)", "",
                  f"Errors in pods; *_norm divides by the label std ({d['label_std']:.2f}).", "",
                  "| Method | MSE | MAE | RMSE | MSE_norm | MAE_norm | RMSE_norm |", "|---|---|---|---|---|---|---|"]
        for k, v in d["results"].items():
            lines.append(f"| {k} | {v['mse']:.3f} | {v['mae']:.3f} | {v['rmse']:.3f} | "
                         f"{v['mse_norm']:.3f} | {v['mae_norm']:.3f} | {v['rmse_norm']:.3f} |")
    sim = OUT / "simulation.json"
    if sim.exists():
        d = json.loads(sim.read_text())
        a = d["args"]
        lines += ["", "## Table VIII proxy: trace replay (not a live-cluster test)", "",
                  f"target util {a['target']}, SLA = util <= {a['sla_util']}, pod start-up {a['startup']} min, "
                  f"cool-down {a['cooldown']} min, re-forecast every {a['decide_every']} min. Mean over functions.", "",
                  "| Policy | SLA violation | CPU util | Mem util | avg pods | churn | scale actions |",
                  "|---|---|---|---|---|---|---|"]
        for k in ("hpa", "catscaler", "oracle"):
            v = d["summary"][k]
            lines.append(f"| {k} | {v['sla_violation_rate']:.3%} | {v['cpu_util_avg']:.3f} | {v['mem_util_avg']:.3f} | "
                         f"{v['pods_avg']:.2f} | {v['churn']:.0f} | {v['scale_actions']:.0f} |")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot_fig6()


def plot_fig6():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [f"{m}_P144" for m in ("transformer", "pcnn_lstm", "cnn_gru", "dlinear", "catscaler")]
    preds = {r: np.load(OUT / r / "test_preds.npz") for r in runs if (OUT / r / "test_preds.npz").exists()}
    if "catscaler_P144" not in preds:
        return
    from catscaler.data.huawei import HuaweiTrace
    from catscaler.data.windows import prepare_function
    ref = preds["catscaler_P144"]
    fids = list(ref["functions"])
    trace = HuaweiTrace(ROOT / "data/huawei_private/huawei_private.npz")
    for fid in [f for f in (72, 150) if f in fids] or fids[:2]:
        sid = fids.index(fid)
        rows = np.where(ref["meta"][:, 0] == sid)[0]
        i = rows[len(rows) // 2]
        start = ref["meta"][i, 1]
        s = prepare_function(trace, int(fid), 144, 144, stride=(60, 60, 60))
        hist = s.values[start: start + 288, 0]
        plt.figure(figsize=(9, 3))
        plt.plot(range(288), hist, lw=1, label="Actual")
        for r, z in preds.items():
            j = np.where((z["meta"][:, 0] == sid) & (z["meta"][:, 1] == start))[0]
            if len(j):
                plt.plot(range(144, 288), z["pred"][j[0], :, 0], lw=1.2 if "catscaler" in r else 0.9,
                         ls="-" if "catscaler" in r else "--", label=NAMES[r.rsplit("_P", 1)[0]])
        plt.axvline(144, color="gray", ls=":")
        plt.title(f"API {fid}: 144-step forecast (z-scored CPU usage)")
        plt.xlabel("Time step (min)"); plt.legend(fontsize=7, ncol=3); plt.tight_layout()
        plt.savefig(OUT / f"fig6_api{fid}.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
