"""Train / evaluate a workload forecaster (paper Sec. IV-A2, IV-B).

Example:
    python -m catscaler.train --model catscaler --pred-len 144
    python -m catscaler.train --model dlinear --pred-len 48 --n-functions 20

Metrics (MSE/MAE/RMSE, Eq. 6) are computed on the z-scored test split over the
target channels, which is the scale the paper's Table IV numbers are on.
Outputs go to outputs/<run>/ : best.pt, metrics.json, test_preds.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data.huawei import HuaweiTrace
from .data.windows import FEATURES, WindowDataset, prepare_function, select_functions
from .models.registry import build_model


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, targets, device, loss_fn=None, keep=False):
    model.eval()
    se = ae = n = 0.0
    loss_sum, batches = 0.0, 0
    keep_p, keep_y, keep_meta = [], [], []
    for x, y, sid, s in loader:
        x, y = x.to(device), y.to(device)
        p = model(x)[..., targets]
        yt = y[..., targets]
        if loss_fn is not None:
            loss_sum += loss_fn(p, yt).item()
            batches += 1
        d = (p - yt).float()
        se += (d ** 2).sum().item()
        ae += d.abs().sum().item()
        n += d.numel()
        if keep:
            keep_p.append(p.cpu().numpy()); keep_y.append(yt.cpu().numpy())
            keep_meta.append(np.stack([sid.numpy(), s.numpy()], 1))
    mse, mae = se / max(n, 1), ae / max(n, 1)
    out = {"mse": mse, "mae": mae, "rmse": mse ** 0.5, "loss": loss_sum / max(batches, 1)}
    if keep:
        out["arrays"] = (np.concatenate(keep_p), np.concatenate(keep_y), np.concatenate(keep_meta))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/huawei_private/huawei_private.npz")
    p.add_argument("--model", default="catscaler")
    p.add_argument("--seq-len", type=int, default=144)
    p.add_argument("--pred-len", type=int, default=144)
    p.add_argument("--n-functions", type=int, default=20)
    p.add_argument("--functions", type=int, nargs="*", default=None)
    p.add_argument("--min-instances", type=float, default=0,
                   help="only functions whose median instance count is >= this")
    p.add_argument("--targets", type=int, nargs="+", default=[0],
                   help="channel indices to forecast/score; 0=cpu_usage, 1=memory_usage")
    p.add_argument("--train-stride", type=int, default=30)
    p.add_argument("--eval-stride", type=int, default=30)
    p.add_argument("--resample", type=int, default=1, help="average k-minute bins (1 = raw per-minute)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", choices=["mse", "smoothl1"], default="mse")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--e-layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-batches", type=int, default=0, help="debug: cap batches per epoch")
    p.add_argument("--out", default="outputs")
    p.add_argument("--run-name", default=None)
    a = p.parse_args(argv)

    set_seed(a.seed)
    device = pick_device(a.device)
    trace = HuaweiTrace(a.data)
    fids = select_functions(trace, a.n_functions, explicit=a.functions,
                            min_instances=a.min_instances)
    strides = (a.train_stride, a.eval_stride, a.eval_stride)
    series = [prepare_function(trace, f, a.seq_len, a.pred_len, stride=strides, resample=a.resample) for f in fids]
    ds = {s: WindowDataset(series, s, a.seq_len, a.pred_len) for s in ("train", "val", "test")}
    print(f"device={device} functions={fids}")
    print({k: len(v) for k, v in ds.items()}, "windows")

    dl_train = DataLoader(ds["train"], batch_size=a.batch_size, shuffle=True, drop_last=True)
    dl_val = DataLoader(ds["val"], batch_size=a.batch_size)
    dl_test = DataLoader(ds["test"], batch_size=a.batch_size)

    kw = {}
    if a.model in ("catscaler", "trans_mlp", "trans_mlp_cam"):
        kw = {"d_model": a.d_model, "e_layers": a.e_layers}
    model = build_model(a.model, len(FEATURES), a.seq_len, a.pred_len, **kw).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    loss_fn = nn.MSELoss() if a.loss == "mse" else nn.SmoothL1Loss()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    run = a.run_name or f"{a.model}_T{a.seq_len}_P{a.pred_len}_s{a.seed}"
    out_dir = Path(a.out) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    best, bad, history = float("inf"), 0, []
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        tl, nb = 0.0, 0
        for i, (x, y, _, _) in enumerate(dl_train):
            if a.max_batches and i >= a.max_batches:
                break
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x)[..., a.targets], y[..., a.targets])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item(); nb += 1
        val = evaluate(model, dl_val, a.targets, device, loss_fn)
        history.append({"epoch": epoch, "train_loss": tl / max(nb, 1), "val_loss": val["loss"]})
        print(f"epoch {epoch:3d}  train {tl / max(nb, 1):.4f}  val {val['loss']:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val["loss"] < best - 1e-6:
            best, bad = val["loss"], 0
            torch.save({"model": model.state_dict(), "args": vars(a), "functions": fids}, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val improvement for {a.patience} epochs")
                break

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, dl_test, a.targets, device, keep=True)
    preds, ys, meta = test.pop("arrays")
    test.pop("loss")
    # Naive references on the same test windows / channels.
    xs = np.stack([ds["test"][i][0].numpy() for i in range(len(ds["test"]))])[..., a.targets]
    naive = {"last_value": float(((ys - xs[:, -1:, :]) ** 2).mean()),
             "window_mean": float(((ys - xs.mean(1, keepdims=True)) ** 2).mean())}
    np.savez_compressed(out_dir / "test_preds.npz", pred=preds, true=ys, meta=meta,
                        functions=np.array(fids))
    result = {"run": run, "model": a.model, "seq_len": a.seq_len, "pred_len": a.pred_len,
              "targets": a.targets, "functions": fids, "n_params": n_params,
              "epochs_run": len(history), "train_seconds": round(time.time() - t0, 1),
              "resample": a.resample, "test": test, "naive_mse": naive, "history": history}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"TEST  mse={test['mse']:.4f}  mae={test['mae']:.4f}  rmse={test['rmse']:.4f}  "
          f"naive_last={naive['last_value']:.4f}  naive_mean={naive['window_mean']:.4f}")
    return result


if __name__ == "__main__":
    main()
