"""Load a trained forecaster checkpoint and produce de-normalised forecasts."""
from __future__ import annotations

import numpy as np
import torch

from .data.windows import FEATURES, LOG_FEATURES, SeriesSplit
from .models.registry import build_model
from .train import pick_device


class Forecaster:
    def __init__(self, ckpt_path: str, device: str = "auto"):
        self.device = pick_device(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.args, self.functions = a, ck["functions"]
        self.T, self.P, self.targets = a["seq_len"], a["pred_len"], a["targets"]
        kw = {"d_model": a["d_model"], "e_layers": a["e_layers"]} if a["model"] in (
            "catscaler", "trans_mlp", "trans_mlp_cam") else {}
        self.model = build_model(a["model"], len(FEATURES), self.T, self.P, **kw)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_scaled(self, x: np.ndarray, batch: int = 512) -> np.ndarray:
        """x: (B, T, N) z-scored -> (B, P, N) z-scored."""
        outs = []
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch], dtype=np.float32)).to(self.device)
            outs.append(self.model(xb).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, self.P, len(FEATURES)), np.float32)

    def predict_series(self, s: SeriesSplit, starts: np.ndarray) -> np.ndarray:
        """Forecast windows of a prepared series; returns raw units (B, P, N)."""
        x = np.stack([s.values[t: t + self.T] for t in starts])
        y = self.predict_scaled(x) * s.std + s.mean
        for j, name in enumerate(FEATURES):
            if name in LOG_FEATURES:
                y[..., j] = np.expm1(y[..., j])
        return y

    def predict_raw(self, history: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        """history: (T, N) raw metrics in FEATURES order (service API path)."""
        h = history.astype(np.float64).copy()
        for j, name in enumerate(FEATURES):
            if name in LOG_FEATURES:
                h[:, j] = np.log1p(np.clip(h[:, j], 0, None))
        y = self.predict_scaled(((h - mean) / std)[None])[0] * std + mean
        for j, name in enumerate(FEATURES):
            if name in LOG_FEATURES:
                y[:, j] = np.expm1(y[:, j])
        return y
