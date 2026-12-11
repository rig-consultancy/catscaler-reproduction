"""Sliding-window datasets for workload forecasting (paper Sec. III-C).

* Each function (service API) series is split chronologically 80/10/10.
* Z-score statistics are fitted on the training part only (paper Eq. 3).
* A window [s, s+T+P) is used only if it lies entirely inside one split and
  one contiguous block of the trace (no multi-day hole, no unfilled NaN).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .huawei import STEP_SECONDS, HuaweiTrace

# Model input channels. cpu_usage is always channel 0 (the forecast target
# reported in the paper's Tables IV/V); memory_usage is channel 1.
FEATURES = ["cpu_usage", "memory_usage", "requests", "instances"]
LOG_FEATURES = {"requests"}


@dataclass
class SeriesSplit:
    fid: int
    values: np.ndarray            # (L, N) z-scored features
    raw: pd.DataFrame             # unscaled per-minute frame (for the scaler)
    mean: np.ndarray              # (N,)
    std: np.ndarray               # (N,)
    starts: dict[str, np.ndarray] = field(default_factory=dict)  # split -> window starts


def _fill_short_gaps(df: pd.DataFrame, block_id: np.ndarray, max_gap: int) -> pd.DataFrame:
    out = df.copy()
    for b in np.unique(block_id):
        idx = np.where(block_id == b)[0]
        out.iloc[idx] = out.iloc[idx].interpolate(limit=max_gap, limit_area="inside")
    return out


def prepare_function(trace: HuaweiTrace, fid: int, seq_len: int, pred_len: int,
                     split=(0.8, 0.1, 0.1), stride=(1, 1, 1), max_gap: int = 5,
                     resample: int = 1) -> SeriesSplit:
    """resample > 1 averages non-overlapping `resample`-minute bins inside each
    contiguous block (bins with any missing minute become NaN)."""
    frame = trace.function_frame(fid)
    block_id = np.cumsum(np.diff(frame["time"].to_numpy(), prepend=frame["time"].iloc[0]) != STEP_SECONDS)
    num_cols = [c for c in frame.columns if c not in ("time", "day")]
    frame[num_cols] = _fill_short_gaps(frame[num_cols], block_id, max_gap)
    if resample > 1:
        pos = frame.groupby(block_id).cumcount().to_numpy() // resample
        g = frame.groupby([block_id, pos], sort=True)
        full = g["time"].transform("size").to_numpy() == resample
        frame = frame[full]
        g = frame.groupby([block_id[full], pos[full]], sort=True)
        agg = g[num_cols].mean()
        has_nan = frame[num_cols].isna().any(axis=1).groupby([block_id[full], pos[full]]).any()
        agg[has_nan.to_numpy()] = np.nan   # a bin with a missing minute is unusable
        frame = pd.concat([g[["time", "day"]].first(), agg], axis=1).reset_index(drop=True)
        block_id = np.cumsum(np.diff(frame["time"].to_numpy(), prepend=frame["time"].iloc[0])
                             != STEP_SECONDS * resample)

    feats = frame[FEATURES].to_numpy(np.float64)
    for j, name in enumerate(FEATURES):
        if name in LOG_FEATURES:
            feats[:, j] = np.log1p(np.clip(feats[:, j], 0, None))

    L = len(feats)
    n_train, n_val = int(L * split[0]), int(L * split[1])
    bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, L)}

    tr = feats[:n_train]
    mean = np.nanmean(tr, axis=0)
    std = np.nanstd(tr, axis=0)
    std[std < 1e-8] = 1.0
    values = ((feats - mean) / std).astype(np.float32)

    ok = ~np.isnan(values).any(axis=1)
    win = seq_len + pred_len
    # valid[s] is True when values[s:s+win] has no NaN and stays in one block.
    bad = (~ok).astype(np.int64)
    bad_cum = np.concatenate([[0], np.cumsum(bad)])
    s_all = np.arange(0, L - win + 1)
    no_nan = (bad_cum[s_all + win] - bad_cum[s_all]) == 0
    same_block = block_id[s_all] == block_id[s_all + win - 1]
    valid = no_nan & same_block

    starts = {}
    for k, (name, (lo, hi)) in enumerate(bounds.items()):
        s = s_all[(s_all >= lo) & (s_all + win <= hi) & valid]
        starts[name] = s[:: max(1, stride[k])]
    return SeriesSplit(fid, values, frame, mean.astype(np.float32), std.astype(np.float32), starts)


class WindowDataset(Dataset):
    """Pools windows from several functions (one global model, as in the paper)."""

    def __init__(self, series: list[SeriesSplit], split: str, seq_len: int, pred_len: int):
        self.series, self.T, self.P = series, seq_len, pred_len
        self.index = np.concatenate([
            np.stack([np.full(len(s.starts[split]), i), s.starts[split]], axis=1)
            for i, s in enumerate(series) if len(s.starts[split])
        ]) if series else np.zeros((0, 2), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        sid, s = self.index[i]
        v = self.series[sid].values
        x = v[s: s + self.T]
        y = v[s + self.T: s + self.T + self.P]
        return torch.from_numpy(x), torch.from_numpy(y), int(sid), int(s)


def select_functions(trace: HuaweiTrace, n: int, min_coverage: float = 0.95,
                     explicit: list[int] | None = None, min_instances: float = 0) -> list[int]:
    """Best-covered functions; optionally only those with median instances >= min_instances
    (small functions sit at 1-2 pods and make the scaling problem trivial)."""
    if explicit:
        return explicit
    cov = trace.coverage()
    with warnings.catch_warnings():  # functions with no data at all -> NaN median
        warnings.simplefilter("ignore", RuntimeWarning)
        inst = np.nan_to_num(np.nanmedian(trace.metric("instances"), axis=0))
    order = [int(f) for f in np.argsort(-cov) if cov[f] >= min_coverage and inst[f] >= min_instances]
    return order[:n]
