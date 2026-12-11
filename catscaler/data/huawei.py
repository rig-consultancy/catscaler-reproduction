"""Huawei Private Cloud 2023 dataset loader (sir-lab/data-release).

Raw layout (one folder per metric, one CSV per day, wide format):
    raw/<metric>_minute/day_XXX.csv   columns: day, time, 0, 1, ..., 199

The 141 available days are spread over 235 calendar days, so consecutive rows
are not always 60 s apart. We keep the real timestamps and later refuse to
build windows that cross a gap.

`build_cache` reads every CSV once and stores a single float32 array of shape
(n_metrics, n_timesteps, n_functions) in an .npz file; everything else loads
that cache.
"""
from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [
    "cpu_usage",      # fraction of the per-pod CPU limit used, averaged over pods
    "memory_usage",   # fraction of the per-pod memory limit used, averaged over pods
    "requests",       # invocations per minute
    "instances",      # number of pods
    "cpu_limit",      # CPU limit per pod (normalised cores)
    "memory_limit",   # memory limit per pod (MB)
]
N_FUNCTIONS = 200
STEP_SECONDS = 60


def build_cache(raw_dir: str | Path, out_path: str | Path) -> Path:
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    arrays, time_ref, day_ref = [], None, None
    for metric in METRICS:
        files = sorted(glob(str(raw_dir / f"{metric}_minute" / "day_*.csv")))
        if not files:
            raise FileNotFoundError(f"no CSVs for {metric} under {raw_dir}")
        frames = [pd.read_csv(f, index_col=None) for f in files]
        df = pd.concat(frames, ignore_index=True).sort_values("time")
        cols = [str(i) for i in range(N_FUNCTIONS)]
        df = df.reindex(columns=["day", "time"] + cols)
        if time_ref is None:
            time_ref, day_ref = df["time"].to_numpy(np.int64), df["day"].to_numpy(np.int32)
        elif not np.array_equal(time_ref, df["time"].to_numpy(np.int64)):
            # Align on timestamp if a metric has a different row set.
            df = df.set_index("time").reindex(time_ref).reset_index()
        arrays.append(df[cols].to_numpy(np.float32))
        print(f"  {metric:13s} rows={len(df):7d}")
    data = np.stack(arrays)  # (M, T, F)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, data=data, time=time_ref, day=day_ref,
                        metrics=np.array(METRICS))
    return out_path


class HuaweiTrace:
    """In-memory view of the cached trace."""

    def __init__(self, cache_path: str | Path):
        z = np.load(cache_path, allow_pickle=False)
        self.data = z["data"]          # (M, T, F)
        self.time = z["time"]          # (T,) seconds
        self.day = z["day"]            # (T,)
        self.metrics = [str(m) for m in z["metrics"]]

    def metric(self, name: str) -> np.ndarray:
        return self.data[self.metrics.index(name)]  # (T, F)

    def coverage(self) -> np.ndarray:
        """Fraction of timesteps where every metric is present, per function."""
        ok = ~np.isnan(self.data).any(axis=0)  # (T, F)
        return ok.mean(axis=0)

    def function_frame(self, fid: int) -> pd.DataFrame:
        df = pd.DataFrame({m: self.metric(m)[:, fid] for m in self.metrics})
        df.insert(0, "time", self.time)
        df.insert(1, "day", self.day)
        # Derived absolute quantities used by the scaler (paper Table II).
        df["cpu_total"] = df["cpu_usage"] * df["cpu_limit"] * df["instances"]       # cores used
        df["mem_total"] = df["memory_usage"] * df["memory_limit"] * df["instances"]  # MB used
        return df

    def segments(self, fid: int, min_len: int) -> list[tuple[int, int]]:
        """Contiguous [start, end) index ranges with no gap and no NaN."""
        ok = ~np.isnan(self.data[:, :, fid]).any(axis=0)
        gap = np.diff(self.time, prepend=self.time[0] - STEP_SECONDS) != STEP_SECONDS
        segs, start = [], None
        for i in range(len(ok)):
            if start is not None and (not ok[i] or gap[i]):
                if i - start >= min_len:
                    segs.append((start, i))
                start = None
            if ok[i] and start is None:
                start = i
        if start is not None and len(ok) - start >= min_len:
            segs.append((start, len(ok)))
        return segs


def main() -> None:
    p = argparse.ArgumentParser(description="Build the Huawei Private .npz cache")
    p.add_argument("--raw", default="data/huawei_private/raw")
    p.add_argument("--out", default="data/huawei_private/huawei_private.npz")
    a = p.parse_args()
    path = build_cache(a.raw, a.out)
    tr = HuaweiTrace(path)
    cov = tr.coverage()
    order = np.argsort(-cov)
    print(f"cache: {path}  shape={tr.data.shape}")
    print("best-covered functions:", [(int(f), round(float(cov[f]), 3)) for f in order[:25]])


if __name__ == "__main__":
    main()
