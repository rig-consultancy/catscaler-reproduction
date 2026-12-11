"""Proactive scaler.

PyTorch and LightGBM/XGBoost ship different OpenMP runtimes on macOS; with both
in one process they segfault unless (a) OpenMP runs single-threaded and (b) the
tree libraries are loaded before torch. Importing this package does both, so
any entry point that uses the scaler must import `catscaler.scaling` before
anything that imports torch.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import lightgbm  # noqa: F401,E402
    import xgboost  # noqa: F401,E402
except ImportError:
    pass
