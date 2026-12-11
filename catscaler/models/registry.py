"""Name -> model factory, covering Table IV baselines and Table V ablations."""
from __future__ import annotations

from .baselines import CNNGRU, DLinear, PCNNLSTM, Transformer
from .catscaler import CATScaler

MODELS = {
    # Table IV
    "transformer": lambda N, T, P, **kw: Transformer(N, T, P, **kw),
    "pcnn_lstm": lambda N, T, P, **kw: PCNNLSTM(N, T, P),
    "cnn_gru": lambda N, T, P, **kw: CNNGRU(N, T, P),
    "dlinear": lambda N, T, P, **kw: DLinear(N, T, P),
    "catscaler": lambda N, T, P, **kw: CATScaler(N, T, P, **kw),
    # Table V ablations ("transformer" above is the first row)
    "trans_mlp": lambda N, T, P, **kw: CATScaler(N, T, P, use_conv=False, use_revin=False, **kw),
    "trans_mlp_cam": lambda N, T, P, **kw: CATScaler(N, T, P, use_conv=True, use_revin=False, **kw),
}


def build_model(name: str, n_features: int, seq_len: int, pred_len: int, **kw):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](n_features, seq_len, pred_len, **kw)
