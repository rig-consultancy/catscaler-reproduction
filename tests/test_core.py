import numpy as np
import pandas as pd
import torch

from catscaler.models.catscaler import CATScaler, MovingAvgDecomp, RevIN
from catscaler.models.registry import MODELS, build_model
from catscaler.scaling.features import required_pods
from catscaler.scaling.manager import DryRunBackend, ResourceManager
from catscaler.scaling.simulate import capacity_series, hpa_policy


def test_revin_roundtrip():
    x = torch.randn(4, 50, 3) * 5 + 2
    r = RevIN(3)
    assert torch.allclose(r.denormalize(r.normalize(x)), x, atol=1e-4)


def test_decomposition_sums_back():
    x = torch.randn(2, 40, 3)
    t, s = MovingAvgDecomp(7)(x)
    assert t.shape == x.shape and torch.allclose(t + s, x, atol=1e-6)


def test_all_models_shapes():
    x = torch.randn(3, 32, 4)
    for name in MODELS:
        assert build_model(name, 4, 32, 8)(x).shape == (3, 8, 4), name


def test_catscaler_learns_sine():
    torch.manual_seed(0)
    t = torch.arange(0, 400, dtype=torch.float32)
    series = torch.stack([torch.sin(t / 10), torch.cos(t / 10)], 1)
    X = torch.stack([series[i:i + 32] for i in range(300)])
    Y = torch.stack([series[i + 32:i + 40] for i in range(300)])
    m = CATScaler(2, 32, 8, d_model=16, e_layers=1, d_ff=32, dropout=0.0, ma_kernel=5)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(150):
        loss = torch.nn.functional.mse_loss(m(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.02


def test_required_pods():
    assert required_pods(np.array([1.2]), np.array([100.]), 0.6, 0.6, 1.0, 1000.)[0] == 2
    assert required_pods(np.array([0.0]), np.array([0.]), 0.6, 0.6, 1.0, 1000.)[0] == 1
    assert required_pods(np.array([0.1]), np.array([1300.]), 0.6, 0.6, 1.0, 1000.)[0] == 3


def test_manager_cooldown_and_timing():
    b = DryRunBackend()
    m = ResourceManager(b, cooldown_s=180, interval_s=60)
    m.register("a", 2)
    m.submit_plan("a", [(120, 5), (180, 6), (240, 3)])
    m.step(0);   assert m.apis["a"].replicas == 2          # nothing due yet
    m.step(70);  assert m.apis["a"].replicas == 5          # due within 1 min
    m.step(130); assert m.apis["a"].replicas == 5          # cooling down
    m.step(250); assert m.apis["a"].replicas == 3          # latest due task wins
    m.step(1000); assert len(m.queue) == 0
    m.submit_plan("missing", [(0, 9)]); m.step(1000)       # unknown API dropped
    assert all(c[1] == "a" for c in b.calls)


def test_capacity_delay():
    eff = capacity_series(np.array([1, 1, 3, 3, 3, 3, 1]), startup=2)
    assert list(eff) == [1, 1, 1, 1, 3, 3, 1]


def test_hpa_scales_up_after_load():
    cpu = np.r_[np.full(5, 0.5), np.full(10, 3.0)]
    mem = np.zeros(15)
    req = hpa_policy(cpu, mem, np.ones(15), np.full(15, 1000.), 1, 0.6, 1, 50)
    assert req[5] == 1 and req[-1] >= 5
