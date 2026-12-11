"""Baseline forecasters from the paper's Table IV, re-implemented compactly.

These are faithful-in-spirit re-implementations (same model families and
input/output contract) rather than copies of the original repositories the
paper cites; report them as such.

  Transformer : vanilla encoder-decoder Transformer (Vaswani et al.)
  PCNNLSTM    : parallel multi-scale causal 1-D convs + LSTM (Patel & Kushwaha)
  CNNGRU      : CNN feature extractor + GRU + additive attention (Dogani et al.)
  DLinear     : moving-average decomposition + two linear layers (Zeng et al.)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .catscaler import MovingAvgDecomp, PositionalEncoding


class Transformer(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, d_model=64, n_heads=4, e_layers=2,
                 d_layers=1, d_ff=128, dropout=0.1, label_len=None):
        super().__init__()
        self.P, self.N = pred_len, n_features
        self.label_len = label_len or seq_len // 2
        self.enc_embed = nn.Linear(n_features, d_model)
        self.dec_embed = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=seq_len + pred_len + 16)
        self.tf = nn.Transformer(d_model, n_heads, e_layers, d_layers, d_ff, dropout, batch_first=True)
        self.proj = nn.Linear(d_model, n_features)

    def forward(self, x):
        B = x.size(0)
        # Decoder input: last label_len known steps followed by zero placeholders.
        dec_in = torch.cat([x[:, -self.label_len:], x.new_zeros(B, self.P, self.N)], dim=1)
        L = dec_in.size(1)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
        out = self.tf(self.pos(self.enc_embed(x)), self.pos(self.dec_embed(dec_in)), tgt_mask=mask)
        return self.proj(out[:, -self.P:])


class PCNNLSTM(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, hidden=64, kernels=(2, 4, 8), dropout=0.1):
        super().__init__()
        self.P, self.N = pred_len, n_features
        self.convs = nn.ModuleList([nn.Conv1d(n_features, hidden, k) for k in kernels])
        self.kernels = kernels
        self.lstm = nn.LSTM(hidden * len(kernels), hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, pred_len * n_features)

    def forward(self, x):
        h = x.transpose(1, 2)
        feats = [torch.relu(c(nn.functional.pad(h, (k - 1, 0)))) for c, k in zip(self.convs, self.kernels)]
        out, _ = self.lstm(torch.cat(feats, dim=1).transpose(1, 2))
        return self.head(out[:, -1]).view(-1, self.P, self.N)


class CNNGRU(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, hidden=64, dropout=0.1):
        super().__init__()
        self.P, self.N = pred_len, n_features
        self.cnn = nn.Sequential(nn.Conv1d(n_features, hidden, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout,
                          bidirectional=True)
        self.att = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Linear(2 * hidden, pred_len * n_features)

    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h)
        w = torch.softmax(self.att(out), dim=1)
        ctx = (w * out).sum(dim=1)
        return self.head(ctx).view(-1, self.P, self.N)


class DLinear(nn.Module):
    def __init__(self, n_features, seq_len, pred_len, ma_kernel=25):
        super().__init__()
        self.decomp = MovingAvgDecomp(ma_kernel)
        self.lin_t = nn.Linear(seq_len, pred_len)
        self.lin_s = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        t, s = self.decomp(x)
        return (self.lin_t(t.transpose(1, 2)) + self.lin_s(s.transpose(1, 2))).transpose(1, 2)
