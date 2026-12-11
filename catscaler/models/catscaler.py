"""Convolution-Augmented Transformer predictor (paper Sec. III-C, Fig. 3, Alg. 1).

Pipeline for an input X in R^{B x T x N}:
  1. X_norm = RevIN.normalize(X)
  2. X_tre = moving_average(X_norm, k);  X_res = X_norm - X_tre          (Eq. 4)
  3. X_tre_out = Linear_T->P(X_tre)            (per channel, over time)
  4. X_res -> embedding -> L x CAT encoder block -> MLP decoder -> X_res_out
        X_conv = X_res + Conv(X_res)            (point-wise + depth-wise conv)
        X_att  = X_res + SelfAttention(X_res)
        X_hid  = X_conv + X_att                 (Eq. 5), then FFN + Add&Norm
  5. Y_hat = X_res_out + W * X_tre_out          (learnable per-channel W)
  6. Y = RevIN.denormalize(Y_hat)

Flags let the same class produce the ablation variants of Table V:
  use_conv=False  -> no convolution branch (plain Transformer encoder + MLP)
  use_revin=False -> no RevIN and no trend/residual decomposition
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Reversible instance normalisation (Kim et al., ICLR 2022)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps, self.affine = eps, affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def normalize(self, x):  # x: (B, T, N)
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self.mean) / self.std
        return x * self.weight + self.bias if self.affine else x

    def denormalize(self, y):  # y: (B, P, N)
        if self.affine:
            y = (y - self.bias) / (self.weight + self.eps * self.eps)
        return y * self.std + self.mean


class MovingAvgDecomp(nn.Module):
    """Trend = moving average with edge replication; residual = x - trend."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.k = kernel_size
        self.pool = nn.AvgPool1d(kernel_size, stride=1, padding=0)

    def forward(self, x):  # (B, T, N)
        front = x[:, :1].repeat(1, (self.k - 1) // 2, 1)
        back = x[:, -1:].repeat(1, self.k - 1 - (self.k - 1) // 2, 1)
        xp = torch.cat([front, x, back], dim=1)
        trend = self.pool(xp.transpose(1, 2)).transpose(1, 2)
        return trend, x - trend


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class ConvModule(nn.Module):
    """Point-wise conv -> GLU -> depth-wise conv -> BN -> act -> point-wise conv."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, T, D)
        h = x.transpose(1, 2)
        h = self.pw2(self.act(self.bn(self.dw(self.glu(self.pw1(h))))))
        return self.drop(h.transpose(1, 2))


class CATBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float,
                 conv_kernel: int, use_conv: bool):
        super().__init__()
        self.use_conv = use_conv
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_att = nn.LayerNorm(d_model)
        if use_conv:
            self.conv = ConvModule(d_model, conv_kernel, dropout)
            self.norm_conv = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.norm_ff = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, _ = self.attn(x, x, x, need_weights=False)
        x_att = self.norm_att(x + self.drop(a))
        if self.use_conv:
            x_conv = self.norm_conv(x + self.conv(x))
            h = x_conv + x_att                      # Eq. (5)
        else:
            h = x_att
        return self.norm_ff(h + self.ff(h))


class CATScaler(nn.Module):
    def __init__(self, n_features: int, seq_len: int, pred_len: int, d_model: int = 64,
                 n_heads: int = 4, e_layers: int = 2, d_ff: int = 128, dropout: float = 0.1,
                 conv_kernel: int = 3, ma_kernel: int = 25, use_conv: bool = True,
                 use_revin: bool = True):
        super().__init__()
        self.T, self.P, self.N = seq_len, pred_len, n_features
        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(n_features)
            self.decomp = MovingAvgDecomp(ma_kernel)
            self.trend_linear = nn.Linear(seq_len, pred_len)
            self.trend_weight = nn.Parameter(torch.ones(n_features))  # W in Alg. 1
        self.embed = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max(seq_len, 512))
        self.blocks = nn.ModuleList([
            CATBlock(d_model, n_heads, d_ff, dropout, conv_kernel, use_conv) for _ in range(e_layers)
        ])
        # MLP decoder replacing the Transformer decoder (O(n) instead of O(n^2)).
        self.decoder = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(seq_len * d_model, d_ff * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff * 4, pred_len * n_features),
        )

    def forward(self, x):  # (B, T, N) -> (B, P, N)
        if self.use_revin:
            x = self.revin.normalize(x)
            x_tre, x_res = self.decomp(x)
        else:
            x_res = x
        h = self.pos(self.embed(x_res))
        for blk in self.blocks:
            h = blk(h)
        y = self.decoder(h).view(-1, self.P, self.N)
        if self.use_revin:
            tre_out = self.trend_linear(x_tre.transpose(1, 2)).transpose(1, 2)
            y = y + self.trend_weight * tre_out
            y = self.revin.denormalize(y)
        return y
