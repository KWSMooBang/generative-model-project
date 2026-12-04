"""Small UNet for MNIST (28x28) on the L15 flow path, plus a wrapper for flattened inputs.

The network predicts the velocity v = x - eps of x_t = t x + (1 - t) eps (Lecture 06);
LearnedPrior(prediction="velocity") turns it into x_hat = x_t + (1 - t) v.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = 1000.0 * t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, temb: int, dropout: float):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.temb = nn.Linear(temb, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(32, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm, self.qkv, self.proj = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, c, h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.proj(out.transpose(1, 2).reshape(n, c, h, w))


class SmallUNet(nn.Module):
    """28 -> 14 -> 7 with channels (ch, 2ch, 2ch), two residual blocks per level, attention at 7x7."""

    def __init__(self, channels: int = 64, mult=(1, 2, 2), dropout: float = 0.1):
        super().__init__()
        temb = 4 * channels
        self.temb = nn.Sequential(SinusoidalEmbedding(channels), nn.Linear(channels, temb), nn.SiLU(),
                                  nn.Linear(temb, temb))
        self.inp = nn.Conv2d(1, channels, 3, padding=1)
        chs = [channels * m for m in mult]
        self.down, c = nn.ModuleList(), channels
        for i, co in enumerate(chs):
            last = i == len(chs) - 1
            self.down.append(nn.ModuleList([ResBlock(c, co, temb, dropout), ResBlock(co, co, temb, dropout),
                                            nn.Identity() if last else nn.Conv2d(co, co, 3, stride=2, padding=1)]))
            c = co
        self.mid1, self.attn, self.mid2 = ResBlock(c, c, temb, dropout), SelfAttention(c), ResBlock(c, c, temb, dropout)
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(chs))):
            up = (nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(co, co, 3, padding=1))
                  if i > 0 else nn.Identity())
            self.up.append(nn.ModuleList([ResBlock(c + co, co, temb, dropout), ResBlock(co, co, temb, dropout), up]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t):
        emb = self.temb(t)
        h, skips = self.inp(x), []
        for r1, r2, down in self.down:
            h = r2(r1(h, emb), emb)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.attn(self.mid1(h, emb)), emb)
        for (r1, r2, up), skip in zip(self.up, reversed(skips)):
            h = up(r2(r1(torch.cat([h, skip], dim=1), emb), emb))
        return self.out(h)


class FlatImageModel(nn.Module):
    """Expose an image network on flattened vectors (n, 784), which is what the samplers use."""

    def __init__(self, net: nn.Module, shape=(1, 28, 28)):
        super().__init__()
        self.net, self.shape = net, tuple(shape)

    def forward(self, x, t):
        return self.net(x.reshape(-1, *self.shape), t).reshape(x.shape[0], -1)
