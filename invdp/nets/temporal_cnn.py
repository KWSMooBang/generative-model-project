"""Diffusion Policy denoiser: 1D temporal conv UNet over the action chunk (scaled-down Chi et al. 2023).

Conditioning on the diffusion time t and the observation o enters every residual block through FiLM.
Predicts the flow velocity v = a - eps of a_t = t a + (1 - t) eps (L15 path).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet_mnist import SinusoidalEmbedding


class Conv1dBlock(nn.Module):
    def __init__(self, c_in, c_out, k=5, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.GroupNorm(groups, c_out), nn.Mish())

    def forward(self, x):
        return self.block(x)


class CondResBlock1D(nn.Module):
    def __init__(self, c_in, c_out, cond_dim):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(c_in, c_out), Conv1dBlock(c_out, c_out)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        return self.b2(scale * self.b1(x) + bias) + self.skip(x)


class TemporalCNN(nn.Module):
    def __init__(self, horizon: int = 16, action_dim: int = 2, obs_dim: int = 2, dims=(64, 128, 256), emb: int = 128):
        super().__init__()
        if horizon % 2 ** (len(dims) - 1):
            raise ValueError(f"horizon {horizon} must be divisible by {2 ** (len(dims) - 1)} for {len(dims)} levels")
        self.horizon, self.action_dim = horizon, action_dim
        self.t_emb = nn.Sequential(SinusoidalEmbedding(emb), nn.Linear(emb, 4 * emb), nn.Mish(), nn.Linear(4 * emb, emb))
        self.o_emb = nn.Sequential(nn.Linear(obs_dim, emb), nn.Mish(), nn.Linear(emb, emb))
        cond = 2 * emb
        in_out = list(zip([action_dim, *dims[:-1]], dims))
        self.down = nn.ModuleList()
        for i, (ci, co) in enumerate(in_out):
            last = i == len(in_out) - 1
            self.down.append(nn.ModuleList([CondResBlock1D(ci, co, cond), CondResBlock1D(co, co, cond),
                                            nn.Identity() if last else nn.Conv1d(co, co, 3, 2, 1)]))
        self.mid = nn.ModuleList([CondResBlock1D(dims[-1], dims[-1], cond), CondResBlock1D(dims[-1], dims[-1], cond)])
        self.up = nn.ModuleList()
        for ci, co in reversed(in_out[1:]):
            self.up.append(nn.ModuleList([CondResBlock1D(2 * co, ci, cond), CondResBlock1D(ci, ci, cond),
                                          nn.ConvTranspose1d(ci, ci, 4, 2, 1)]))
        self.out = nn.Sequential(Conv1dBlock(dims[0], dims[0]), nn.Conv1d(dims[0], action_dim, 1))

    def forward(self, x, t, obs):
        n = x.shape[0]
        obs = obs.to(x.dtype)
        if obs.dim() == 1:          # one observation shared by the whole batch
            obs = obs.unsqueeze(0)
        if obs.shape[0] == 1:
            obs = obs.expand(n, -1)
        cond = torch.cat([self.t_emb(t), self.o_emb(obs)], dim=-1)
        h = x.reshape(n, self.horizon, self.action_dim).transpose(1, 2)  # (n, A, H)
        skips = []
        for r1, r2, down in self.down:
            h = r2(r1(h, cond), cond)
            skips.append(h)
            h = down(h)
        for blk in self.mid:
            h = blk(h, cond)
        for r1, r2, up in self.up:
            h = up(r2(r1(torch.cat([h, skips.pop()], dim=1), cond), cond))
        return self.out(h).transpose(1, 2).reshape(n, -1)
