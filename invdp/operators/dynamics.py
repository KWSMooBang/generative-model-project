"""Dynamics as forward operators for the Diffusion Policy extension.

An action chunk is flattened as (H, 2) row-major: x[2h + c] is action component c at step h.
Both operators return the positions after the steps listed in `times` (1-based), concatenated.
"""
from __future__ import annotations

import torch

from .base import Operator
from .linear import MatrixOperator


class LinearIntegrator(MatrixOperator):
    """s_{h+1} = s_h + dt * a_h with a_h a 2-D velocity. Affine in the chunk, so projection applies."""

    def __init__(self, horizon: int, dt: float, s0=(0.0, 0.0), times=None):
        self.horizon, self.dt = horizon, dt
        self.times = list(times) if times is not None else [horizon]
        rows = []
        for k in self.times:
            for c in range(2):
                row = torch.zeros(2 * horizon, dtype=torch.float64)
                row[c:2 * k:2] = dt  # sum of a_h[c] for h < k
                rows.append(row)
        offset = torch.as_tensor(s0, dtype=torch.float64).repeat(len(self.times))
        super().__init__(torch.stack(rows), offset)


class Unicycle(Operator):
    """Nonlinear: state (px, py, heading), action (speed v, turn rate w) per step.

    heading_h = heading_0 + dt * sum_{j<h} w_j,   p_{h+1} = p_h + dt * v_h * (cos heading_h, sin heading_h)
    No pseudo-inverse, so projection does not apply.
    """

    def __init__(self, horizon: int, dt: float, s0=(0.0, 0.0, 1.5707963267948966), times=None):
        self.horizon, self.dt = horizon, dt
        self.s0 = torch.as_tensor(s0, dtype=torch.float64)
        self.times = list(times) if times is not None else [horizon]
        self.in_dim, self.out_dim = 2 * horizon, 2 * len(self.times)

    def forward(self, x):
        a = x.reshape(*x.shape[:-1], self.horizon, 2)
        v, w = a[..., 0], a[..., 1]
        s0 = self.s0.to(x)
        heading = s0[2] + self.dt * (torch.cumsum(w, dim=-1) - w)
        px = s0[0] + self.dt * torch.cumsum(v * torch.cos(heading), dim=-1)
        py = s0[1] + self.dt * torch.cumsum(v * torch.sin(heading), dim=-1)
        pos = torch.stack([px, py], dim=-1)  # (..., H, 2), index k-1 = after k steps
        idx = torch.as_tensor([k - 1 for k in self.times], device=x.device)
        return pos.index_select(-2, idx).reshape(*x.shape[:-1], self.out_dim)
