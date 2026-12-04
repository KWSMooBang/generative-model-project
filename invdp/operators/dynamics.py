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


def unicycle_positions(a: torch.Tensor, s0, dt: float, scale=(1.0, 1.0)) -> torch.Tensor:
    """Positions after each step, (..., H, 2), for actions a (..., 2H) = (v, w) / scale per step.

    heading_h = heading_0 + dt * sum_{j<h} w_j; the position step uses the midpoint heading
    heading_h + dt * w_h / 2 (second-order accurate for arcs). s0 = (px, py, heading), shape (3,) or (n, 3).
    """
    H = a.shape[-1] // 2
    a = a.reshape(*a.shape[:-1], H, 2)
    v, w = a[..., 0] * scale[0], a[..., 1] * scale[1]
    s0 = torch.as_tensor(s0, dtype=a.dtype, device=a.device)  # keep float64 starts exact
    if s0.dim() == 2:  # one start per sample
        px0, py0, h0 = s0[:, 0:1], s0[:, 1:2], s0[:, 2:3]
    else:
        px0, py0, h0 = s0[0], s0[1], s0[2]
    heading = h0 + dt * (torch.cumsum(w, dim=-1) - 0.5 * w)
    px = px0 + dt * torch.cumsum(v * torch.cos(heading), dim=-1)
    py = py0 + dt * torch.cumsum(v * torch.sin(heading), dim=-1)
    return torch.stack([px, py], dim=-1)


class Unicycle(Operator):
    """Nonlinear: state (px, py, heading), action (speed v, turn rate w) per step (see unicycle_positions).

    No pseudo-inverse, so projection does not apply.
    """

    def __init__(self, horizon: int, dt: float, s0=(0.0, 0.0, 1.5707963267948966), times=None, action_scale=(1.0, 1.0)):
        self.horizon, self.dt = horizon, dt
        self.s0 = torch.as_tensor(s0, dtype=torch.float64)
        self.scale = tuple(float(s) for s in action_scale)
        self.times = list(times) if times is not None else [horizon]
        self.in_dim, self.out_dim = 2 * horizon, 2 * len(self.times)

    def forward(self, x):
        pos = unicycle_positions(x, self.s0, self.dt, self.scale)  # (..., H, 2), index k-1 = after k steps
        idx = torch.as_tensor([k - 1 for k in self.times], device=x.device)
        return pos.index_select(-2, idx).reshape(*x.shape[:-1], self.out_dim)
