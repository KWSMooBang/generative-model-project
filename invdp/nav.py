"""Synthetic multi-goal 2-D reaching task with a known demonstration generator.

A demonstration starts at o (2-D position) and reaches one of K goals in H steps of a linear integrator
s_{h+1} = s_h + dt * v_h. Velocities follow a min-jerk bell profile toward a noisy version of the goal
(radial and angular noise, so far goals end up more spread out), plus a lateral bend that changes the path
but not the endpoint, plus small per-step noise.

The policy works on normalized actions a = v / action_scale, flattened as (H, 2) row-major.
Because the generator can be sampled at any o, reference posteriors come from importance sampling.
"""
from __future__ import annotations

import math

import torch

from .operators import LinearIntegrator, Mask, compose
from .priors import GMMPrior


class ReachTask:
    def __init__(self, cfg: dict):
        self.H, self.dt, self.scale = cfg["horizon"], cfg["dt"], cfg["action_scale"]
        self.goals = torch.tensor(cfg["goals"], dtype=torch.float64)
        w = torch.tensor(cfg["goal_weights"], dtype=torch.float64)
        self.goal_weights = w / w.sum()
        self.start_box = torch.tensor(cfg["start_box"], dtype=torch.float64)  # [[xmin, xmax], [ymin, ymax]]
        self.radial_std, self.angle_std = cfg["radial_std"], cfg["angle_std"]
        self.bend_std, self.step_std = cfg["bend_std"], cfg["step_std"]
        tau = (torch.arange(self.H, dtype=torch.float64) + 0.5) / self.H
        prof = 30 * tau ** 2 * (1 - tau) ** 2
        self.profile = prof / (prof.sum() * self.dt)                       # sum_h profile_h * dt = 1
        T = self.H * self.dt
        # lateral displacement b * sin^2(pi tau): zero at both ends, with zero velocity there too
        self.bend = math.pi / T * torch.sin(2 * math.pi * tau)              # sums to 0 over the midpoints

    @property
    def dim(self) -> int:
        return 2 * self.H

    def sample_starts(self, n, generator=None):
        u = torch.rand(n, 2, generator=generator, dtype=torch.float64)
        return self.start_box[:, 0] + u * (self.start_box[:, 1] - self.start_box[:, 0])

    def sample(self, o, n: int, generator=None) -> dict:
        """n demonstrations from start(s) o: (2,) or (n, 2). Returns normalized actions (n, 2H)."""
        o = torch.as_tensor(o, dtype=torch.float64).expand(n, 2)
        k = torch.multinomial(self.goal_weights, n, replacement=True, generator=generator)
        d = self.goals[k] - o
        ang = self.angle_std * torch.randn(n, generator=generator, dtype=torch.float64)
        rad = 1 + self.radial_std * torch.randn(n, generator=generator, dtype=torch.float64)
        c, s = torch.cos(ang), torch.sin(ang)
        d = rad[:, None] * torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], dim=-1)
        dist = d.norm(dim=-1, keepdim=True)
        perp = torch.stack([-d[:, 1], d[:, 0]], dim=-1) / dist.clamp_min(1e-12)  # zero-length reach: no bend
        b = self.bend_std * dist * torch.randn(n, 1, generator=generator, dtype=torch.float64)
        v = d[:, None, :] * self.profile[None, :, None] + (b * perp)[:, None, :] * self.bend[None, :, None]
        v = v + self.step_std * torch.randn(n, self.H, 2, generator=generator, dtype=torch.float64)
        return {"actions": (v / self.scale).reshape(n, -1), "goal": k, "start": o,
                "endpoint": o + self.dt * v.sum(1)}

    # ---- forward operators (dynamics + measurement selection) ----
    def dynamics(self, o, times=None) -> LinearIntegrator:
        """Positions after the given steps (default: endpoint) as an affine map of the normalized chunk."""
        return LinearIntegrator(self.H, self.dt * self.scale, s0=tuple(float(v) for v in o), times=times)

    def operator(self, o, kind: str, waypoint: int | None = None):
        if kind == "endpoint":
            return self.dynamics(o)
        if kind == "endpoint_x":
            return compose(Mask(2, [0]), self.dynamics(o))
        if kind == "waypoint_endpoint":
            return self.dynamics(o, times=[waypoint, self.H])
        if kind == "waypoint":
            return self.dynamics(o, times=[waypoint])
        raise ValueError(f"unknown constraint kind {kind!r}")

    def positions(self, o, actions) -> torch.Tensor:
        """(n, H, 2) positions after each step."""
        v = actions.reshape(len(actions), self.H, 2) * self.scale
        o = torch.as_tensor(o, dtype=actions.dtype, device=actions.device)
        o = o[:, None, :] if o.dim() == 2 else o  # one start per sample, or one shared start
        return o + self.dt * torch.cumsum(v, dim=1)

    def assign_goal(self, endpoints) -> torch.Tensor:
        """Nearest goal of each endpoint (the same rule is used for samples and references)."""
        return torch.cdist(endpoints.to(torch.float64), self.goals.to(endpoints.device)).argmin(-1)

    def fit_gmm(self, o, n: int = 200_000, generator=None, jitter: float = 1e-6) -> GMMPrior:
        """Per-goal Gaussian fit of p(A | o): an analytic stand-in prior with an exact Tweedie estimate."""
        demo = self.sample(o, n, generator)
        means, covs = [], []
        for j in range(len(self.goals)):
            a = demo["actions"][demo["goal"] == j]
            means.append(a.mean(0))
            covs.append(torch.cov(a.T) + jitter * torch.eye(self.dim, dtype=torch.float64))
        return GMMPrior(self.goal_weights, torch.stack(means), torch.stack(covs))
