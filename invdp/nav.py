"""Synthetic multi-goal 2-D reaching task with a known demonstration generator.

Two dynamics share the same goals and the same flattened (H, 2) action chunk:
- linear:   s_{h+1} = s_h + dt * v_h with a 2-D velocity v_h. Velocities follow a min-jerk bell profile toward a
            noisy version of the goal (radial and angular noise, so far goals end up more spread out), plus a
            lateral bend that changes the path but not the endpoint, plus small per-step noise.
- unicycle: state (x, y, heading), action (speed v, turn rate w). A demonstration follows the constant-curvature
            arc from the start (heading heading0) to a goal, with the same bell speed profile; arc-length and
            curvature noise again spread far goals more, a zero-sum turn-rate bend changes the path.
The policy works on normalized actions (divided by action_scale). Because the generator can be sampled at any
start, reference posteriors come from importance sampling.
"""
from __future__ import annotations

import math

import torch

from .operators import LinearIntegrator, Mask, Unicycle, compose
from .operators.dynamics import unicycle_positions
from .priors import GMMPrior


class ReachTask:
    def __init__(self, cfg: dict):
        self.kind = cfg.get("dynamics", "linear")
        if self.kind not in ("linear", "unicycle"):
            raise ValueError(f"unknown dynamics {self.kind!r}")
        self.H, self.dt = cfg["horizon"], cfg["dt"]
        s = cfg["action_scale"]
        self.scale = (float(s), float(s)) if isinstance(s, (int, float)) else tuple(float(v) for v in s)
        if self.kind == "linear" and self.scale[0] != self.scale[1]:
            raise ValueError("the linear task uses one velocity scale for both axes")
        self.heading0 = cfg.get("heading0", math.pi / 2)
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
        # zero-sum bend: lateral displacement (linear) or heading change (unicycle) b * sin^2(pi tau)
        self.bend = math.pi / T * torch.sin(2 * math.pi * tau)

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
        z = lambda *shape: torch.randn(*shape, generator=generator, dtype=torch.float64)  # noqa: E731
        d = self.goals[k] - o
        if self.kind == "linear":
            ang, rad = self.angle_std * z(n), 1 + self.radial_std * z(n)
            c, s = torch.cos(ang), torch.sin(ang)
            d = rad[:, None] * torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], dim=-1)
            dist = d.norm(dim=-1, keepdim=True)
            perp = torch.stack([-d[:, 1], d[:, 0]], dim=-1) / dist.clamp_min(1e-12)  # zero-length reach: no bend
            b = self.bend_std * dist * z(n, 1)
            v = d[:, None, :] * self.profile[None, :, None] + (b * perp)[:, None, :] * self.bend[None, :, None]
            v = v + self.step_std * z(n, self.H, 2)
            actions = (v / torch.tensor(self.scale, dtype=torch.float64)).reshape(n, -1)
        else:
            f = torch.tensor([math.cos(self.heading0), math.sin(self.heading0)], dtype=torch.float64)
            left = torch.tensor([-f[1], f[0]], dtype=torch.float64)
            fwd, lat = d @ f, d @ left
            dist2 = (fwd ** 2 + lat ** 2).clamp_min(1e-12)
            if ((lat.abs() < 1e-9) & (fwd < 0)).any():
                raise ValueError("a goal directly behind the start heading has no forward arc")
            kappa = 2 * lat / dist2                                        # arc tangent to the start heading
            sweep = 2 * torch.atan2(lat.abs(), fwd)
            L = torch.where(kappa.abs() > 1e-9, sweep / kappa.abs().clamp_min(1e-9), dist2.sqrt())
            L = L * (1 + self.radial_std * z(n))
            kappa = kappa + 2 * self.angle_std / L * z(n)                 # endpoint lateral error ~ angle_std * L
            speed = L[:, None] * self.profile[None, :]
            turn = kappa[:, None] * speed + self.bend_std * z(n, 1) * self.bend[None, :]
            act = torch.stack([speed, turn], dim=-1) + self.step_std * z(n, self.H, 2)
            actions = (act / torch.tensor(self.scale, dtype=torch.float64)).reshape(n, -1)
        return {"actions": actions, "goal": k, "start": o, "endpoint": self.positions(o, actions)[:, -1]}

    # ---- forward operators (dynamics + measurement selection) ----
    def dynamics(self, o, times=None):
        """Positions after the given steps (default: endpoint) as a function of the normalized chunk."""
        if self.kind == "linear":  # affine: velocity = scale * action
            return LinearIntegrator(self.H, self.dt * self.scale[0], s0=tuple(float(v) for v in o), times=times)
        return Unicycle(self.H, self.dt, s0=(float(o[0]), float(o[1]), self.heading0), times=times, action_scale=self.scale)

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
        """(n, H, 2) positions after each step; o is one shared start (2,) or one per sample (n, 2)."""
        o = torch.as_tensor(o, dtype=actions.dtype, device=actions.device)
        if self.kind == "linear":
            v = actions.reshape(len(actions), self.H, 2) * self.scale[0]
            o = o[:, None, :] if o.dim() == 2 else o
            return o + self.dt * torch.cumsum(v, dim=1)
        h0 = torch.full((*o.shape[:-1], 1), self.heading0, dtype=actions.dtype, device=actions.device)
        return unicycle_positions(actions, torch.cat([o, h0], dim=-1), self.dt, self.scale)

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
