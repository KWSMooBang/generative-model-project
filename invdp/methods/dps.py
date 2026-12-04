from __future__ import annotations

import torch

from ..path import euler_step
from .base import Method


class DPS(Method):
    """L15 Def. 2.1 / Alg. 2.2: treat x_hat as the image.

    prior step, then  x <- x - zeta * grad_x ||y - A(x_hat(x))||^2.
    zeta is tuned instead of 1 / sigma_y^2 (no 1/||r|| normalization, unlike the DPS paper).
    """

    name = "dps"

    def __init__(self, zeta: float):
        self.zeta = zeta

    @property
    def tag(self):
        return f"dps_zeta{self.zeta:g}"

    def step(self, x, t, t_next, prior, op, y):
        x = x.detach().requires_grad_(True)
        xh = prior.x_hat(x, t)
        loss = ((y - op(xh)) ** 2).sum()
        (g,) = torch.autograd.grad(loss, x)
        return (euler_step(x.detach(), xh.detach(), t, t_next) - self.zeta * g).detach()

    @torch.no_grad()
    def estimate(self, x, t, prior, op, y):
        return prior.x_hat(x, t)
