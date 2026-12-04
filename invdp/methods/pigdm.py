from __future__ import annotations

import torch

from ..path import error_bar, euler_step, score_to_estimate
from .base import Method


class PiGDM(Method):
    """L15 Def. 2.3: give the estimate an error bar.

    p_t(y | x_t) ~= N(y; A x_hat, r_t^2 A A^T + sigma_y^2 I)
    grad log p_t(y | x_t) = (d x_hat / d x_t)^T A^T (r_t^2 A A^T + sigma_y^2 I)^{-1} (y - A x_hat)
    x_hat_y = x_hat + ((1-t)^2 / t) * grad log p_t(y | x_t)        (L15 slide 10)

    A nonlinear operator is linearized at x_hat (G = dA/dx), which is not in the lecture.
    """

    name = "pigdm"

    def __init__(self, sigma_y: float):
        self.sigma2 = sigma_y ** 2

    def guided_estimate(self, x, t, prior, op, y):
        x = x.detach().requires_grad_(True)
        xh = prior.x_hat(x, t)
        yh = op(xh)
        u = op.cov_solve(xh.detach(), (y - yh).detach(), error_bar(t), self.sigma2)
        (g,) = torch.autograd.grad((yh * u).sum(), x)  # (dx_hat/dx_t)^T G^T u
        return (xh.detach() + score_to_estimate(t) * g).detach()

    def step(self, x, t, t_next, prior, op, y):
        return euler_step(x.detach(), self.guided_estimate(x, t, prior, op, y), t, t_next)

    def estimate(self, x, t, prior, op, y):
        return self.guided_estimate(x, t, prior, op, y)
