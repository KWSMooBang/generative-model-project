from __future__ import annotations

import torch

from ..path import euler_step
from .base import Method


class Projection(Method):
    """L15 Def. 2.4 / Alg. 2.5: overwrite what the measurement says (DDNM-style).

    x_hat_y = A^+ y + (I - A^+ A) x_hat. No backpropagation; needs A^+; treats y as noiseless.
    """

    name = "projection"
    needs_pinv = True

    @torch.no_grad()
    def guided_estimate(self, x, t, prior, op, y):
        if not op.has_pinv:
            raise ValueError(f"projection needs a pseudo-inverse, {type(op).__name__} has none")
        xh = prior.x_hat(x, t)
        return xh + op.pinv(y) - op.pinv(op(xh))

    @torch.no_grad()
    def step(self, x, t, t_next, prior, op, y):
        return euler_step(x, self.guided_estimate(x, t, prior, op, y), t, t_next)

    def estimate(self, x, t, prior, op, y):
        return self.guided_estimate(x, t, prior, op, y)
