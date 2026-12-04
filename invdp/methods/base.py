from __future__ import annotations

import torch

from ..path import euler_step


class Method:
    """A posterior sampler differs from the ordinary sampler only inside a step (L15 slide 10)."""

    name = "method"
    needs_pinv = False

    @property
    def tag(self) -> str:
        """Directory name for results (includes hyperparameters)."""
        return self.name

    def step(self, x, t, t_next, prior, op, y):
        raise NotImplementedError

    def estimate(self, x, t, prior, op, y):
        """Clean estimate returned at the end of sampling."""
        raise NotImplementedError


class Unguided(Method):
    """The prior sampler with no measurement term (sanity check: reproduces the prior)."""

    name = "unguided"

    @torch.no_grad()
    def step(self, x, t, t_next, prior, op, y):
        return euler_step(x, prior.x_hat(x, t), t, t_next)

    @torch.no_grad()
    def estimate(self, x, t, prior, op, y):
        return prior.x_hat(x, t)
