from __future__ import annotations

import torch

from .base import Prior


class GaussianPrior(Prior):
    """x ~ N(mean, diag(var)). Tweedie's estimate is exact and linear in x_t."""

    def __init__(self, mean, var):
        self.mean = torch.as_tensor(mean, dtype=torch.float64).reshape(-1)
        self.var = torch.as_tensor(var, dtype=torch.float64).reshape(-1).expand_as(self.mean).clone()
        self.dim = self.mean.numel()

    def posterior_var(self, t: float) -> torch.Tensor:
        """Var[x | x_t] = 1 / (1/v + t^2 / (1-t)^2)."""
        return 1 / (1 / self.var + t ** 2 / (1 - t) ** 2)

    def x_hat(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        return self.posterior_var(t) * (self.mean / self.var + t * x_t / (1 - t) ** 2)

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        eps = torch.randn(n, self.dim, generator=generator, dtype=torch.float64)
        return self.mean + self.var.sqrt() * eps
