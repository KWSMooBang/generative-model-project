"""One sampler for every method: the method decides what happens inside each step."""
from __future__ import annotations

import torch

from .path import time_grid


@torch.no_grad()
def _init(prior, n: int, t0: float, generator: torch.Generator | None) -> torch.Tensor:
    eps = torch.randn(n, prior.dim, generator=generator, dtype=prior.dtype).to(prior.device)
    return (1 - t0) * eps  # L15 Alg. 2.2 line 1 with a zero prior guess


def sample(prior, op, y, method, n: int, n_steps: int = 200, generator: torch.Generator | None = None,
           t_min: float = 1e-3, t_max: float = 1 - 1e-3) -> torch.Tensor:
    """Draw n approximate posterior samples x ~ p(x | y).

    prior  : invdp.priors.Prior (gives x_hat(x_t, t))
    op     : invdp.operators.Operator (forward model A)
    y      : measurement, shape (m,) or (n, m)
    method : invdp.methods.Method
    Returns the method's clean estimate at the last grid point (L15 Alg. 2.2 / 2.5 return line).
    """
    ts = time_grid(n_steps, t_min, t_max)
    y = torch.as_tensor(y, dtype=prior.dtype, device=prior.device)
    x = _init(prior, n, ts[0], generator)
    for t, t_next in zip(ts[:-1], ts[1:]):
        x = method.step(x, t, t_next, prior, op, y)
    return method.estimate(x, ts[-1], prior, op, y).detach()
