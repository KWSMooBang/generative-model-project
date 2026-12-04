from __future__ import annotations

import torch


class Prior:
    """Anything that returns the clean-data estimate x_hat(x_t, t) = E[x | x_t] (L15 notation).

    Every method only talks to a prior through x_hat, so analytic priors and learned
    networks are interchangeable.
    """

    dim: int
    dtype: torch.dtype = torch.float64
    device: torch.device = torch.device("cpu")

    def x_hat(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        raise NotImplementedError

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Exact prior samples, when the prior can produce them."""
        raise NotImplementedError(f"{type(self).__name__} cannot sample exactly")
