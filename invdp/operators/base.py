"""Measurement operators y = A(x) + noise.

Linear operators expose a pseudo-inverse, so projection applies; nonlinear ones do not
(L15 slide 22: for nonlinear operators only DPS-type methods apply directly).
"""
from __future__ import annotations

import torch


class Operator:
    in_dim: int
    out_dim: int

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def has_pinv(self) -> bool:
        return False

    def pinv(self, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"{type(self).__name__} has no pseudo-inverse; projection does not apply")

    def jacobian(self, x: torch.Tensor) -> torch.Tensor:
        """(n, m, d) Jacobian at each row of x, by autograd. Linear operators override this."""
        def f(xi):
            return self.forward(xi.unsqueeze(0)).squeeze(0)
        return torch.vmap(torch.func.jacrev(f))(x)

    def cov_solve(self, x_hat: torch.Tensor, r: torch.Tensor, r2: float, sigma2: float) -> torch.Tensor:
        """u = (r2 * G G^T + sigma2 * I)^{-1} r, G = dA/dx at x_hat (PiGDM, linearized if A is nonlinear)."""
        G = self.jacobian(x_hat)
        eye = torch.eye(G.shape[1], dtype=G.dtype, device=G.device)
        C = r2 * G @ G.transpose(1, 2) + sigma2 * eye
        return torch.linalg.solve(C, r.unsqueeze(-1)).squeeze(-1)


class Compose(Operator):
    """outer(inner(x)) for operators that are not both linear."""

    def __init__(self, outer: Operator, inner: Operator):
        self.outer, self.inner = outer, inner
        self.in_dim, self.out_dim = inner.in_dim, outer.out_dim

    def forward(self, x):
        return self.outer(self.inner(x))


def compose(outer: Operator, inner: Operator) -> Operator:
    """Compose two operators; two linear (affine) operators stay linear, so projection still applies."""
    from .linear import MatrixOperator

    if isinstance(outer, MatrixOperator) and isinstance(inner, MatrixOperator):
        A = outer.A @ inner.A
        offset = outer.A @ inner.offset + outer.offset
        return MatrixOperator(A, offset)
    return Compose(outer, inner)
