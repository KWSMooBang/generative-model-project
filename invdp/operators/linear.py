from __future__ import annotations

import torch

from .base import Operator


class MatrixOperator(Operator):
    """Affine operator A x + b (b = 0 unless given)."""

    def __init__(self, A, offset=None):
        self.A = torch.as_tensor(A, dtype=torch.float64)
        self.out_dim, self.in_dim = self.A.shape
        self.offset = (torch.zeros(self.out_dim, dtype=torch.float64) if offset is None
                       else torch.as_tensor(offset, dtype=torch.float64).reshape(-1))
        self.A_pinv = torch.linalg.pinv(self.A)
        self.AAt = self.A @ self.A.T

    def forward(self, x):
        return x @ self.A.T.to(x) + self.offset.to(x)

    @property
    def has_pinv(self):
        return True

    def pinv(self, y):
        """A^+ (y - b)."""
        return (y - self.offset.to(y)) @ self.A_pinv.T.to(y)

    def jacobian(self, x):
        return self.A.to(x).expand(x.shape[0], *self.A.shape)

    def cov_solve(self, x_hat, r, r2, sigma2):
        C = r2 * self.AAt + sigma2 * torch.eye(self.out_dim, dtype=torch.float64)
        return torch.linalg.solve(C.to(r), r.T).T


class Mask(MatrixOperator):
    """Keep a subset of coordinates (inpainting, or 'only the horizontal coordinate' in L15 Fig. 1).

    A A^T = I, so the PiGDM solve is a division; forward and pinv are index operations.
    """

    def __init__(self, dim: int, keep):
        keep = torch.as_tensor(keep, dtype=torch.long).reshape(-1)
        if ((keep < -dim) | (keep >= dim)).any():
            raise ValueError(f"Mask indices must lie in [-{dim}, {dim}), got {keep.tolist()}")
        self.keep = torch.where(keep < 0, keep + dim, keep)  # normalize so duplicates are caught
        if len(set(self.keep.tolist())) != len(self.keep):
            raise ValueError("Mask indices must be unique; use MatrixOperator for repeated measurements")
        A = torch.eye(dim, dtype=torch.float64)[self.keep]
        super().__init__(A)

    def forward(self, x):
        return x[..., self.keep]

    def pinv(self, y):
        out = y.new_zeros(*y.shape[:-1], self.in_dim)
        out[..., self.keep] = y
        return out

    def cov_solve(self, x_hat, r, r2, sigma2):
        return r / (r2 + sigma2)
