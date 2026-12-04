"""Gaussian mixture prior with the exact Tweedie estimate (L15 Fig. 1 uses an exact prior score).

Components may have full covariances; everything is computed in each component's
eigenbasis, which also handles near-singular covariances (e.g. action chunks on a
low-dimensional manifold).
"""
from __future__ import annotations

import math

import torch

from .base import Prior


class GMMPrior(Prior):
    def __init__(self, weights, means, covs):
        w = torch.as_tensor(weights, dtype=torch.float64)
        self.weights = w / w.sum()
        self.means = torch.as_tensor(means, dtype=torch.float64)  # (K, d)
        covs = torch.as_tensor(covs, dtype=torch.float64)
        if covs.dim() == 2:  # (K, d) diagonal variances
            covs = torch.diag_embed(covs)
        self.covs = 0.5 * (covs + covs.transpose(-1, -2))  # (K, d, d)
        lam, U = torch.linalg.eigh(self.covs)
        self.lam = lam.clamp_min(0.0)  # (K, d)
        self.U = U  # (K, d, d), columns are eigenvectors
        self.mu_rot = torch.einsum("kij,ki->kj", U, self.means)  # U_k^T mu_k
        self.K, self.dim = self.means.shape

    @classmethod
    def from_stds(cls, weights, means, stds):
        stds = torch.as_tensor(stds, dtype=torch.float64)
        return cls(weights, means, stds ** 2)

    def _components(self, x_t: torch.Tensor, t: float):
        """Per-component log p_t(x_t, k) and E[x | x_t, k] (both exact)."""
        a, b2 = t, (1 - t) ** 2
        z = torch.einsum("kij,ni->nkj", self.U, x_t)  # (n, K, d) in each eigenbasis
        mv = a * a * self.lam + b2  # marginal variance of x_t | k
        diff = z - a * self.mu_rot[None]
        logp = (self.weights.log()[None]
                - 0.5 * torch.log(2 * math.pi * mv).sum(-1)[None]
                - 0.5 * (diff ** 2 / mv[None]).sum(-1))
        # posterior mean in the eigenbasis, written so that lam -> 0 stays finite
        m_rot = (b2 * self.mu_rot[None] + a * self.lam[None] * z) / (b2 + a * a * self.lam[None])
        m = torch.einsum("kij,nkj->nki", self.U, m_rot)
        return logp, m

    def x_hat(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        logp, m = self._components(x_t, t)
        r = torch.softmax(logp, dim=-1)
        return torch.einsum("nk,nkd->nd", r, m)

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        k = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        eps = torch.randn(n, self.dim, generator=generator, dtype=torch.float64)
        return self.means[k] + torch.einsum("nij,nj->ni", self.U[k], self.lam[k].sqrt() * eps)

    def log_component(self, x: torch.Tensor) -> torch.Tensor:
        """log w_k + log N(x; mu_k, Sigma_k), shape (n, K)."""
        lam = self.lam.clamp_min(1e-12)
        z = torch.einsum("kij,ni->nkj", self.U, x) - self.mu_rot[None]
        return (self.weights.log()[None] - 0.5 * torch.log(2 * math.pi * lam).sum(-1)[None]
                - 0.5 * (z ** 2 / lam[None]).sum(-1))

    def assign(self, x: torch.Tensor) -> torch.Tensor:
        """Mode label of each sample: the most responsible component."""
        return self.log_component(x).argmax(-1)
