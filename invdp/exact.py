"""Reference posteriors to measure each approximation's bias against."""
from __future__ import annotations

import torch

from .operators import MatrixOperator
from .priors import GMMPrior


def gmm_linear_posterior(prior: GMMPrior, op: MatrixOperator, y, sigma_y: float) -> GMMPrior:
    """Exact p(x | y) for a GMM prior and y = A x + b + N(0, sigma_y^2 I): again a GMM."""
    A, b = op.A, op.offset
    y = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    m, d = A.shape
    R = sigma_y ** 2 * torch.eye(m, dtype=torch.float64)
    AS = A @ prior.covs                                    # (K, m, d)
    S = AS @ A.T + R
    gain = torch.linalg.solve(S, AS).transpose(-1, -2)     # Sigma A^T S^{-1}, (K, d, m)
    pred = prior.means @ A.T + b                           # (K, m)
    means = prior.means + (gain @ (y - pred).unsqueeze(-1)).squeeze(-1)
    I_KA = torch.eye(d, dtype=torch.float64) - gain @ A   # Joseph form: stays PSD for tiny sigma_y
    covs = I_KA @ prior.covs @ I_KA.transpose(-1, -2) + gain @ R @ gain.transpose(-1, -2)
    loglik = torch.distributions.MultivariateNormal(pred, covariance_matrix=S).log_prob(y)
    weights = torch.softmax(prior.weights.log() + loglik, dim=0)
    return GMMPrior(weights, means, covs)


@torch.no_grad()
def importance_posterior(prior, op, y, sigma_y: float, n: int, generator: torch.Generator | None = None):
    """Self-normalized importance sampling from the prior; works for any (nonlinear) operator.

    Returns samples, normalized weights and the effective sample size.
    """
    x = prior.sample(n, generator)
    y = torch.as_tensor(y, dtype=x.dtype)
    logw = -0.5 * ((y - op(x)) ** 2).sum(-1) / sigma_y ** 2
    w = torch.softmax(logw, dim=0)
    ess = 1.0 / (w ** 2).sum()
    return x, w, float(ess)
