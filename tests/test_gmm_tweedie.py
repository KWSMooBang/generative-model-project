"""The analytic GMM prior must give the exact Tweedie estimate E[x | x_t]."""
import pytest
import torch

from invdp.priors import GaussianPrior, GMMPrior
from invdp.utils import generator


def mc_x_hat(prior, x_t, t, n=200_000, seed=0):
    xs = prior.sample(n, generator(seed))
    logw = -0.5 * ((x_t[:, None, :] - t * xs[None]) ** 2).sum(-1) / (1 - t) ** 2
    return torch.softmax(logw, dim=-1) @ xs


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_single_component_equals_gaussian(t):
    g = GaussianPrior([0.5, -1.0], [0.3, 2.0])
    m = GMMPrior([1.0], [[0.5, -1.0]], [[0.3, 2.0]])
    x_t = torch.randn(7, 2, generator=generator(1), dtype=torch.float64)
    assert torch.allclose(m.x_hat(x_t, t), g.x_hat(x_t, t), atol=1e-10)


@pytest.mark.parametrize("t", [0.3, 0.6])
def test_diagonal_gmm_matches_monte_carlo(t):
    prior = GMMPrior.from_stds([0.25, 0.21, 0.25, 0.29], [[-2, 2], [2, 2], [-2, -2], [2, -2]], [[0.6, 0.6]] * 4)
    x_t = torch.tensor([[0.0, 0.0], [1.0, 0.5], [-0.5, 1.2]], dtype=torch.float64)
    assert torch.allclose(prior.x_hat(x_t, t), mc_x_hat(prior, x_t, t), atol=0.03)


def test_full_covariance_gmm_matches_monte_carlo():
    g = generator(2)
    L = torch.randn(2, 3, 3, generator=g, dtype=torch.float64) * 0.5
    covs = L @ L.transpose(1, 2) + 0.05 * torch.eye(3, dtype=torch.float64)
    prior = GMMPrior([0.4, 0.6], [[1.0, 0.0, -1.0], [-1.0, 0.5, 1.0]], covs)
    x_t = torch.tensor([[0.2, 0.1, 0.0], [-0.4, 0.3, 0.5]], dtype=torch.float64)
    assert torch.allclose(prior.x_hat(x_t, 0.5), mc_x_hat(prior, x_t, 0.5), atol=0.03)
