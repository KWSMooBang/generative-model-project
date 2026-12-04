"""Closed-form GMM posterior vs importance sampling (independent check of the reference)."""
import pytest
import torch

from invdp.exact import gmm_linear_posterior, importance_posterior
from invdp.metrics import mode_masses
from invdp.operators import Mask
from invdp.priors import GMMPrior
from invdp.utils import generator


def test_posterior_variance_survives_tiny_noise():
    """Joseph-form update: with sigma_y = 1e-9 the measured variance is ~1e-18, not 0 or negative."""
    post = gmm_linear_posterior(GMMPrior([1.0], [[0.0]], [[1.0]]), Mask(1, [0]), torch.tensor([0.3]), 1e-9)
    var = float(post.covs[0, 0, 0])
    assert 0.5e-18 < var < 2e-18
    assert float(post.means[0, 0]) == pytest.approx(0.3)


def test_closed_form_masses_match_importance_sampling():
    prior = GMMPrior.from_stds([0.25, 0.3, 0.25, 0.2], [[-2, 1.5], [1.5, 1.5], [-2, -1.5], [1.5, -1.5]],
                               [[0.5, 0.5], [0.15, 0.5], [0.5, 0.5], [0.6, 0.5]])
    op, y, s = Mask(2, [0]), torch.tensor([1.5], dtype=torch.float64), 0.3
    exact = mode_masses(gmm_linear_posterior(prior, op, y, s).sample(200_000, generator(0)), prior)
    x, w, ess = importance_posterior(prior, op, y, s, 400_000, generator(1))
    assert ess > 10_000
    assert torch.allclose(exact, mode_masses(x, prior, w), atol=0.01)
