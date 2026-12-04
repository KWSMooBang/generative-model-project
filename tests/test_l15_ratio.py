"""L15 slides 17-18: x ~ N(0, 1), y = x + n, sigma_y^2 = 0.1, t = 1/2. Everything is exact here."""
import math

import pytest
import torch

from invdp.methods import PiGDM
from invdp.operators import Mask
from invdp.path import error_bar, time_grid
from invdp.priors import GaussianPrior
from invdp.sampler import sample
from invdp.utils import generator


def test_error_bar_at_half():
    assert error_bar(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [{"t_min": 0.0}, {"t_max": 1.0}, {"t_min": 0.6, "t_max": 0.5}, {"n_steps": 0}])
def test_time_grid_rejects_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        time_grid(**{"n_steps": 10, **kwargs})


def test_dps_overweights_by_six():
    r2, s2 = error_bar(0.5), 0.1
    assert (r2 + s2) / s2 == pytest.approx(6.0)


@pytest.mark.parametrize("t", [0.2, 0.5, 0.8])
def test_gaussian_estimate_matches_lecture(t):
    prior = GaussianPrior([0.0], [1.0])
    x_t = torch.linspace(-2, 2, 5, dtype=torch.float64)[:, None]
    expected = t * x_t / (t ** 2 + (1 - t) ** 2)
    assert torch.allclose(prior.x_hat(x_t, t), expected)
    assert float(prior.posterior_var(t)) == pytest.approx(error_bar(t))


@pytest.mark.parametrize("t", [0.2, 0.5, 0.8])
def test_pigdm_estimate_is_exact_for_gaussian_prior(t):
    """For a Gaussian prior PiGDM's term is exact (slide 18b), so x_hat_y must equal E[x | x_t, y]."""
    s2, y = 0.1, torch.tensor([0.7], dtype=torch.float64)
    x_t = torch.tensor([[0.2], [-1.0], [1.5]], dtype=torch.float64)
    est = PiGDM(math.sqrt(s2)).guided_estimate(x_t, t, GaussianPrior([0.0], [1.0]), Mask(1, [0]), y)
    prec = 1 + t ** 2 / (1 - t) ** 2 + 1 / s2
    exact = (t * x_t / (1 - t) ** 2 + y / s2) / prec
    assert torch.allclose(est, exact, atol=1e-10)


def test_pigdm_samples_the_exact_gaussian_posterior():
    s2, y = 0.1, 0.8
    x = sample(GaussianPrior([0.0], [1.0]), Mask(1, [0]), [y], PiGDM(math.sqrt(s2)), n=20000,
               n_steps=200, generator=generator(0))
    assert float(x.mean()) == pytest.approx(y / (1 + s2), abs=0.01)
    assert float(x.var()) == pytest.approx(s2 / (1 + s2), abs=0.005)
