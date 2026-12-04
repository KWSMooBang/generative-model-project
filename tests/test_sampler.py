"""End-to-end checks of the shared sampler."""
import torch

from invdp.methods import Projection, Unguided
from invdp.metrics import mode_masses, tv
from invdp.operators import Mask
from invdp.priors import GMMPrior
from invdp.sampler import sample
from invdp.utils import generator

PRIOR = GMMPrior.from_stds([0.25, 0.21, 0.25, 0.29], [[-2, 2], [2, 2], [-2, -2], [2, -2]], [[0.6, 0.6]] * 4)


def test_unguided_sampler_reproduces_the_prior():
    x = sample(PRIOR, Mask(2, [0]), [0.0], Unguided(), n=4000, n_steps=200, generator=generator(0))
    assert tv(mode_masses(x, PRIOR), PRIOR.weights) < 0.04


def test_projection_pins_the_measured_coordinate():
    x = sample(PRIOR, Mask(2, [0]), [1.5], Projection(), n=500, n_steps=100, generator=generator(0))
    assert torch.allclose(x[:, 0], torch.full((500,), 1.5, dtype=torch.float64), atol=1e-9)
