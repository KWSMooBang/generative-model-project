import torch

from invdp.datasets import mnist_mask
from invdp.nets.unet_mnist import FlatImageModel, SmallUNet
from invdp.priors import LearnedPrior


def test_unet_shapes_and_flat_wrapper():
    net = SmallUNet(channels=32).eval()
    x = torch.randn(3, 1, 28, 28)
    assert net(x, torch.rand(3)).shape == (3, 1, 28, 28)
    flat = FlatImageModel(net)
    assert flat(x.reshape(3, -1), torch.rand(3)).shape == (3, 784)


def test_velocity_prediction_gives_x_hat():
    """With v = x - eps exactly, x_hat = x_t + (1 - t) v recovers x."""
    x, eps, t = torch.randn(4, 5), torch.randn(4, 5), 0.3
    x_t = t * x + (1 - t) * eps

    class Oracle(torch.nn.Module):
        def forward(self, xt, tt):
            return x - eps

    prior = LearnedPrior(Oracle(), dim=5, prediction="velocity")
    assert torch.allclose(prior.x_hat(x_t, t), x, atol=1e-6)


def test_top_half_mask():
    keep = mnist_mask("top_half")
    assert len(keep) == 392 and max(keep) == 13 * 28 + 27
