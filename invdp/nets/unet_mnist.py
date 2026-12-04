"""Small UNet denoiser for MNIST (28x28), trained on the L15 flow path.

TODO (reproduction stage, 12/3-12/9):
- input: x_t (n, 1, 28, 28) and t (n,); output: x_hat (prediction="x0") or velocity
- wrap with invdp.priors.LearnedPrior(model, dim=784, prediction=...), flattening images
- keep it small enough to train in about one GPU-hour
"""
import torch.nn as nn


class SmallUNet(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        raise NotImplementedError("MNIST UNet: reproduction stage (12/3-12/9)")
