"""Diffusion Policy denoiser: 1D temporal CNN over the action chunk (scaled-down Chi et al. 2023).

TODO (extension stage, 12/10-12/15):
- input: noisy chunk x_t (n, 2H), t (n,), observation o (n, obs_dim)
- output: x_hat (n, 2H) for prediction="x0"
- conditioning on (t, o) by FiLM, as in Diffusion Policy
- wrap with invdp.priors.LearnedPrior(model, dim=2H, cond=o)
"""
import torch.nn as nn


class TemporalCNN(nn.Module):
    def __init__(self, horizon: int = 16, action_dim: int = 2, obs_dim: int = 2, channels: int = 128):
        super().__init__()
        raise NotImplementedError("Diffusion Policy denoiser: extension stage (12/10-12/15)")
