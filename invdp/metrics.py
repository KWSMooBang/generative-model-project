from __future__ import annotations

import torch


def mode_masses(x: torch.Tensor, prior, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Fraction of (weighted) samples in each prior component's MAP region.

    The regions are a fixed partition of x-space, and exact and approximate samples are labelled by the
    same rule, so the TV between two such vectors compares the two distributions on that partition.
    When components overlap this is not the latent component posterior; closed-form references also
    record those weights (reference.posterior_weights in the exact metrics).
    """
    lab = prior.assign(x)
    w = torch.ones(len(x), dtype=torch.float64) if weights is None else weights.to(torch.float64)
    counts = torch.zeros(prior.K, dtype=torch.float64).index_add_(0, lab, w)
    return counts / counts.sum()


def tv(p: torch.Tensor, q: torch.Tensor) -> float:
    """Total variation between two mode-mass vectors (the 'mode probability error')."""
    return 0.5 * float((p - q).abs().sum())


def measurement_residual(x: torch.Tensor, op, y) -> torch.Tensor:
    """Per-sample ||y - A(x)||^2.

    At a fixed y, compare with the exact posterior's residual at the same y (it is not m * sigma_y^2).
    Only averaged over observations generated from the prior (e.g. many test images) does a calibrated
    sampler give m * sigma_y^2; fitting the noise drives it lower (DPS, projection: L15 slide 21).
    """
    y = torch.as_tensor(y, dtype=x.dtype)
    return ((y - op(x)) ** 2).sum(-1)


def psnr(x: torch.Tensor, ref: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = ((x - ref) ** 2).flatten(1).mean(-1)
    return 10 * torch.log10(data_range ** 2 / mse)


def sliced_w2(a: torch.Tensor, b: torch.Tensor, n_proj: int = 64, generator: torch.Generator | None = None) -> float:
    """Sliced 2-Wasserstein distance between two equal-size sample sets.

    Note: W2 grows like distance * sqrt(mode-weight error), so it is noisy for multimodal
    posteriors at small sample sizes; report it next to the mode masses.
    """
    n = min(len(a), len(b))
    d = torch.randn(a.shape[1], n_proj, generator=generator, dtype=a.dtype)
    d = d / d.norm(dim=0, keepdim=True)
    pa = (a[:n] @ d).sort(dim=0).values
    pb = (b[:n] @ d).sort(dim=0).values
    return float(((pa - pb) ** 2).mean().sqrt())
