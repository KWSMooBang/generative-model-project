"""MNIST loaded once into memory, scaled to [-1, 1]."""
from __future__ import annotations

import torch

from .utils import ROOT


def load_mnist(train: bool, device="cpu"):
    import torchvision

    ds = torchvision.datasets.MNIST(str(ROOT / "data"), train=train, download=True)
    x = ds.data.float().div(255.0).mul(2).sub(1).unsqueeze(1)  # (N, 1, 28, 28) in [-1, 1]
    return x.to(device), ds.targets.clone().to(device)


def mnist_mask(kind: str) -> list[int]:
    """Indices of observed pixels in a flattened 28x28 image."""
    if kind == "top_half":  # observe rows 0..13, inpaint the bottom half
        return [r * 28 + c for r in range(14) for c in range(28)]
    if kind == "all":
        return list(range(784))
    raise ValueError(f"unknown mask {kind!r}")
