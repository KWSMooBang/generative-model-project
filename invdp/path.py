"""Lecture 15 conventions (flow path).

t = 0 is noise, t = 1 is data:  x_t = t * x + (1 - t) * eps.
(The DPS papers run time the other way; everything in this repo follows the lecture.)
"""
from __future__ import annotations

import torch


def interpolate(x: torch.Tensor, eps: torch.Tensor, t: float) -> torch.Tensor:
    return t * x + (1 - t) * eps


def error_bar(t: float) -> float:
    """PiGDM error bar r_t^2 = (1-t)^2 / (t^2 + (1-t)^2).

    Exact Var[x | x_t] when x ~ N(0, I) (L15 Def. 2.3, slide 18).
    """
    return (1 - t) ** 2 / (t ** 2 + (1 - t) ** 2)


def time_grid(n_steps: int, t_min: float = 1e-3, t_max: float = 1 - 1e-3) -> list[float]:
    """Grid 0 < t_0 < ... < t_N < 1 as in L15 Alg. 2.2 / 2.5 (N steps, N + 1 points)."""
    if n_steps < 1:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    if not 0 < t_min < t_max < 1:
        raise ValueError(f"need 0 < t_min < t_max < 1, got t_min={t_min}, t_max={t_max}")
    return torch.linspace(t_min, t_max, n_steps + 1, dtype=torch.float64).tolist()


def euler_step(x: torch.Tensor, x_hat: torch.Tensor, t: float, t_next: float) -> torch.Tensor:
    """Lecture 06 sampler: x <- x + (t_next - t) * (x_hat - x) / (1 - t)."""
    return x + (t_next - t) * (x_hat - x) / (1 - t)


def score_to_estimate(t: float) -> float:
    """Factor in x_hat_y = x_hat + ((1-t)^2 / t) * grad log p_t(y | x_t)  (L15 slide 10, step 3)."""
    return (1 - t) ** 2 / t
