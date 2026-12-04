"""Build priors, operators and methods from config dictionaries (see configs/)."""
from __future__ import annotations

from .methods import DPS, PiGDM, Projection, Unguided
from .operators import LinearIntegrator, Mask, MatrixOperator, Unicycle, compose
from .priors import GaussianPrior, GMMPrior


def build_prior(cfg: dict):
    kind = cfg["type"]
    if kind == "gmm":
        if "stds" in cfg:
            return GMMPrior.from_stds(cfg["weights"], cfg["means"], cfg["stds"])
        return GMMPrior(cfg["weights"], cfg["means"], cfg["covs"])
    if kind == "gaussian":
        return GaussianPrior(cfg["mean"], cfg["var"])
    raise ValueError(f"unknown prior type {kind!r}")


def build_operator(cfg: dict, dim: int):
    kind = cfg["type"]
    if kind == "select":
        return Mask(dim, cfg["keep"])
    if kind == "matrix":
        return MatrixOperator(cfg["A"], cfg.get("offset"))
    if kind in ("linear_integrator", "unicycle"):
        cls = LinearIntegrator if kind == "linear_integrator" else Unicycle
        kwargs = {k: cfg[k] for k in ("s0", "times") if k in cfg}
        dyn = cls(cfg["horizon"], cfg["dt"], **kwargs)
        return compose(Mask(dyn.out_dim, cfg["select"]), dyn) if "select" in cfg else dyn
    raise ValueError(f"unknown operator type {kind!r}")


def build_method(cfg: dict, sigma_y: float):
    name = cfg["name"]
    if name == "dps":
        return DPS(cfg["zeta"])
    if name == "pigdm":
        return PiGDM(cfg.get("sigma_y", sigma_y))
    if name == "projection":
        return Projection()
    if name == "unguided":
        return Unguided()
    raise ValueError(f"unknown method {name!r}")
