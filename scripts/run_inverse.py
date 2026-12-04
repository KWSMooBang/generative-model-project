#!/usr/bin/env python
"""Run every (method x seed) in a config against the exact posterior and save per-run metrics.

Usage:  python scripts/run_inverse.py configs/repro_fig1.yaml
Writes  results/<experiment>/exact/metrics.json
        results/<experiment>/<method tag>/seed_<k>/metrics.json   (+ samples.pt if save_samples)
Every metrics.json records the config hash and the invdp source hash, so aggregate.py can drop
runs that came from another config or another version of the code.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from invdp.build import build_method, build_operator, build_prior  # noqa: E402
from invdp.exact import gmm_linear_posterior, importance_posterior  # noqa: E402
from invdp.metrics import measurement_residual, mode_masses, tv  # noqa: E402
from invdp.operators import MatrixOperator  # noqa: E402
from invdp.priors import GMMPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import (file_hash, generator, git_commit, load_config, results_dir, save_json,  # noqa: E402
                         source_hash)


def named(masses, named_modes):
    return {k: float(masses[i]) for k, i in (named_modes or {}).items()}


def reference(cfg, prior, op, y, sigma_y):
    """Exact posterior samples: closed form for GMM + linear operator, importance sampling otherwise."""
    ecfg = cfg.get("exact", {})
    n, gen = ecfg.get("n_samples", 200_000), generator(ecfg.get("seed", 12345))
    if isinstance(prior, GMMPrior) and isinstance(op, MatrixOperator):
        post = gmm_linear_posterior(prior, op, y, sigma_y)
        info = {"kind": "closed_form", "n": n, "posterior_weights": post.weights.tolist()}
        return post.sample(n, gen), None, info
    x, w, ess = importance_posterior(prior, op, y, sigma_y, n, gen)
    return x, w, {"kind": "importance", "n": n, "ess": ess}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp = cfg["experiment"]
    prior = build_prior(cfg["prior"])
    op = build_operator(cfg["operator"], prior.dim)
    y = torch.tensor(cfg["measurement"]["y"], dtype=torch.float64)
    sigma_y = float(cfg["measurement"]["sigma_y"])
    n, n_steps = cfg["sampler"]["n_samples"], cfg["sampler"]["n_steps"]
    save_samples, named_modes = cfg.get("save_samples", False), cfg.get("named_modes")
    has_modes = hasattr(prior, "assign")  # component metrics need a mixture prior
    stamp = {"config": args.config, "config_hash": file_hash(args.config), "source_hash": source_hash(),
             "commit": git_commit()}
    shutil.copy(args.config, results_dir(exp) / "config.yaml")

    # exact posterior
    x_ref, w_ref, info = reference(cfg, prior, op, y, sigma_y)
    res = measurement_residual(x_ref, op, y)
    exact = {"method": "exact", "name": "exact", "residual_mean": float((res * w_ref).sum()) if w_ref is not None
             else float(res.mean()), "reference": info, **stamp}
    if has_modes:
        m_ref = mode_masses(x_ref, prior, w_ref)
        exact.update({"mode_masses": m_ref.tolist(), **named(m_ref, named_modes)})
    out = results_dir(exp, "exact")
    save_json(exact, out / "metrics.json")
    if save_samples:
        idx = (torch.multinomial(w_ref, 5000, replacement=True, generator=generator(0)) if w_ref is not None
               else torch.arange(min(5000, len(x_ref))))
        torch.save(x_ref[idx].float(), out / "samples.pt")
    print(f"[exact] {info['kind']}" + (f" masses {[round(v, 3) for v in m_ref.tolist()]}" if has_modes else ""))

    # approximate posterior samplers
    for mcfg in cfg["methods"]:
        method = build_method(mcfg, sigma_y)
        if method.needs_pinv and not op.has_pinv:
            print(f"[{method.tag}] skipped: operator has no pseudo-inverse")
            continue
        for seed in cfg["seeds"]:
            t0 = time.time()
            x = sample(prior, op, y, method, n, n_steps, generator(seed))
            metrics = {"method": method.tag, "name": method.name, "seed": seed,
                       "residual_mean": float(measurement_residual(x, op, y).mean())}
            if has_modes:
                m = mode_masses(x, prior)
                metrics.update({"mode_masses": m.tolist(), **named(m, named_modes), "tv_modes": tv(m, m_ref)})
            metrics.update({"seconds": round(time.time() - t0, 2), "n_samples": n, "n_steps": n_steps, **stamp})
            d = results_dir(exp, method.tag, f"seed_{seed}")
            save_json(metrics, d / "metrics.json")
            if save_samples:
                torch.save(x.float(), d / "samples.pt")
            shown = ["tv_modes", *(named_modes or {})] if has_modes else ["residual_mean"]
            print(f"[{method.tag} seed {seed}] " + " ".join(f"{k}={metrics[k]:.3f}" for k in shown)
                  + f" ({metrics['seconds']}s)")


if __name__ == "__main__":
    main()
