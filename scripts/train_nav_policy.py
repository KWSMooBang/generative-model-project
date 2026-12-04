#!/usr/bin/env python
"""Train the Diffusion Policy (1D temporal CNN, velocity on the L15 flow path) on the reaching demonstrations.

The policy is conditioned on the start observation only (no goal conditioning).
Usage:  python scripts/train_nav_policy.py configs/train_nav.yaml [--device cuda] [--seeds 0 1 ...]
Writes  checkpoints/nav_policy_seed{k}.pt and results/train_nav/seed_{k}.json (loss log + unguided sanity check)
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from invdp.methods import Unguided  # noqa: E402
from invdp.nav import ReachTask  # noqa: E402
from invdp.nets.temporal_cnn import TemporalCNN  # noqa: E402
from invdp.operators import Mask  # noqa: E402
from invdp.priors import LearnedPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import ROOT, file_hash, generator, git_commit, load_config, results_dir, save_json, source_hash  # noqa: E402


def train_one(cfg, seed, dev, cfg_path):
    demos_hash = file_hash(ROOT / cfg["demos"])  # hash of the data actually loaded
    data = torch.load(ROOT / cfg["demos"])
    a, o = data["actions"].to(dev), data["obs"].to(dev)
    torch.manual_seed(seed)
    arch = {"horizon": data["task"]["horizon"], "action_dim": 2, "obs_dim": 2, "dims": list(cfg["dims"]), "emb": cfg["emb"]}
    net = TemporalCNN(**arch).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-6))
    gen = torch.Generator(device=dev).manual_seed(seed)
    bs, log, t0, running = cfg["batch_size"], [], time.time(), 0.0
    for step in range(1, cfg["steps"] + 1):
        idx = torch.randint(0, len(a), (bs,), device=dev, generator=gen)
        x0, obs = a[idx], o[idx]
        eps = torch.randn(x0.shape, device=dev, generator=gen)
        t = torch.rand(bs, device=dev, generator=gen)
        xt = t[:, None] * x0 + (1 - t)[:, None] * eps
        loss = F.mse_loss(net(xt, t, obs), x0 - eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - cfg["ema"])
        running += loss.item()
        if step % cfg.get("log_every", 1000) == 0:
            log.append({"step": step, "loss": running / cfg.get("log_every", 1000), "seconds": round(time.time() - t0, 1)})
            print(f"[seed {seed}] step {step} loss {log[-1]['loss']:.4f} ({log[-1]['seconds']}s)", flush=True)
            running = 0.0
    path = ROOT / cfg["checkpoint"].format(seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ema.state_dict(), "model": arch, "prediction": "velocity", "task": data["task"],
                "seed": seed, "config_hash": file_hash(cfg_path), "demos_hash": demos_hash,
                "source_hash": source_hash(), "commit": git_commit(), "seconds": round(time.time() - t0, 1)}, path)

    # sanity check: unguided samples at o = (0, 0) vs the generator
    task = ReachTask(data["task"])
    o0 = torch.zeros(2)
    prior = LearnedPrior(ema, dim=task.dim, prediction="velocity", cond=o0.to(dev), device=dev)
    xs = sample(prior, Mask(task.dim, [0]), torch.zeros(1), Unguided(), n=4000, n_steps=50, generator=generator(seed))
    end = task.positions(o0.to(dev), xs)[:, -1].cpu()
    ref = task.sample(o0, 200_000, generator(1))
    lab, ref_lab = task.assign_goal(end), task.assign_goal(ref["endpoint"])  # same nearest-goal buckets for both
    check = {"goal_fraction_policy": torch.bincount(lab, minlength=len(task.goals)).div(len(lab)).tolist(),
             "goal_fraction_generator": torch.bincount(ref_lab, minlength=len(task.goals)).div(len(ref_lab)).tolist(),
             "endpoint_std_policy": [end[lab == j].std(0).tolist() for j in range(len(task.goals))],
             "endpoint_std_generator": [ref["endpoint"][ref_lab == j].std(0).tolist() for j in range(len(task.goals))]}
    save_json({"seed": seed, "log": log, "checkpoint": str(path.relative_to(ROOT)), "sanity": check},
              results_dir(cfg.get("experiment", "train_nav")) / f"seed_{seed}.json")
    print(f"[seed {seed}] saved {path}; sanity {check}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for seed in (args.seeds if args.seeds else cfg["seeds"]):
        train_one(cfg, seed, torch.device(args.device), args.config)


if __name__ == "__main__":
    main()
