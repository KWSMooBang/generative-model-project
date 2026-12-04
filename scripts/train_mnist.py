#!/usr/bin/env python
"""Train the MNIST velocity network on the L15 flow path (x_t = t x + (1-t) eps, target v = x - eps).

Usage:  python scripts/train_mnist.py configs/train_mnist.yaml [--device cuda]
Writes  the EMA weights to cfg.checkpoint, and results/train_mnist/{log.json,samples.png}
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

from invdp.datasets import load_mnist  # noqa: E402
from invdp.methods import Unguided  # noqa: E402
from invdp.nets.unet_mnist import FlatImageModel, SmallUNet  # noqa: E402
from invdp.operators import Mask  # noqa: E402
from invdp.priors import LearnedPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import ROOT, file_hash, git_commit, load_config, results_dir, save_json, source_hash  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = torch.device(args.device)
    torch.manual_seed(cfg["seed"])

    x, _ = load_mnist(train=True, device=dev)
    arch = {"channels": cfg["channels"], "mult": list(cfg["mult"]), "dropout": cfg["dropout"]}
    net = SmallUNet(**arch).to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
    warmup = cfg.get("warmup", 500)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    bs, steps, decay = cfg["batch_size"], cfg["steps"], cfg["ema"]
    # native BF16 needs compute capability 8.0+ on the GPU actually used; FP32 otherwise
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    print(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M, {steps} steps on {dev}")

    log, t0, running = [], time.time(), 0.0
    for step in range(1, steps + 1):
        x0 = x[torch.randint(0, len(x), (bs,), device=dev, generator=gen)]
        eps = torch.randn(x0.shape, device=dev, generator=gen)
        t = torch.rand(bs, device=dev, generator=gen)
        xt = t[:, None, None, None] * x0 + (1 - t)[:, None, None, None] * eps
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            v = net(xt, t)
        loss = F.mse_loss(v.float(), x0 - eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - decay)
        running += loss.item()
        if step % cfg.get("log_every", 500) == 0:
            log.append({"step": step, "loss": running / cfg.get("log_every", 500), "seconds": round(time.time() - t0, 1)})
            print(f"step {step} loss {log[-1]['loss']:.4f} ({log[-1]['seconds']}s)", flush=True)
            running = 0.0

    ckpt = ROOT / cfg["checkpoint"]
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ema.state_dict(), "model": arch, "prediction": "velocity", "config": cfg,
                "config_hash": file_hash(args.config), "source_hash": source_hash(), "commit": git_commit(),
                "seconds": round(time.time() - t0, 1)}, ckpt)
    out = results_dir("train_mnist")
    save_json({"log": log, "checkpoint": cfg["checkpoint"], "seconds": round(time.time() - t0, 1)}, out / "log.json")

    # unconditional samples from the EMA network, as a sanity check
    prior = LearnedPrior(FlatImageModel(ema), dim=784, prediction="velocity", device=dev)
    xs = sample(prior, Mask(784, [0]), torch.zeros(1), Unguided(), n=64, n_steps=100,
                generator=torch.Generator().manual_seed(0))
    import torchvision

    torchvision.utils.save_image((xs.reshape(-1, 1, 28, 28) + 1) / 2, out / "samples.png", nrow=8)
    print(f"saved {ckpt} and {out / 'samples.png'}")


if __name__ == "__main__":
    main()
