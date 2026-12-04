#!/usr/bin/env python
"""Train the small CNN used to check the class of MNIST reconstructions (evaluation only).

Usage:  python scripts/train_mnist_classifier.py [--device cuda] [--epochs 3]
Writes  checkpoints/mnist_classifier.pt and results/train_mnist/classifier.json (test accuracy)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from invdp.datasets import load_mnist  # noqa: E402
from invdp.nets.classifier_mnist import MNISTClassifier  # noqa: E402
from invdp.utils import ROOT, results_dir, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    x, y = load_mnist(train=True, device=dev)
    xt, yt = load_mnist(train=False, device=dev)
    net = MNISTClassifier().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    for epoch in range(args.epochs):
        net.train()
        for idx in torch.randperm(len(x), device=dev, generator=gen).split(128):
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = torch.cat([net(b).argmax(-1) for b in xt.split(1000)]).eq(yt).float().mean().item()
        print(f"epoch {epoch + 1} test accuracy {acc:.4f}")
    path = ROOT / "checkpoints" / "mnist_classifier.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    save_json({"test_accuracy": acc, "epochs": args.epochs, "seed": args.seed}, results_dir("train_mnist") / "classifier.json")


if __name__ == "__main__":
    main()
