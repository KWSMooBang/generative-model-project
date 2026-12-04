#!/usr/bin/env python
"""Figures for paper/main.tex.

Usage:  python scripts/plot/paper_figures.py [--device cpu]
Reads   paper/figures/mnist_{inpaint_bottom,denoise}.png (from run_mnist.py), the reaching policies (seed 0)
Writes  paper/figures/fig_mnist.pdf, paper/figures/fig_trajectories.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from invdp.sampler import sample  # noqa: E402
from invdp.utils import generator, load_config  # noqa: E402
from run_nav import Runner, make_method, target_of  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "font.family": "serif"})
LABEL = {"unguided": "unguided", "dps": "DPS", "pigdm": "ΠGDM", "projection": "projection"}


def fig_mnist():
    rows = ["ground truth", "measurement", "unguided", "DPS", "ΠGDM", "projection"]
    sig = {t["name"]: t["sigma_y"] for t in load_config(ROOT / "configs" / "repro_mnist.yaml")["tasks"]}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.75))
    for ax, (name, title) in zip(axes, [("inpaint_bottom", "Inpainting (top half observed)"), ("denoise", rf"Denoising ($\sigma_y = {sig['denoise']:g}$)")]):
        img = plt.imread(ROOT / "paper" / "figures" / f"mnist_{name}.png")
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([2 + 14 + 30 * i for i in range(len(rows))])
        ax.set_yticklabels(rows if ax is axes[0] else [])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(ROOT / "paper" / "figures" / "fig_mnist.pdf")


def panel(ax, runner, sc, name, zeta, n=100):
    task, o = runner.task, runner.o
    if not runner.applicable(name, sc):
        ax.text(0.35, 0.6, "n/a\n(no pseudo-\ninverse)", ha="center", va="center", transform=ax.transAxes, color="0.4")
    else:
        prior = runner.prior("learned", runner.cfg["seeds"][0])
        A = sample(prior, runner.op(sc), target_of(sc), make_method(name, sc["sigma_y"], zeta), n,
                   runner.cfg["n_steps"], generator(runner.cfg["seeds"][0]))
        pos = task.positions(o, A.to("cpu", torch.float64))
        for p in pos:
            p = torch.cat([o[None], p])
            ax.plot(p[:, 0], p[:, 1], lw=0.35, alpha=0.45, color="#1f3f8f")
    ax.scatter(task.goals[:, 0], task.goals[:, 1], marker="x", s=10, color="0.55", zorder=3, linewidths=0.8)
    t = target_of(sc)
    if sc["kind"] == "endpoint_x":
        ax.axvline(float(t[0]), color="#c0392b", lw=0.8)
    else:
        ax.scatter(t.reshape(-1, 2)[:, 0], t.reshape(-1, 2)[:, 1], s=14, color="#c0392b", zorder=4)
    ax.set_xlim(-1.7, 1.9)
    ax.set_ylim(-0.4, 3.0)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_trajectories(device):
    rows = [("configs/ext_nav.yaml", "waypoint_far_left", "linear\nwaypoint (step {waypoint})"),
            ("configs/ext_nav_unicycle.yaml", "x_only_right", "unicycle\nendpoint x only")]
    methods = ["unguided", "dps", "pigdm", "projection"]
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(5.5, 2.85), squeeze=False)
    for i, (path, sname, label) in enumerate(rows):
        runner = Runner(load_config(path), path, device)
        zeta = runner.load_checked("learned", "dps_tuning.json")["chosen"]
        sc = runner.scen(sname)
        for j, name in enumerate(methods):
            panel(axes[i, j], runner, sc, name, zeta)
            if i == 0:
                axes[i, j].set_title(LABEL[name])
        axes[i, 0].set_ylabel(label.format(**sc))
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.3)
    fig.savefig(ROOT / "paper" / "figures" / "fig_trajectories.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    fig_mnist()
    fig_trajectories(args.device)
    print("wrote paper/figures/fig_mnist.pdf and fig_trajectories.pdf")


if __name__ == "__main__":
    main()
