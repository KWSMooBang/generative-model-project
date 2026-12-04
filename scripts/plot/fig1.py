#!/usr/bin/env python
"""Figure for the L15 Fig. 1 reproduction: exact posterior next to DPS, PiGDM and projection.

Usage:  python scripts/plot/fig1.py configs/repro_fig1.yaml
Writes  paper/figures/fig1_repro.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from invdp.build import build_prior  # noqa: E402
from invdp.utils import ROOT, generator, load_config  # noqa: E402


def title(tag: str) -> str:
    if tag == "exact":
        return "exact posterior"
    if tag.startswith("dps_zeta"):
        return f"DPS (ζ = {tag[len('dps_zeta'):]})"
    return {"pigdm": "ΠGDM", "projection": "projection"}.get(tag, tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = ROOT / "results" / cfg["experiment"]
    pcfg = cfg["plot"]
    label = pcfg.get("label_mode", "upper")
    prior_x = build_prior(cfg["prior"]).sample(1500, generator(0))
    y = cfg["measurement"]["y"]
    keep = cfg["operator"].get("keep") if cfg["operator"]["type"] == "select" else None

    panels = pcfg["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.9), sharex=True, sharey=True)
    for ax, tag in zip(axes, panels):
        d = base / "exact" if tag == "exact" else base / tag / f"seed_{pcfg.get('seed', 0)}"
        x = torch.load(d / "samples.pt")[:1000]
        metrics = json.loads((d / "metrics.json").read_text())
        ax.scatter(prior_x[:, 0], prior_x[:, 1], s=3, c="#c9cfdb", linewidths=0)
        ax.scatter(x[:, 0], x[:, 1], s=3, c="#1f3f8f", linewidths=0, alpha=0.8)
        if keep == [0]:
            ax.axvline(y[0], color="0.45", lw=1)
        elif keep == [1]:
            ax.axhline(y[0], color="0.45", lw=1)
        ax.set_title(title(tag), fontsize=10)
        ax.text(0.5, 0.02, f"{label} mode {100 * metrics[label]:.0f}%", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=8, color="0.3")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig1_repro.{ext}", dpi=200)
    print(f"wrote {out / 'fig1_repro.pdf'}")


if __name__ == "__main__":
    main()
