#!/usr/bin/env python
"""MNIST reproduction: the three L15 samplers (+ unguided) on bottom-half inpainting and denoising.

Usage:  python scripts/run_mnist.py configs/repro_mnist.yaml [--device cuda]
Steps:  1. tune the DPS step size per task on the tuning images (mean sample PSNR)
        2. run every task x method x seed on the test images
        3. write results/summary/repro_mnist.{md,csv} and paper/figures/mnist_<task>.png
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from invdp.datasets import load_mnist, mnist_mask  # noqa: E402
from invdp.methods import DPS, PiGDM, Projection, Unguided  # noqa: E402
from invdp.nets.classifier_mnist import MNISTClassifier  # noqa: E402
from invdp.nets.unet_mnist import FlatImageModel, SmallUNet  # noqa: E402
from invdp.operators import Mask  # noqa: E402
from invdp.priors import LearnedPrior  # noqa: E402
from invdp.sampler import sample  # noqa: E402
from invdp.utils import (ROOT, combined_hash, file_hash, generator, git_commit, load_config, results_dir,  # noqa: E402
                         save_json, source_hash, sync)

BACKPROP = {"dps": True, "pigdm": True, "projection": False, "unguided": False}


def load_prior(path, device):
    ck = torch.load(ROOT / path, map_location=device)
    net = SmallUNet(**ck["model"])
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval().requires_grad_(False)
    return LearnedPrior(FlatImageModel(net), dim=784, prediction=ck["prediction"], device=device)


def load_classifier(path, device):
    clf = MNISTClassifier()
    clf.load_state_dict(torch.load(ROOT / path, map_location=device))
    return clf.to(device).eval().requires_grad_(False)


def make_method(name, sigma_y, zeta=None):
    if name == "dps":
        return DPS(zeta)
    if name == "pigdm":
        return PiGDM(sigma_y)
    return {"unguided": Unguided, "projection": Projection}[name]()


def run_batched(prior, op, y, method, n_steps, batch, seed):
    """Sample one posterior draw per row of y, in chunks; returns samples and seconds per sample."""
    gen, outs = generator(seed), []
    sync(prior.device)
    t0 = time.time()
    for i in range(0, len(y), batch):
        outs.append(sample(prior, op, y[i:i + batch], method, len(y[i:i + batch]), n_steps, gen))
    sync(prior.device)
    return torch.cat(outs), (time.time() - t0) / len(y)


def psnr01(a, b):
    """PSNR in dB with images mapped from [-1, 1] to [0, 1]; a, b: (n, 784)."""
    mse = (((a - b) / 2) ** 2).mean(-1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def evaluate(x, x_gt, y, labels, op, sigma_y, k, unobserved, clf):
    """x: (n*k, 784) samples, k per image (image-major); x_gt: (n, 784); y: (n*k, m)."""
    n = len(x_gt)
    xs = x.reshape(n, k, -1)
    gt_rep = x_gt.repeat_interleave(k, 0)
    res = ((y - op(x)) ** 2).sum(-1) / (y.shape[-1] * sigma_y ** 2)
    with torch.no_grad():
        pred = torch.cat([clf(b.reshape(-1, 1, 28, 28)).argmax(-1) for b in x.split(2000)])
    return {
        "psnr_sample": float(psnr01(x, gt_rep).mean()),
        "psnr_mean": float(psnr01(xs.mean(1), x_gt).mean()),
        "diversity": float((xs[..., unobserved].std(1) / 2).mean()),  # per-pixel std in [0, 1] units
        "residual_norm": float(res.mean()),
        "class_acc": float(pred.eq(labels.repeat_interleave(k)).float().mean()),
    }


def summarize(cfg, inputs_hash):
    exp, base = cfg["experiment"], ROOT / "results" / cfg["experiment"]
    keys = ["psnr_sample", "psnr_mean", "diversity", "residual_norm", "class_acc", "sec_per_sample"]
    lines, rows, notes = [], [], []
    for task in cfg["tasks"]:
        tune = json.loads((base / task["name"] / "dps_tuning.json").read_text())
        if tune["inputs_hash"] != inputs_hash:
            sys.exit(f"{task['name']}: DPS tuning was produced from other inputs; rerun scripts/run_mnist.py")
        lines += [f"### {task['name']} (sigma_y = {task['sigma_y']}, DPS zeta = {tune['chosen']:g})", "",
                  "| method | seeds | " + " | ".join(keys) + " | backprop |", "|" + "---|" * (len(keys) + 3)]
        for name in cfg["methods"]:
            runs = []
            for seed in cfg["seeds"]:
                f = base / task["name"] / name / f"seed_{seed}" / "metrics.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    if r.get("inputs_hash") == inputs_hash:
                        runs.append(r)
                    else:
                        notes.append(f"{task['name']}/{name} seed {seed}: stale (other config or checkpoints)")
                else:
                    notes.append(f"{task['name']}/{name} seed {seed}: missing")
            if not runs:
                continue
            ms = {k: (statistics.fmean(r[k] for r in runs), statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0)
                  for k in keys}
            rows.append({"task": task["name"], "method": name, "n_seeds": len(runs), **ms})
            lines.append(f"| {name} | {len(runs)} | " + " | ".join(
                f"{m:.4f} ± {s:.4f}" if k in ("diversity", "sec_per_sample") else f"{m:.3f} ± {s:.3f}"
                for k, (m, s) in ms.items()) + f" | {'yes' if BACKPROP[name] else 'no'} |")
        lines += ["", "DPS tuning (mean sample PSNR on tuning images): " +
                  ", ".join(f"zeta={z}: {p:.2f}" for z, p in tune["psnr"].items()), ""]
    lines += [f"WARNING: {n}" for n in notes]
    out = ROOT / "results" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{exp}.md").write_text("\n".join(lines) + "\n")
    with open(out / f"{exp}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "method", "n_seeds"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])
        for r in rows:
            w.writerow([r["task"], r["method"], r["n_seeds"]] + [f"{v:.5f}" for k in keys for v in r[k]])
    print("\n".join(lines))


def figure(task, x_gt, y_img, samples, out):
    import torchvision

    rows = [x_gt, y_img] + [samples[m] for m in samples]
    grid = torch.cat([r.reshape(-1, 1, 28, 28) for r in rows])
    torchvision.utils.save_image((grid.clamp(-1, 1) + 1) / 2, out, nrow=len(x_gt), padding=2, pad_value=1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg, dev = load_config(args.config), torch.device(args.device)
    tc, te = cfg["tune"], cfg["test"]
    for part in (tc, te):  # explicit, in-range slices so the overlap check below means what it says
        if part["first"] < 0 or part["count"] < 1 or part["first"] + part["count"] > 10_000:
            sys.exit(f"image range {part} must lie inside the 10,000 MNIST test images")
    if not (tc["first"] + tc["count"] <= te["first"] or te["first"] + te["count"] <= tc["first"]):
        sys.exit("tuning and test image ranges overlap; make them disjoint")
    if te["samples_per_image"] < 2:
        sys.exit("test.samples_per_image must be at least 2 (diversity is a spread across draws)")
    stamp = {"config": args.config, "config_hash": file_hash(args.config), "source_hash": source_hash(),
             "commit": git_commit(), "prior_hash": file_hash(ROOT / cfg["checkpoint"]),
             "classifier_hash": file_hash(ROOT / cfg["classifier"]),
             "inputs_hash": combined_hash(args.config, ROOT / cfg["checkpoint"], ROOT / cfg["classifier"])}
    prior, clf = load_prior(cfg["checkpoint"], dev), load_classifier(cfg["classifier"], dev)
    x_all, y_all = load_mnist(train=False, device=dev)
    x_all = x_all.reshape(len(x_all), -1)
    n_steps, batch = cfg["n_steps"], cfg["batch"]

    for task in cfg["tasks"]:
        keep = mnist_mask(task["mask"])
        op, sigma = Mask(784, keep), task["sigma_y"]
        unobserved = [i for i in range(784) if i not in set(keep)] or list(range(784))
        tdir = results_dir(cfg["experiment"], task["name"])

        # 1. DPS step size on the tuning images
        xg = x_all[tc["first"]:tc["first"] + tc["count"]]
        noise = torch.randn(xg.shape[0], len(keep), generator=generator(10_000 + tc["seed"])).to(dev)
        y_t = (op(xg) + sigma * noise).repeat_interleave(tc["samples_per_image"], 0)
        psnrs = {}
        for z in cfg["dps_zetas"]:
            xs, _ = run_batched(prior, op, y_t, DPS(z), n_steps, batch, tc["seed"])
            psnrs[f"{z:g}"] = float(psnr01(xs, xg.repeat_interleave(tc["samples_per_image"], 0)).nan_to_num(-1.0).mean())
            print(f"[{task['name']}] tune DPS zeta={z:g}: PSNR {psnrs[f'{z:g}']:.2f}", flush=True)
        chosen = float(max(psnrs, key=psnrs.get))
        save_json({"psnr": psnrs, "chosen": chosen, **stamp}, tdir / "dps_tuning.json")

        # 2. test images
        xg = x_all[te["first"]:te["first"] + te["count"]]
        lab = y_all[te["first"]:te["first"] + te["count"]]
        k, n_fig = te["samples_per_image"], min(8, te["count"])
        fig_samples, fig_y = {}, None
        for seed in cfg["seeds"]:
            noise = torch.randn(xg.shape[0], len(keep), generator=generator(20_000 + seed)).to(dev)
            y_img = op(xg) + sigma * noise
            if fig_y is None:
                fig_y = y_img[:n_fig]
            y_rep = y_img.repeat_interleave(k, 0)
            for name in cfg["methods"]:
                method = make_method(name, sigma, chosen)
                xs, sec = run_batched(prior, op, y_rep, method, n_steps, batch, seed)
                m = evaluate(xs, xg, y_rep, lab, op, sigma, k, unobserved, clf)
                m.update({"method": name, "seed": seed, "sec_per_sample": sec, "n_steps": n_steps,
                          "backward_passes_per_sample": n_steps if BACKPROP[name] else 0,
                          "zeta": chosen if name == "dps" else None, **stamp})
                save_json(m, results_dir(cfg["experiment"], task["name"], name, f"seed_{seed}") / "metrics.json")
                print(f"[{task['name']} {name} seed {seed}] PSNR {m['psnr_sample']:.2f} div {m['diversity']:.4f} "
                      f"res {m['residual_norm']:.2f} acc {m['class_acc']:.3f} ({sec * 1e3:.1f} ms/sample)", flush=True)
                if seed == cfg["seeds"][0]:
                    fig_samples[name] = xs.reshape(len(xg), k, -1)[:n_fig, 0]
        y_full = torch.full((n_fig, 784), -1.0, device=dev)  # unobserved pixels shown as black
        y_full[:, keep] = fig_y
        (ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
        figure(task["name"], xg[:n_fig], y_full, fig_samples, ROOT / "paper" / "figures" / f"mnist_{task['name']}.png")

    summarize(cfg, stamp["inputs_hash"])


if __name__ == "__main__":
    main()
