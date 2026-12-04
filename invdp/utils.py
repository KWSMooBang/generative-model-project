from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(int(seed))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
        return (out.stdout.strip() or "no-commit") + ("-dirty" if dirty.strip() else "")
    except OSError:
        return "unknown"


def file_hash(path: str | Path) -> str:
    """Short content hash of a file (identifies the exact config a run used)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def combined_hash(*paths) -> str:
    """One short hash over several input files (missing files count as 'missing')."""
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        h.update(str(p.name).encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:12]


def sync(device) -> None:
    """Wait for queued work on a CUDA device before reading a timer (no-op on CPU)."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def source_hash() -> str:
    """Short content hash of the invdp package (identifies the code a run used, even uncommitted)."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "invdp").rglob("*.py")):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def results_dir(experiment: str, *parts) -> Path:
    path = ROOT / "results" / experiment
    for p in parts:
        path = path / str(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
