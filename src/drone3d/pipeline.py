"""Orchestration for a single camera survey. Algorithms live in the domain packages."""

import json
from pathlib import Path


def fit(model: Path, steps: int, limit: int):
    from .gaussians.isotropic import train
    from .gaussians.ply import load

    views = json.loads((model / "poses.json").read_text())["views"]
    train(model, steps, limit=limit, previews=range(len(views)), enhanced=True)
    count = len(load(model / "splats.ply"))
    print(f"Verified {count} splats from {len(views)} registered views")


def reconstruct(source, output, *, video, steps, limit, size, baseline, seconds=10, fps=2):
    from .reconstruction.photogrammetry import reconstruct as register
    from .reconstruction.video import extract

    if output.exists():
        raise FileExistsError(f"Use a fresh output directory instead of {output}")
    if not source.exists():
        raise FileNotFoundError(source)
    if video:
        frames = output / "frames"
        extract(source, frames, seconds, fps)
    else:
        frames = source
    model = output / "model"
    register(frames, model, baseline, size)
    if steps:
        fit(model, steps, limit)
    return model
