# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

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


def fuse(
    model: Path,
    *,
    use_neural: bool = False,
    checkpoint: Path | None = None,
    image_size: int = 308,
    min_support: int = 1,
):
    from .reconstruction.fusion import fuse_multiview_depth

    if use_neural:
        from .reconstruction.neural_depth import estimate_depths_for_model

        nd = estimate_depths_for_model(model, checkpoint=checkpoint, image_size=image_size)
        print("Neural depth aligned:", nd["alignment"], flush=True)
        summary = fuse_multiview_depth(model, min_support=min_support)
    else:
        summary = fuse_multiview_depth(
            model,
            depth_rel_tol=0.03,
            min_support=min_support,
            conf_percentile=0.0,
            far_percentile=99.0,
        )
    print("Multi-view depth fused:", summary, flush=True)
    return summary


def reconstruct(
    source,
    output,
    *,
    video,
    steps,
    limit,
    size,
    baseline,
    seconds=10,
    fps=2,
    depth_source="plane_sweep",
    fuse_depth=False,
    depth_checkpoint=None,
    depth_size=308,
):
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
    register(
        frames,
        model,
        baseline,
        size,
        depth_source=depth_source,
        fuse=fuse_depth,
        depth_checkpoint=depth_checkpoint,
        depth_size=depth_size,
    )
    if steps:
        fit(model, steps, limit)
    return model
