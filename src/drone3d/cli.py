# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""TerraVision command line. Imports of GPU and simulation libraries stay local to each operation."""

import argparse
from pathlib import Path


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser():
    app = argparse.ArgumentParser(
        prog="terravision", description="TerraVision | Reconstruct and inspect a 3D survey."
    )
    commands = app.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("video", "Sample a video and reconstruct it"),
        ("photos", "Register an image folder"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument("source", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--size", type=positive, default=384, help="Maximum undistorted dimension")
        p.add_argument("--steps", type=int, default=200, help="Set to zero to skip fitting")
        p.add_argument("--limit", type=positive, default=40000)
        p.add_argument("--baseline", nargs=3, metavar=("FIRST", "SECOND", "METRES"))
        p.add_argument(
            "--depth-source",
            choices=("plane_sweep", "neural"),
            default="plane_sweep",
            help="Dense depth estimator (plane_sweep or neural with multi-view fusion)",
        )
        p.add_argument(
            "--fuse-depth",
            action="store_true",
            help="Run multi-view depth fusion and 3D voxel collapse before Gaussian init",
        )
        p.add_argument("--depth-checkpoint", type=Path, help="Path to local depth model checkpoint")
        p.add_argument(
            "--depth-size", type=positive, default=308, help="Neural depth inference resolution"
        )
        if name == "video":
            p.add_argument("--seconds", type=float, default=10)
            p.add_argument("--fps", type=float, default=2, help="Sampled keyframes per second")
    for name, help_text in [
        ("fuse", "Run multi-view depth fusion before Gaussian init"),
        ("fit", "Fit isotropic splats"),
        ("surface", "Build a height grid and mesh"),
        (
            "refine",
            "Optimize antialiased anisotropic Gaussians with depth regularization on CUDA",
        ),
        ("render", "Render an interpolated path on Windows CUDA"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.add_argument("model", type=Path)
        if name == "fuse":
            p.add_argument(
                "--neural",
                action="store_true",
                help="Estimate streaming neural depths before multi-view fusion",
            )
            p.add_argument("--checkpoint", type=Path, help="Path to local depth model checkpoint")
            p.add_argument("--depth-size", type=positive, default=308)
            p.add_argument("--min-support", type=positive, default=1)
        if name == "surface":
            p.add_argument("--cell", type=float)
            p.add_argument("--usd", action="store_true")
        if name in ("fit", "refine"):
            p.add_argument("--steps", type=positive, default=200)
        if name == "fit":
            p.add_argument("--limit", type=positive, default=40000)
        if name in ("refine", "render"):
            p.add_argument("output", type=Path)
        if name == "refine":
            p.add_argument(
                "--detail",
                action="store_true",
                help="Track edges across ordered video frames and seed distant appearance",
            )
            p.add_argument(
                "--no-antialias",
                action="store_true",
                help="Disable 3D Nyquist smoothing and 2D screen-space antialiasing",
            )
            p.add_argument(
                "--depth-weight",
                type=float,
                default=0.08,
                help="Inverse-depth regularization weight against fused depth maps (0 to disable)",
            )
            p.add_argument(
                "--no-prune",
                action="store_true",
                help="Disable transparent and depth-conflict floater pruning during refinement",
            )
        if name == "render":
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--fps", type=positive, default=30)
            p.add_argument("--sample-rate", type=float, default=2)
            p.add_argument(
                "--guided",
                action="store_true",
                help="Blend tracked source frames into the rendered capture path",
            )
            p.add_argument("--smooth", action="store_true")
            p.add_argument(
                "--clean",
                action="store_true",
                help="Suppress depth conflicts and apply edge-aware spatial and temporal filtering",
            )
            p.add_argument(
                "--no-antialias",
                action="store_true",
                help="Disable 3D and 2D antialiasing at render time",
            )
    p = commands.add_parser("verify", help="Validate a Gaussian PLY file")
    p.add_argument("checkpoint", type=Path)
    p = commands.add_parser("denoise", help="Clean a multi-view RGB-D sequence")
    p.add_argument("sequence", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--masks", type=Path)
    p.add_argument("--steps", type=positive, default=80)
    p = commands.add_parser("recover", help="Recover masked backgrounds from registered views")
    p.add_argument("model", type=Path)
    p.add_argument("masks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--captures", type=positive, help="Distinct timestamps in a face-major rig")
    p = commands.add_parser("map", help="Process a prepared semantic mapping stage")
    p.add_argument("stage", type=Path)
    p.add_argument("--from", dest="start", default="labels")
    p.add_argument("--to", dest="end", default="clearance")
    p.add_argument("--dry-run", action="store_true")
    return app


def main(argv=None):
    app = parser()
    a = app.parse_args(argv)
    try:
        if a.command in ("video", "photos"):
            from .pipeline import reconstruct

            if a.steps < 0 or a.limit < 5:
                app.error("Use nonnegative steps and at least five splats")
            if a.baseline and not float(a.baseline[2]) > 0:
                app.error("The baseline distance must be positive")
            reconstruct(
                a.source,
                a.output,
                video=a.command == "video",
                steps=a.steps,
                limit=a.limit,
                baseline=a.baseline,
                size=a.size,
                seconds=getattr(a, "seconds", 10),
                fps=getattr(a, "fps", 2),
                depth_source=a.depth_source,
                fuse_depth=a.fuse_depth,
                depth_checkpoint=a.depth_checkpoint,
                depth_size=a.depth_size,
            )
        elif a.command == "fuse":
            from .pipeline import fuse

            fuse(
                a.model,
                use_neural=a.neural,
                checkpoint=a.checkpoint,
                image_size=a.depth_size,
                min_support=a.min_support,
            )
        elif a.command == "fit":
            from .pipeline import fit

            fit(a.model, a.steps, a.limit)
        elif a.command == "surface":
            from .mapping.surface import build

            build(a.model, a.cell, a.usd)
        elif a.command == "verify":
            from .gaussians.ply import load

            print(f"Verified {len(load(a.checkpoint))} Gaussian centers")
        elif a.command == "refine":
            from .gaussians.ellipsoids import refine

            refine(
                a.model,
                a.output,
                a.steps,
                detail=a.detail,
                antialias=not a.no_antialias,
                depth_weight=a.depth_weight,
                prune=not a.no_prune,
            )
        elif a.command == "render":
            from .gaussians.playback import render_path

            count = render_path(
                a.model,
                a.checkpoint or a.model / "splats.ply",
                a.output,
                a.fps,
                a.sample_rate,
                a.smooth,
                a.clean,
                a.guided,
                antialias=not a.no_antialias,
            )
            print(f"Rendered {count} frames")
        elif a.command == "denoise":
            from .denoising.pipeline import run

            run(a.sequence, a.output, a.steps, a.masks)
        elif a.command == "recover":
            from .multiview.completion import recover

            print(recover(a.model, a.masks, a.output, a.labels, a.captures))
        elif a.command == "map":
            from .mapping.pipeline import run

            run(a.stage, a.start, a.end, a.dry_run)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        app.error(str(exc))
