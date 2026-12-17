# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .gaussians import export, fit
from .geometry import candidates, diagnostics, filter_views, statistical
from .pose import refine


def run(src, out, steps=80, mask_file=None):
    if out.resolve() == src.resolve().parent:
        raise ValueError("Choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    with np.load(src) as data:
        im = np.clip(data["images"].transpose(0, 2, 3, 1) * 255, 0, 255).astype("uint8")
        D, C, E, K, paths = [
            data[k] for k in ["depth", "depth_conf", "extrinsic", "intrinsic", "paths"]
        ]
    D = D[..., 0]
    masks = np.load(mask_file).astype(bool) if mask_file else np.ones_like(D, dtype=bool)
    if masks.shape != D.shape:
        raise ValueError("Masks must have shape (N,H,W)")
    masks &= np.isfinite(C) & np.isfinite(D) & (D > 0)
    pose, views, checks = refine(im, D, E, K, paths, masks)
    if len(views) < 2:
        raise ValueError("Too few geometrically verified cameras")
    batches = list(candidates(im, D, C, pose, K, masks, views))

    def metrics(a):
        return diagnostics(a, pose, K, D.shape[1:])

    baseline = np.vstack([a[(c > 1.05) & (err.min(1) < 0.035)] for i, a, c, err, cycle in batches])
    if len(baseline) < 30:
        raise ValueError("No reliable overlap")
    report = dict(poses=checks, usable=views, baseline=metrics(baseline), presets={})
    print("Baseline", report["baseline"], flush=True)
    selected = None
    for name, settings in [
        ("strict", (10, 0.03, 3, 2)),
        ("balanced", (5, 0.03, 5, 1)),
        ("coverage", (2, 0.034, 7, 1)),
    ]:
        filters = [filter_views(batch, *settings) for batch in batches]
        a = np.vstack([batch[1][f[0]] for batch, f in zip(batches, filters)])
        info = dict(views=[f[1] for f in filters], points=len(a))
        report["presets"][name] = info
        if len(a) < 30:
            continue
        a = a[statistical(a)]
        if len(a) < 30:
            continue
        stats = metrics(a)
        info["after_statistical"] = stats
        print(name, stats, flush=True)
        if (
            selected is None
            or report["after_statistical"]["occupied_reference_pixels"]
            < 0.9 * report["baseline"]["occupied_reference_pixels"]
        ):
            selected = a
            report.update(chosen=name, after_statistical=stats)
    if selected is None:
        raise ValueError("All presets too sparse")
    a = selected
    rgb, radius, opacity, report["fit"] = fit(a, im, D, pose, K, masks, views, steps)
    tree = cKDTree(a[:, :3])
    dist = tree.query(a[:, :3], k=7)[0][:, -1] / a[:, 6]
    # Remove isolated low-support tails, and merge only almost-coincident splats.
    keep = (dist <= 4) & (opacity > -1.4)
    pairs = tree.query_pairs(float(np.max(a[:, 6])) * 0.24, output_type="ndarray")
    for i, j in pairs:
        if (
            keep[i]
            and keep[j]
            and np.linalg.norm(a[i, :3] - a[j, :3]) < 0.24 * min(a[i, 6], a[j, 6])
        ):
            keep[j if opacity[i] >= opacity[j] else i] = False
    if keep.sum() < 30:
        raise ValueError("Insufficient points after pruning")
    report["final"] = metrics(a[keep])
    report["pruned"] = int((~keep).sum())
    export(out / "Clean.ply", a[keep], rgb[keep], radius[keep], opacity[keep])
    export(
        out / "Baseline.ply",
        baseline,
        baseline[:, 3:6] / 255,
        0.72 * baseline[:, 6],
        np.full(len(baseline), 1.8),
    )
    np.savez_compressed(out / "cameras.npz", refined=pose, original=E, K=K, paths=paths)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["final"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--masks", type=Path)
    run(**{("mask_file" if k == "masks" else k): v for k, v in vars(p.parse_args()).items()})
