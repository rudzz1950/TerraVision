# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Recover removed surfaces from agreeing observations and label residual image fill."""

import json
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np

from .projection import project


def recover(model, masks, output, labels=None, captures=None):
    """Use masks and optional class IDs stacked in poses.json order."""
    views = json.loads((model / "poses.json").read_text())["views"]
    if not views:
        raise ValueError("No views")
    K = np.asarray(views[0]["K"])
    if not all(np.allclose(K, v["K"]) for v in views):
        raise ValueError("Expected shared intrinsics")
    M = np.array([v["world_to_camera"] for v in views])
    rgb = np.stack([cv2.imread(str(model / "scene" / "images" / v["name"])) for v in views])
    depth = np.stack([np.load(model / "depth" / (v["name"] + ".npy")) for v in views])
    missing = np.load(masks).astype(bool)
    classes = np.load(labels) if labels else np.zeros_like(depth, dtype=np.uint8)
    if missing.shape != depth.shape or classes.shape != depth.shape or rgb.shape[:3] != depth.shape:
        raise ValueError("Masks and labels must match registered image stack (N,H,W)")
    scene = SimpleNamespace(views=views, M=M, K=K, rgb=rgb, labels=classes)
    h, w = depth.shape[1:]
    y, x = np.indices((h, w))
    rays = np.stack([x, y, np.ones_like(x)], axis=2) @ np.linalg.inv(K).T

    @lru_cache(None)
    def samples(j):
        use = ~missing[j] & np.isfinite(depth[j]) & (depth[j] > 0)
        xyz = (rays[use] * depth[j][use, None] - M[j, :, 3]) @ M[j, :, :3]
        return xyz.astype("f"), np.flatnonzero(use)

    output.mkdir(parents=True, exist_ok=False)
    counts = np.zeros(4, dtype=int)
    for i, mask in enumerate(missing):
        donor, partner, z = project(i, mask, scene, samples, captures, minimum=0.0)
        recovered = donor >= 0
        result = rgb[i].copy()
        result[mask] = 0
        result[recovered] = rgb.reshape(-1, 3)[donor[recovered]]
        unknown = mask & ~recovered
        source = np.where(recovered, 2, 1).astype("u1")
        if unknown.all():
            source[:] = 0
        elif unknown.any():
            result = cv2.inpaint(result, unknown.astype("u1"), 3, cv2.INPAINT_NS)
            source[unknown] = 3
        counts += np.bincount(source.ravel(), minlength=4)
        if not cv2.imwrite(str(output / f"{i:05}.png"), result):
            raise IOError(output)
        np.savez_compressed(
            output / f"{i:05}.npz",
            source=source,
            primary=donor,
            support=partner,
            depth=np.where(mask, z, depth[i]),
        )
    return dict(zip(["unknown", "observed", "reprojected", "inpainted"], counts.tolist()))
