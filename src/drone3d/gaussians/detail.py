# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Appearance seeds for perspective sequences with sparse depth coverage."""

import cv2
import numpy as np


def triangulate(a, b, pa, pb):
    """Track textured points, rejecting inconsistent and nearly parallel rays."""
    pts = cv2.goodFeaturesToTrack(a, 6000, 0.001, 2, blockSize=3)
    if pts is None:
        return np.empty((0, 3)), np.empty((0, 2), int)
    # Long edges such as lane markings have few corners. Track those separately.
    edges = cv2.Canny(a, 25, 65)
    y, x = np.nonzero(edges)
    extra = np.column_stack((x, y))[:: max(2, len(x) // 3000 + 1)]
    pts = np.unique(np.vstack((pts[:, 0], extra)), axis=0).astype("f")[:, None, :]
    options = dict(winSize=(13, 13), maxLevel=3)
    dst, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **options)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None, **options)
    use = ((ok > 0) & (valid > 0) & (err < 18) & (np.linalg.norm(back - pts, axis=2) < 0.6)).ravel()
    x, y = pts[use, 0], dst[use, 0]
    if not len(x):
        return np.empty((0, 3)), np.empty((0, 2), int)
    homogeneous = cv2.triangulatePoints(pa, pb, x.T, y.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
        good = np.isfinite(xyz).all(1)
        for projection, observed in ((pa, x), (pb, y)):
            q = xyz @ projection[:, :3].T + projection[:, 3]
            good &= (q[:, 2] > 0) & (np.linalg.norm(q[:, :2] / q[:, 2:] - observed, axis=1) < 0.65)
    return xyz[good], x[good].astype(int)


def seed(model, views, data):
    views = sorted(views, key=lambda v: v["name"])
    if any("mask" in v for v in views):
        raise ValueError("Detail seeding requires unmasked views")
    m = np.array([v["world_to_camera"] for v in views])
    k = np.array([v["K"] for v in views])
    proj = k @ m
    centers = -(m[:, :, :3].transpose(0, 2, 1) @ m[:, :, 3:])
    span = np.linalg.norm(np.ptp(centers[:, :, 0], axis=0))
    if span < 1e-6:
        raise ValueError("Detail seeding needs translated cameras")
    # Limit coarse foreground splats that would obscure newly tracked details.
    data[:, 10:13] = np.minimum(data[:, 10:13], np.log(0.006 * span))
    batches = [data]

    def add(xyz, colors, radius, opacity):
        values = np.zeros((len(xyz), 17), np.float32)
        values[:, :3] = xyz
        values[:, 6:9] = (colors[:, ::-1] / 255 - 0.5) / 0.28209479
        values[:, 9] = opacity
        values[:, 10:13] = np.log(radius[:, None])
        values[:, 13] = 1
        batches.append(values)

    previous = None
    for i, view in enumerate(views):
        image = cv2.imread(str(model / "scene/images" / view["name"]))
        if image is None:
            raise FileNotFoundError(view["name"])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        f = k[i, 0, 0]
        if previous is not None and gray.shape != previous.shape:
            raise ValueError("Detail seeding requires equal image dimensions")
        if previous is not None:
            xyz, xy = triangulate(gray, previous, proj[i], proj[i - 1])
            z = xyz @ m[i, 2, :3] + m[i, 2, 3]
            good = (z > span * 0.02) & (z < 8 * span)
            x, y = xy[good].T
            add(xyz[good], image[y, x], z[good] / f * 0.95, -0.5)
        previous = gray
        # Distant appearance layer for untriangulated background, excluded from dense.ply.
        if i in (0, len(views) // 2, len(views) - 1):
            y, x = np.mgrid[0:h:4, 0:w:4].reshape(2, -1)
            rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k[i]).T
            far = span * 30
            add(
                centers[i, :, 0] + far * rays @ m[i, :, :3],
                image[y, x],
                np.full(len(x), far * 3 / f),
                0.5,
            )
    return np.vstack(batches)
