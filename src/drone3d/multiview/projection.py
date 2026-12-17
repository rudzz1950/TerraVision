# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np

from .. import backend


def project(i, mask, scene, samples, times=None, minimum=0.15):
    """Return two agreeing observed donor indices and projected depth per occluded pixel."""
    if times is None:
        times = len(scene.views)
    if times < 1 or len(scene.views) % times:
        raise ValueError("Views must be grouped by face, then capture time")
    H, W = mask.shape
    # One z-buffer per capture, so overlapping panorama faces never double vote.
    depth = np.full((times, H * W), np.inf, "f")
    origin = np.full(depth.shape, -1, "i")
    R = scene.M[i, :, :3].astype("f")
    t = scene.M[i, :, 3].astype("f")
    for j in range(len(scene.views)):
        time = j % times
        if time == i % times:
            continue
        pts, pixel = samples(j)
        q = (pts @ R.T + t) @ scene.K.astype("f").T
        if backend.cpu is not None:
            backend.cpu.raster(
                q, pixel, mask, depth[time].reshape(H, W), origin[time].reshape(H, W), j * H * W
            )
            continue
        z = q[:, 2]
        keep = np.flatnonzero(
            (z > 0.1) & (q[:, 0] >= 0) & (q[:, 0] < W * z) & (q[:, 1] >= 0) & (q[:, 1] < H * z)
        )
        if not len(keep):
            continue
        uv = q[keep, :2] / z[keep, None]
        # A projected pixel covers nearby subpixel locations. Never grow through a depth edge.
        xy = uv.astype("i")
        for offset in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = (xy + np.array(offset, "i")).T
            k = np.flatnonzero(
                (x < W) & (y < H) & ((x - uv[:, 0]) ** 2 + (y - uv[:, 1]) ** 2 < 1.01)
            )
            k = k[mask[y[k], x[k]]]
            ix = y[k] * W + x[k]
            src = keep[k]
            np.minimum.at(depth[time], ix, z[src])
            win = z[src] == depth[time, ix]
            origin[time, ix[win]] = j * H * W + pixel[src[win]]
    ids = np.flatnonzero((origin >= 0).sum(0) >= 2)
    d = depth[:, ids]
    o = origin[:, ids]
    colors = scene.rgb.reshape(-1, 3)[o].astype("i2")
    labels = scene.labels.ravel()[o]
    score = np.zeros(len(ids), "i")
    donor = np.full(H * W, -1, "i")
    partner = donor.copy()
    result = np.zeros(H * W, "f")
    for a in range(times):
        k = np.flatnonzero(o[a] >= 0)
        if not len(k):
            continue
        diff = abs(d[:, k] - d[a, k])
        agree = (diff < np.maximum(minimum, 0.06 * d[a, k])) & (labels[:, k] == labels[a, k])
        agree &= np.max(abs(colors[:, k] - colors[a, k]), axis=2) <= 45
        agree[a] = False
        votes = agree.sum(0)
        use = (votes > 0) & (
            (votes > score[k]) | ((votes == score[k]) & (d[a, k] < result[ids[k]]))
        )
        w = k[use]
        ix = ids[w]
        score[w] = votes[use]
        donor[ix] = o[a, w]
        partner[ix] = o[agree[:, use].argmax(0), w]
        result[ix] = d[a, w]
    return donor.reshape(H, W), partner.reshape(H, W), result.reshape(H, W)
