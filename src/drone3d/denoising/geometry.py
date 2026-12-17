# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np
from scipy.spatial import cKDTree

from .. import backend


def project(points, pose, K):
    q = (points @ pose[:, :3].T + pose[:, 3]) @ K.T
    return q[:, :2] / np.maximum(q[:, 2:], 1e-9), q[:, 2]


def unproject(uv, z, pose, K):
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    return (rays * z[:, None] - pose[:, 3]) @ pose[:, :3]


def candidates(im, D, C, E, K, masks, usable):
    h, w = D.shape[1:]
    for i in usable:
        y, x = np.where(masks[i])
        if len(x) == 0:
            continue
        uv = np.column_stack((x, y))
        pts = unproject(uv, D[i, y, x], E[i], K[i])
        err = np.full((len(x), len(usable)), np.inf)
        cycle = err.copy()
        for k, j in enumerate(usable):
            if i == j:
                continue
            xy, z = project(pts, E[j], K[j])
            u, v = np.rint(xy).astype(np.int64).T
            m = np.flatnonzero((u >= 0) & (v >= 0) & (u < w) & (v < h) & (z > 0))
            m = m[masks[j, v[m], u[m]]]
            zj = D[j, v[m], u[m]]
            err[m, k] = abs(zj / z[m] - 1)
            back = unproject(xy[m], zj, E[j], K[j])
            reproj, _ = project(back, E[i], K[i])
            cycle[m, k] = np.linalg.norm(reproj - uv[m], axis=1)
        yield i, np.c_[pts, im[i, y, x], D[i, y, x] / K[i, 0, 0]], C[i, y, x], err, cycle


def filter_views(batch, percentile=10, rel=0.03, px=3.0, support=1):
    i, a, c, err, cycle = batch
    threshold = max(1.05, np.percentile(c, percentile))
    if backend.cpu is None:
        votes = ((err <= rel) & (cycle <= px)).sum(1)
    else:
        votes = backend.cpu.support(err, cycle, rel, px)
    keep = (c >= threshold) & (votes >= support)
    return keep, dict(
        camera=i,
        threshold=float(threshold),
        input=len(a),
        retained=int(keep.sum()),
        two_other_views=int((keep & (votes >= 2)).sum()),
    )


def statistical(a):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a[:, :3]))
    _, indices = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return np.asarray(indices, dtype=int)


def diagnostics(a, E, K, shape):
    dist = cKDTree(a[:, :3]).query(a[:, :3], k=7)[0][:, -1] / a[:, 6]
    uv, z = project(a[:, :3], E[0], K[0])
    u, v = np.rint(uv).astype(int).T
    valid = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0]) & (z > 0)
    return dict(
        points=len(a),
        isolated_pct=float(100 * np.mean(dist > 4)),
        sixth_neighbor_p95=float(np.percentile(dist, 95)),
        occupied_reference_pixels=int(len(np.unique(v[valid] * shape[1] + u[valid]))),
    )
