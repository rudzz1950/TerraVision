# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import json

import cv2
import numpy as np
import trimesh


def build(out, cell=None, usd=False):
    cloud = trimesh.load(str(out / "dense.ply"), process=False)
    xyz = np.asarray(cloud.vertices)
    origin = xyz[:, :2].min(0)
    if cell is None:
        cell = np.ptp(xyz[:, :2], axis=0).max() / 400
    if cell <= 0 or np.prod(np.ptp(xyz[:, :2], axis=0) / cell + 1) > 4e6:
        raise ValueError("Choose a larger positive cell size")
    x, y = np.floor((xyz[:, :2] - origin) / cell).astype(int).T
    shape = (y.max() + 1, x.max() + 1)
    ids = y * shape[1] + x
    order = np.lexsort((xyz[:, 2], ids))
    keys, start, count = np.unique(ids[order], return_index=True, return_counts=True)
    idx = order[start + count // 2]
    height = np.full(shape, np.nan, dtype="f")
    height.flat[keys] = xyz[idx, 2]
    units = json.loads((out / "poses.json").read_text())["units"]
    np.savez_compressed(out / "surface.npz", height=height, origin=origin, cell=cell, units=units)
    color = np.zeros((*shape, 4), dtype="uint8")
    color[y[idx], x[idx]] = cloud.colors[idx][:, [2, 1, 0, 3]]
    cv2.imwrite(str(out / "overhead.png"), color[::-1])
    grid = np.full(shape, -1, int)
    grid.flat[keys] = np.arange(len(idx))
    a, b, c, d = [v.ravel() for v in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])]
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    faces = faces[(faces >= 0).all(1)]
    faces = faces[np.ptp(xyz[idx, 2][faces], axis=1) < 3 * cell]
    if not len(faces):
        raise ValueError("No connected cells. Increase --cell.")
    verts = np.column_stack(
        (origin + cell * (np.column_stack((x[idx], y[idx])) + 0.5), xyz[idx, 2])
    )
    mesh = trimesh.Trimesh(verts, faces, vertex_colors=cloud.colors[idx], process=False)
    mesh.export(str(out / "surface.glb"))
    print(
        "Triangles:", len(faces), "height percentiles:", np.percentile(verts[:, 2], [10, 90]), units
    )
    if not usd:
        return
    from .usd import export

    export(out, mesh, units)
