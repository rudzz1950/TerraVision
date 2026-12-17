# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter


def terrain(h, cell):
    valid = np.isfinite(h)
    fill = h[tuple(distance_transform_edt(~valid, return_indices=True, return_distances=False))]
    size = 2 * int(round(0.3 / cell)) + 1

    def mean(x):
        return cv2.blur(x, (size, size))

    smooth = cv2.GaussianBlur(fill, (5, 5), 0.9)
    dy, dx = np.gradient(smooth, cell)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], 2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    slope = np.degrees(np.arccos(normal[:, :, 2]))
    rough = np.sqrt(np.maximum(0, mean((fill - smooth) ** 2)))
    step = maximum_filter(fill, 3) - minimum_filter(fill, 3)
    relative = fill - minimum_filter(fill, 2 * int(1 / cell) + 1)
    for a in (normal, slope, rough, step, relative):
        a[~valid] = np.nan
    return normal, slope, rough, step, relative, mean(valid.astype("f"))


def classify(lite, s, vis, p, n, q):
    # 2D image segmentation is a weak cue on aerial farmland, with no crop-specific label.
    corroborated = (n >= 2) & (p >= 0.55) & (vis != 0)
    strong = (s >= 0.52) & (lite != 0)
    conflict = strong & corroborated & (lite != vis)
    fused = np.where(strong, lite, 0)
    fused[corroborated & ~strong] = vis[corroborated & ~strong]
    fused[conflict] = 0
    risk = ((lite == 6) & (s > 0.28)) | ((vis == 6) & (n >= 1) & (p > 0.38))
    fused[(q < 0.22) | conflict] = 0
    return fused.astype("uint8"), conflict, risk


def inflate(local, cell):
    # Robot circumscribed radius plus 5cm. Conservative at all yaw angles.
    radius = np.hypot(0.21 + 0.125, 0.265 + 0.045) + 0.05

    def near(mask):
        if not mask.any():
            return np.zeros_like(mask)
        return distance_transform_edt(~mask) * cell <= radius

    blocked = near(local == 2)
    unknown = near((local == 0) | (local == 3))
    border = np.ones_like(unknown)
    r = int(np.ceil(radius / cell))
    border[r:-r, r:-r] = False
    return np.where(local == 0, 0, np.where(blocked, 2, np.where(unknown | border, 3, 1))).astype(
        "uint8"
    )


def veto(a, key, pos, direction):
    # Evaluate the current center and 30cm ahead on footprint-expanded maps.
    xy = pos + np.linspace(0, 0.30, 5)[:, None] * direction / np.linalg.norm(direction)
    x, y = np.rint((xy - a["origin"]) / a["cell"]).astype(int).T
    grid = a[key]
    if np.any((x < 0) | (x >= grid.shape[1]) | (y < 0) | (y >= grid.shape[0])):
        return True
    return bool(np.any(grid[y, x] != 1))
