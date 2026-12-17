# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Track low-texture cubemap faces."""

import cv2
import numpy as np


def flow_tracks(first, second, valid_a, valid_b):
    """Reject tracks crossing masks, inconsistent reverse flow and geometric outliers."""
    kernel = np.ones((13, 13), np.uint8)
    masks = [cv2.erode(m.astype(np.uint8), kernel) for m in (valid_a, valid_b)]
    images = [cv2.createCLAHE(2.0, (8, 8)).apply(a) for a in (first, second)]
    p = cv2.goodFeaturesToTrack(images[0], 600, 0.004, 7, mask=masks[0])
    if p is None or len(p) < 8:
        return np.empty((0, 4))
    args = dict(winSize=(21, 21), maxLevel=4, minEigThreshold=1e-4)
    q, ok, err = cv2.calcOpticalFlowPyrLK(*images, p, None, **args)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(*images[::-1], q, None, **args)
    keep = (ok & rev).ravel().astype(bool) & (err.ravel() < 25)
    keep &= np.linalg.norm((back - p)[:, 0], axis=1) < 0.75
    a, b = p[keep, 0], q[keep, 0]
    x, y = np.rint(b).astype(int).T
    h, w = second.shape
    k = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    k = k[masks[1][y[k], x[k]] > 0]
    if len(k) < 8:
        return np.empty((0, 4))
    # A homography is appropriate for pavement and approximately planar facades.
    H, inliers = cv2.findHomography(a[k], b[k], cv2.RANSAC, 1.5)
    if H is None or inliers.sum() < max(8, len(k) * 0.4):
        return np.empty((0, 4))
    k = k[inliers.ravel() > 0]
    if np.ptp(a[k], axis=0).min() < 15:
        return np.empty((0, 4))
    return np.column_stack((a[k], b[k]))
