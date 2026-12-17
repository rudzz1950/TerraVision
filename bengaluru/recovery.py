"""Track low-texture cubemap faces and interpolate only bracketed road samples."""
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
    keep &= np.linalg.norm((back-p)[:, 0], axis=1) < .75
    a, b = p[keep, 0], q[keep, 0]
    x, y = np.rint(b).astype(int).T
    h, w = second.shape
    k = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h))
    k = k[masks[1][y[k], x[k]] > 0]
    if len(k) < 8:
        return np.empty((0, 4))
    # A homography is appropriate for pavement and approximately planar facades.
    H, inliers = cv2.findHomography(a[k], b[k], cv2.RANSAC, 1.5)
    if H is None or inliers.sum() < max(8, len(k)*.4):
        return np.empty((0, 4))
    k = k[inliers.ravel() > 0]
    if np.ptp(a[k], axis=0).min() < 15:
        return np.empty((0, 4))
    return np.column_stack((a[k], b[k]))


def road_spans(height, support, blocked, cell, max_gap, max_slope):
    """Linear interpolation between observed road edges with no obstacle crossing."""
    if cell <= 0 or max_gap < 0:
        raise ValueError("Invalid grid spacing or gap")
    out = np.full(height.shape, np.nan)
    limit = int(np.floor(max_gap / cell + 1e-6))
    for z, seen, veto, dest in ((height, support, blocked, out),
                                (height.T, support.T, blocked.T, out.T)):
        for i in range(len(z)):
            valid = seen[i] & ~veto[i] & np.isfinite(z[i])
            ids = np.flatnonzero(valid)
            for lo, hi in zip(ids[:-1], ids[1:]):
                if hi - lo < 2 or hi - lo - 1 > limit:
                    continue
                gap = slice(lo+1, hi)
                if veto[i, gap].any() or np.isfinite(z[i, gap]).any():
                    continue
                rise = z[i, hi] - z[i, lo]
                if abs(rise) > np.tan(np.radians(max_slope))*cell*(hi-lo):
                    continue
                line = np.linspace(z[i, lo], z[i, hi], hi-lo+1)[1:-1]
                old = dest[i, gap]
                dest[i, gap] = np.where(np.isnan(old), line,
                                        np.where(abs(old-line) < .08, (old+line)/2, np.nan))
    return out
