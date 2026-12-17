# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np


def road_spans(height, support, blocked, cell, max_gap, max_slope):
    """Linear interpolation between observed road edges with no obstacle crossing."""
    if cell <= 0 or max_gap < 0:
        raise ValueError("Invalid grid spacing or gap")
    out = np.full(height.shape, np.nan)
    limit = int(np.floor(max_gap / cell + 1e-6))
    for z, seen, veto, dest in (
        (height, support, blocked, out),
        (height.T, support.T, blocked.T, out.T),
    ):
        for i in range(len(z)):
            valid = seen[i] & ~veto[i] & np.isfinite(z[i])
            ids = np.flatnonzero(valid)
            for lo, hi in zip(ids[:-1], ids[1:]):
                if hi - lo < 2 or hi - lo - 1 > limit:
                    continue
                gap = slice(lo + 1, hi)
                if veto[i, gap].any() or np.isfinite(z[i, gap]).any():
                    continue
                rise = z[i, hi] - z[i, lo]
                if abs(rise) > np.tan(np.radians(max_slope)) * cell * (hi - lo):
                    continue
                line = np.linspace(z[i, lo], z[i, hi], hi - lo + 1)[1:-1]
                old = dest[i, gap]
                dest[i, gap] = np.where(
                    np.isnan(old), line, np.where(abs(old - line) < 0.08, (old + line) / 2, np.nan)
                )
    return out
