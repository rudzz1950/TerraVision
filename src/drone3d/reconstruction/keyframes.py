# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Select RGB keyframes by distance along a time-synchronised GPS track."""

import numpy as np


def select(track, spacing=0.8):
    if spacing <= 0:
        raise ValueError("Spacing must be positive")
    t, lon, lat = track.T
    if len(t) < 2 or not np.isfinite(track).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid time series")
    if np.max(np.diff(t)) > 2:
        raise ValueError("Split the track at GPS gaps longer than 2 seconds")
    xy = np.c_[lon - lon[0], lat - lat[0]] * [111320 * np.cos(np.radians(lat.mean())), 110574]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return np.interp(np.arange(0, distance[-1], spacing), distance, t)
