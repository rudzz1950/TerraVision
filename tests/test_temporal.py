# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import numpy as np

from drone3d.gaussians.temporal import GuidedPair, depth_weights


def test_depth_support(tmp_path):
    (tmp_path / "depth").mkdir()
    views = []
    for i in range(3):
        views.append(dict(name=str(i), K=np.eye(3), world_to_camera=np.eye(4)[:3]))
        np.save(tmp_path / "depth" / f"{i}.npy", np.array([[10.0, 0.0, np.nan]]))
    points = np.array([[0, 0, 5], [0, 0, 10], [0, 0, 12], [5, 0, 5], [10, 0, 5], [0, 0, -1]])
    np.testing.assert_allclose(depth_weights(tmp_path, views, points), [0.2, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(depth_weights(tmp_path, views[:2], points), 1)


def test_stable_guidance():
    frame = np.full((64, 96, 3), 120, np.uint8)
    pair = GuidedPair(frame, frame)
    out = pair.blend(np.zeros_like(frame), 0.5)
    assert out.dtype == np.uint8
    assert 100 <= out[30, 40, 0] <= 103
    for confidence in pair.conf:
        confidence.fill(0)
    assert not pair.blend(np.zeros_like(frame), 0.5).any()
