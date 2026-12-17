# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import cv2
import numpy as np
import pytest

from drone3d.gaussians.detail import seed, triangulate


def test_triangulate_translation():
    image = np.random.default_rng(7).integers(0, 256, (120, 160), dtype=np.uint8)
    other = cv2.warpAffine(image, np.float32([[1, 0, -4], [0, 1, 0]]), (160, 120))
    first = np.array([[100.0, 0, 80, 0], [0, 100, 60, 0], [0, 0, 1, 0]])
    second = first.copy()
    second[0, 3] = -20
    points, pixels = triangulate(image, other, first, second)
    assert len(points) == len(pixels) > 100
    assert np.median(points[:, 2]) == pytest.approx(5, abs=0.03)


def test_seed_background_without_texture(tmp_path):
    folder = tmp_path / "scene/images"
    folder.mkdir(parents=True)
    views = []
    for i in range(3):
        name = f"{i}.png"
        cv2.imwrite(str(folder / name), np.full((32, 48, 3), 120, np.uint8))
        pose = np.eye(4)[:3]
        pose[0, 3] = i
        views.append(dict(name=name, K=np.diag([40.0, 40.0, 1.0]), world_to_camera=pose))
    data = np.zeros((3, 17), np.float32)
    out = seed(tmp_path, views, data)
    assert out.shape == (3 + 3 * 8 * 12, 17)
    assert np.isfinite(out).all()
    assert np.all(out[3:, 2] == 60)
    with pytest.raises(ValueError, match="translated"):
        seed(tmp_path, views[:1], data)
    views[0]["mask"] = "mask.png"
    with pytest.raises(ValueError, match="unmasked"):
        seed(tmp_path, views, data)
