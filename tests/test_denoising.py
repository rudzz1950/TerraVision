# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import unittest

import numpy as np

from drone3d.denoising.geometry import candidates, filter_views, project, statistical, unproject
from drone3d.denoising.pose import refine


class Tests(unittest.TestCase):
    def setUp(self):
        self.k = np.tile(np.array([[8.0, 0, 4], [0, 8, 4], [0, 0, 1]]), (3, 1, 1))
        self.e = np.tile(np.eye(4)[:3], (3, 1, 1))
        self.e[:, 0, 3] = [0, 0.25, -0.25]
        self.d = np.full((3, 9, 9), 2.0)
        self.c = np.full_like(self.d, 2.0)
        self.im = np.zeros((3, 9, 9, 3), dtype=np.uint8)
        self.m = np.ones_like(self.d, bool)

    def test_round_trip(self):
        xy = np.array([[1.0, 1.0], [4.0, 5.0]])
        points = unproject(xy, np.array([1.5, 2.0]), self.e[1], self.k[1])
        uv, z = project(points, self.e[1], self.k[1])
        np.testing.assert_allclose(xy, uv)
        np.testing.assert_allclose(z, [1.5, 2.0])

    def test_occlusion(self):
        self.d[1, 4, 5] = 10
        self.c[0, 2, 2] = 1.0
        batch = next(candidates(self.im, self.d, self.c, self.e, self.k, self.m, [0, 1, 2]))
        strict = filter_views(batch, support=2)[0].reshape(9, 9)
        relaxed = filter_views(batch, support=1)[0].reshape(9, 9)
        self.assertTrue(strict[3, 3])
        self.assertFalse(strict[4, 4])
        self.assertTrue(relaxed[4, 4])
        self.assertFalse(relaxed[2, 2])

    def test_outlier(self):
        a = np.random.default_rng(42).normal(0, 0.01, (101, 3))
        a[-1] = 100
        self.assertNotIn(100, statistical(a))

    def test_no_features(self):
        _, usable, _ = refine(self.im, self.d, self.e, self.k, ["a", "b", "c"], self.m)
        self.assertEqual(usable, [0])


if __name__ == "__main__":
    unittest.main()
