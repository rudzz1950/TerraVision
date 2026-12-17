# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import unittest

import numpy as np

from drone3d.mapping.terrain import classify, inflate, terrain, veto


class Tests(unittest.TestCase):
    def test_plane_and_gap(self):
        y, x = np.indices((41, 41))
        h = (0.01 * x).astype("f")
        h[0, 0] = np.nan
        normal, slope, rough, step, relative, support = terrain(h, 0.1)
        self.assertAlmostEqual(float(slope[20, 20]), np.degrees(np.arctan(0.1)), places=3)
        self.assertTrue(np.isnan(normal[0, 0]).all())
        self.assertTrue(np.isfinite(rough[1:, 1:]).all())

    def test_conflict(self):
        a = np.array([6, 1, 1, 2], dtype="uint8")
        x = np.ones(4)
        cls, conflict, risk = classify(
            a, x, np.array([1, 1, 0, 2]), x, x * 3, np.array([1, 1, 1, 0])
        )
        self.assertTrue(conflict[0] and risk[0])
        self.assertEqual(cls.tolist(), [0, 1, 1, 0])

    def test_footprint(self):
        a = np.ones((40, 40), "uint8")
        a[15, 15] = 2
        a[25, 25] = 3
        b = inflate(a, 0.1)
        self.assertEqual(b[15, 20], 2)
        self.assertEqual(b[25, 21], 3)
        self.assertEqual(b[0, 0], 3)
        self.assertEqual(b[9, 9], 1)

    def test_veto(self):
        grid = np.ones((15, 15), "uint8")
        a = dict(route=grid, origin=np.zeros(2), cell=0.1)
        for value in [0, 1, 2, 3]:
            grid[3, 5] = value
            self.assertEqual(veto(a, "route", np.array([0.3, 0.3]), np.array([1, 0])), value != 1)
        self.assertTrue(veto(a, "route", np.array([1.4, 0.4]), np.array([1, 0])))
