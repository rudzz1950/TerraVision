# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import unittest

import numpy as np

from drone3d.mapping.clearance import astar_grid
from drone3d.mapping.common import (
    ADE_TO_STREET,
    local_enu_to_wgs84,
    street_to_world_xy,
    wgs84_to_local_enu,
    world_to_street_xy,
)
from drone3d.mapping.pipeline import select


class TestMapping(unittest.TestCase):
    def test_wgs84_enu_roundtrip_submillimetre(self) -> None:
        lon0, lat0 = 77.71852319, 12.957292237
        pts_ll = np.array([[lon0, lat0], [77.71810191, 12.95736041], [77.7190, 12.9569]])
        enu = wgs84_to_local_enu(pts_ll[:, 0], pts_ll[:, 1], lon0, lat0)
        back = local_enu_to_wgs84(enu[:, 0], enu[:, 1], lon0, lat0)
        self.assertTrue(np.allclose(pts_ll, back, atol=1e-9))
        # Path length ~46.3 m for the sample endpoints
        chord_m = float(np.linalg.norm(enu[1] - enu[0]))
        self.assertTrue(45.0 < chord_m < 48.0, f"Unexpected chord {chord_m}")

    def test_street_frame_roundtrip(self) -> None:
        offset = np.array([3.5, -1.4])
        theta = 0.27
        basis = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        pts = np.array([[0.0, 0.0], [-42.9, 6.8], [10.2, -3.1]])
        uv = world_to_street_xy(pts, offset, basis)
        back = street_to_world_xy(uv, offset, basis)
        self.assertTrue(np.allclose(pts, back, atol=1e-9))

    def test_astar_finds_detour_around_barrier(self) -> None:
        grid = np.ones((10, 10), dtype=np.float64)
        grid[2:9, 5] = np.inf  # vertical barrier with opening at rows 0..1 and 9
        path = astar_grid(grid, (5, 1), (5, 8))
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[0], (5, 1))
        self.assertEqual(path[-1], (5, 8))
        for r, c in path:
            self.assertTrue(np.isfinite(grid[r, c]))

    def test_ade_taxonomy_mapping_bounds(self) -> None:
        self.assertEqual(len(ADE_TO_STREET), 150)
        self.assertEqual(int(ADE_TO_STREET[6]), 1)  # road
        self.assertEqual(int(ADE_TO_STREET[11]), 3)  # sidewalk
        self.assertEqual(int(ADE_TO_STREET[4]), 4)  # tree -> vegetation
        self.assertEqual(int(ADE_TO_STREET[1]), 5)  # building -> static_obstacle
        self.assertEqual(int(ADE_TO_STREET[20]), 6)  # car -> dynamic_residual

    def test_pipeline_ranges(self):
        self.assertEqual(select("classify", "clearance"), ["classify", "terrain", "clearance"])
        with self.assertRaises(ValueError):
            select("terrain", "labels")
