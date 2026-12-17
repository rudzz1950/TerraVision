"""Automated unit & integration tests for Bengaluru six-view P2/P3 modules."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from bengaluru.clearance import astar_grid
from bengaluru.common import (
    ADE_TO_STREET,
    INDIA_ROOT,
    ROVER_CIRCUMSCRIBED_RADIUS_M,
    local_enu_to_wgs84,
    resolve_stage_dir,
    street_to_world_xy,
    wgs84_to_local_enu,
    world_to_street_xy,
)
from pipeline import _stage_steps, select_steps


class TestBengaluruMathAndPipeline(unittest.TestCase):
    def test_wgs84_enu_roundtrip_submillimetre(self) -> None:
        lon0, lat0 = 77.71852319, 12.957292237
        pts_ll = np.array([[lon0, lat0], [77.71810191, 12.95736041], [77.7190, 12.9569]])
        enu = wgs84_to_local_enu(pts_ll[:, 0], pts_ll[:, 1], lon0, lat0)
        back = local_enu_to_wgs84(enu[:, 0], enu[:, 1], lon0, lat0)
        self.assertTrue(np.allclose(pts_ll, back, atol=1e-9))
        # Path length ~46.3 m for the Bengaluru sequence endpoints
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
        self.assertEqual(int(ADE_TO_STREET[6]), 1)   # road
        self.assertEqual(int(ADE_TO_STREET[11]), 3)  # sidewalk
        self.assertEqual(int(ADE_TO_STREET[4]), 4)   # tree -> vegetation
        self.assertEqual(int(ADE_TO_STREET[1]), 5)   # building -> static_obstacle
        self.assertEqual(int(ADE_TO_STREET[20]), 6)  # car -> dynamic_residual

    def test_pipeline_step_selection(self) -> None:
        all_steps = _stage_steps()
        sub = select_steps(all_steps, None, "geo_validate", "benchmark")
        names = [s.name for s in sub]
        self.assertEqual(names[0], "geo_validate")
        self.assertEqual(names[-1], "benchmark")
        self.assertIn("traversability", names)
        self.assertIn("navigate", names)
        self.assertIn("viewer", names)

    def test_six_joint_artifacts_verified(self) -> None:
        if not (INDIA_ROOT / "six_joint" / "scale_gps_validation.json").exists():
            self.skipTest("Requires the six_joint integration dataset and reports")
        stage_dir = resolve_stage_dir("six_joint")
        # Geo validation
        geo = json.loads((stage_dir / "scale_gps_validation.json").read_text(encoding="utf-8"))
        self.assertLess(geo["gps_alignment_rmse_m"], 4.0)
        self.assertTrue(geo["osm_alignment"]["available"])
        self.assertLess(geo["osm_alignment"]["cam_to_osm_centerline_rmse_m"], 5.0)
        # Labels spatial separation
        lbl = json.loads((stage_dir / "local_labels" / "summary.json").read_text(encoding="utf-8"))
        self.assertGreater(lbl["labeled_points_total"], 100000)
        tr_hi = lbl["folds"]["train"]["along_range_m"][1]
        cal_lo = lbl["folds"]["cal"]["along_range_m"][0]
        cal_hi = lbl["folds"]["cal"]["along_range_m"][1]
        ev_lo = lbl["folds"]["eval"]["along_range_m"][0]
        self.assertLess(tr_hi, cal_lo)
        self.assertLess(cal_hi, ev_lo)
        # Classification improvement over naive ade==6
        cls_m = json.loads((stage_dir / "classification_metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(
            cls_m["eval_adapted_calibrated_guarded"]["macro_f1"],
            cls_m["eval_baselines"]["naive_ade_road_only"]["macro_f1"],
        )
        # Traversability & Clearance
        clr = json.loads((stage_dir / "clearance_report.json").read_text(encoding="utf-8"))
        self.assertGreater(clr["corridor_coverage"]["planned_route_length_m"], 10.0)
        self.assertGreaterEqual(clr["clearance_metrics"]["min_net_lateral_clearance_m"], 0.10)
        # MuJoCo navigation zero collisions for fused planner
        nav = json.loads((stage_dir / "nav_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(nav["by_policy"]["fused_semantic_planner"]["total_contact_steps"], 0)
        self.assertGreaterEqual(nav["by_policy"]["fused_semantic_planner"]["goal_reached_collision_free"], 2)
        # Export verification
        exp = json.loads((stage_dir / "export_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(exp["all_passed"])
        # Interactive WebGL viewer exists and is self-contained (zero external http script/css links)
        html = (stage_dir / "Explore3D.html").read_text(encoding="utf-8")
        self.assertIn("getContext('webgl'", html)
        self.assertNotIn("https://cdn", html)
        self.assertNotIn("http://", html)


if __name__ == "__main__":
    unittest.main()
