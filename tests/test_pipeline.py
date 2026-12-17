# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from drone3d.cli import main
from drone3d.gaussians import ply
from drone3d.multiview.completion import recover
from drone3d.multiview.depth import adjust


class PipelineTests(unittest.TestCase):
    def test_export_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "splats.ply"
            values = np.ones((7, 17), dtype="f")
            ply.save(path, values)
            np.testing.assert_array_equal(ply.load(path), values)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                ply.load(path)
            values[0, 0] = np.nan
            with self.assertRaises(ValueError):
                ply.save(path, values)

    def test_depth_grid_uses_capture_count(self):
        depth = np.ones((12, 18, 24))
        z, grid, links = adjust(
            depth,
            np.ones_like(depth, bool),
            np.tile(np.eye(3), (12, 1, 1)),
            np.zeros((12, 3)),
            np.eye(3),
            iterations=1,
        )
        self.assertEqual(grid.shape, (12, 6, 6))
        self.assertGreater(links.sum(), 0)
        np.testing.assert_allclose(z, depth)

    def test_two_distinct_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "depth").mkdir()
            (p / "scene/images").mkdir(parents=True)
            views = []
            for i in range(3):
                name = f"{i}.png"
                views.append(
                    dict(name=name, K=np.eye(3).tolist(), world_to_camera=np.eye(3, 4).tolist())
                )
                np.save(p / "depth" / (name + ".npy"), np.ones((12, 12)))
                cv2.imwrite(
                    str(p / "scene/images" / name), np.full((12, 12, 3), 60 if i else 0, np.uint8)
                )
            (p / "poses.json").write_text(json.dumps(dict(views=views)))
            masks = np.zeros((3, 12, 12), bool)
            masks[0, 5:7, 5:7] = True
            np.save(p / "masks.npy", masks)
            counts = recover(p, p / "masks.npy", p / "out")
            self.assertEqual(counts["reprojected"], 4)
            counts = recover(p, p / "masks.npy", p / "same", captures=1)
            self.assertEqual(counts["reprojected"], 0)
            self.assertEqual(counts["inpainted"], 4)

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            main(["map", folder, "--dry-run"])
            self.assertEqual(list(Path(folder).iterdir()), [])
