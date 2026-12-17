# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from drone3d.mapping.interpolation import road_spans
from drone3d.mapping.pipeline import STAGES
from drone3d.multiview.tracking import flow_tracks
from drone3d.reconstruction.video import extract


class RecoveryTests(unittest.TestCase):
    def test_masked_translation(self):
        im = np.random.default_rng(2).integers(0, 255, (160, 240), dtype=np.uint8)
        shifted = cv2.warpAffine(im, np.float32([[1, 0, 4], [0, 1, 2]]), (240, 160))
        allowed = np.indices(im.shape)[1] > 80
        pairs = flow_tracks(im, shifted, allowed, allowed)
        self.assertGreater(len(pairs), 15)
        self.assertTrue((pairs[:, [0, 2]] > 80).all())
        np.testing.assert_allclose(np.median(pairs[:, 2:] - pairs[:, :2], axis=0), [4, 2], atol=0.2)
        self.assertFalse(flow_tracks(im, shifted, allowed, ~np.ones_like(allowed)).size)

    def test_spans(self):
        height = np.array([[1, np.nan, np.nan, 1.06, np.nan]] * 4)
        support = np.isfinite(height)
        blocked = np.zeros_like(support)
        blocked[1, 1] = True
        height[2, 3] = 2
        support[3, 0] = False
        spans = road_spans(height, support, blocked, 0.2, 0.4, 12)
        np.testing.assert_allclose(spans[0, 1:3], [1.02, 1.04])
        self.assertEqual(np.isfinite(spans).sum(), 2)
        self.assertFalse(np.isfinite(road_spans(height, support, blocked, 0.2, 0.2, 12)).any())

    def test_stage_modules(self):
        for module, function in STAGES.values():
            self.assertIsNotNone(importlib.util.find_spec("drone3d.mapping." + module), function)

    def test_video_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root / "input.avi"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
            for i in range(20):
                writer.write(np.full((60, 80, 3), 10 * i, np.uint8))
            writer.release()
            extract(clip, root / "frames", 2, 3)
            self.assertEqual(len(list((root / "frames").glob("*.jpg"))), 6)
            with self.assertRaises(ValueError):
                extract(clip, root / "bad", 3, 2)
