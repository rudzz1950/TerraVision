# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from drone3d.reconstruction.panorama import extract, project


class TestPanorama(unittest.TestCase):
    def test_sampling(self):

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = np.zeros((256, 512, 3), "uint8")
            a[:, :, 0] = np.arange(512) // 2
            a[:, :, 1] = np.arange(256)[:, None]
            for yaw, u in [(0, 128), (90, 192), (-90, 64)]:
                b = project(a, yaw, size=101)
                assert abs(int(b[50, 50, 0]) - u) <= 1 and abs(int(b[50, 50, 1]) - 128) <= 1
            v = cv2.VideoWriter(
                str(p / "sample.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (512, 256)
            )
            for i in range(20):
                v.write(np.roll(a, i, axis=1))
            v.release()
            frames = extract(p / "sample.avi", p / "pinhole", rate=2, limit=4)
            assert [int(f.stem) for f in frames] == [0, 5, 10, 15]
