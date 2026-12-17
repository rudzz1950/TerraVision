# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Motion-compensated video smoothing with a color disagreement gate."""

import cv2
import numpy as np


def combine(now, adjacent):
    h, w = now.shape[:2]
    y, x = np.indices((h, w), dtype="f")

    def small(a):
        return cv2.resize(
            cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA
        )

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow = cv2.resize(dis.calc(small(now), small(adjacent), None), (w, h))
    m = np.stack([x, y], 2) + flow * np.array([w / (w // 2), h / (h // 2)], dtype="f")
    a = cv2.remap(adjacent, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    error = cv2.cvtColor(cv2.absdiff(a, now), cv2.COLOR_BGR2GRAY)
    lut = (0.53 * np.exp(-np.square(np.arange(256) / 14))).astype("f")
    mix = cv2.LUT(error, lut)
    return cv2.blendLinear(now, a, 1 - mix, mix)


class GuidedPair:
    """Interpolate two registered images along the captured path only."""

    def __init__(self, left, right):
        self.frames = (left, right)
        h, w = left.shape[:2]
        self.grid = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0).copy()
        a, b = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in self.frames]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flows = (dis.calc(a, b, None), dis.calc(b, a, None))
        self.conf = []
        for i, flow in enumerate(self.flows):
            mapped = self.grid + flow
            reverse = cv2.remap(
                self.flows[1 - i], mapped, None, cv2.INTER_LINEAR, borderValue=(1e4, 1e4)
            )
            err = np.sum((flow + reverse) ** 2, axis=2)
            self.conf.append(np.exp(-err / (4 + 0.01 * np.sum(flow**2, axis=2))))

    def blend(self, render, t):
        warped = []
        weights = []
        for frame, flow, conf, dt in zip(self.frames, self.flows, self.conf, (t, 1 - t)):
            pos = self.grid - dt * flow
            for _ in range(2):
                pos = self.grid - dt * cv2.remap(
                    flow, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
            warped.append(
                cv2.remap(
                    frame, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                ).astype("f")
            )
            trust = cv2.remap(conf, pos, None, cv2.INTER_LINEAR)
            trust *= np.clip(
                np.minimum.reduce(
                    [
                        pos[:, :, 0],
                        pos[:, :, 1],
                        frame.shape[1] - 1 - pos[:, :, 0],
                        frame.shape[0] - 1 - pos[:, :, 1],
                    ]
                )
                / 5,
                0,
                1,
            )
            weights.append(((1 - dt) * (trust + (1 - trust) * max(0.0, 1 - 4 * dt)))[:, :, None])
        a, b = weights
        # Favor the more reliable donor where the two colors disagree.
        diff = np.mean(np.abs(warped[0] - warped[1]), axis=2, keepdims=True)
        match = np.exp(-((diff / 30) ** 2))
        a0, b0 = a, b
        a = a0 * np.where(a0 >= b0, 1, match)
        b = b0 * np.where(b0 >= a0, 1, match)
        support = a + b
        mix = 0.85 * np.minimum(1, support * 1.3)
        source = (a * warped[0] + b * warped[1]) / np.maximum(support, 1e-6)
        return np.clip(render * (1 - mix) + source * mix, 0, 255).astype("uint8")


def depth_weights(model, views, xyz):
    """Reduce opacity only for repeatedly contradicted foreground centers."""
    visible = np.zeros(len(xyz), int)
    conflict = np.zeros_like(visible)
    for view in views:
        path = model / "depth" / (view["name"] + ".npy")
        if not path.exists():
            continue
        depth = np.load(path)
        h, w = depth.shape
        matrix = np.array(view["world_to_camera"])
        q = (xyz @ matrix[:, :3].T + matrix[:, 3]) @ np.array(view["K"]).T
        z = q[:, 2]
        x, y = np.rint(q[:, :2] / np.maximum(z[:, None], 1e-8)).T
        ids = np.flatnonzero((z > 0) & (x >= 0) & (y >= 0) & (x < w) & (y < h))
        d = depth[y[ids].astype(int), x[ids].astype(int)]
        valid = np.isfinite(d) & (d > 0)
        visible[ids] += valid & (z[ids] <= 1.05 * d)
        conflict[ids] += valid & (z[ids] < 0.92 * d)
    return np.where((conflict >= 3) & (conflict >= 0.8 * visible), 0.2, 1.0).astype("f")
