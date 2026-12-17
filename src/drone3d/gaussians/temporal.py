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
